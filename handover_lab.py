"""Handover lab: better ways to pass each point from one chunk to the next, on 7 chosen videos.

    python handover_lab.py --davis tapvid_davis/tapvid_davis.pkl --stacking tapvid_rgb_stacking.pkl \
                           --robotap robotap --out lab

The offline model runs on 60-frame chunks with 20 frames of overlap (long_video.py). So far each
point started a new chunk from one position, and the model's first guess for every frame of the
chunk was that same position, with visibility "unknown". The online model instead starts each
window from the previous window's whole estimated track. Here we test:

  warm start ("running start"): the new chunk starts from the previous chunk's predicted path and
      visibility over the overlap frames, and continues the point at its last speed (damped)
      for the frames after the overlap. The point keeps its original template (look).
  warm + mix: the same, with a 50/50 mix of the original and the freshly sampled template.
  DINOv2 check: at each handover, look at the frame with DINOv2 (the vision model used inside many
      VLMs), compare the point's original look with a small area around the handed-over position,
      and move the position to the best match if it is clearly better. With and without warm start.

Baselines: the whole video (if it fits), the online model, chunks with confident handoff, and
chunks with the original template (our best so far). It also writes side-by-side videos.
"""
import argparse
import glob
import inspect
import json
import os
import pickle
import textwrap
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from long_video import DEV, TemplateAnchor, prep, run_chunked, run_full, run_online, score, to_video
from cotracker.models.build_cotracker import build_cotracker
from cotracker.models.evaluation_predictor import EvaluationPredictor
from cotracker.predictor import CoTrackerOnlinePredictor
import cotracker.models.core.cotracker.cotracker3_offline as off_mod

HERE = os.path.dirname(os.path.abspath(__file__))
INTERP, RES = (384, 512), 256
VIDEOS = [("davis", "car-roundabout"), ("davis", "breakdance"),
          ("stacking", 0), ("stacking", 13),
          ("robotap", "gear1-basket_front_right_rgb_img"), ("robotap", "gear2-basket_front_left_rgb_img"),
          ("robotap", "1566945906580783105")]


def enable_warm_start(model):
    """Patch the offline model so its first guesses for chosen queries can be set from outside."""
    src = textwrap.dedent(inspect.getsource(off_mod.CoTrackerThreeOffline.forward))
    line = "coords = queried_coords.reshape(B, 1, N, 2).expand(B, T, N, 2).float()"
    pos = src.index(line)
    ind = src[src.rindex("\n", 0, pos) + 1:pos]
    add = (line + "\n" + ind + "warm = getattr(self, '_warm', None)\n" + ind + "if warm is not None:\n"
           + ind + "    idx, wc, wv = warm\n"
           + ind + "    coords = coords.clone()\n"
           + ind + "    coords[0][:, idx] = wc.to(coords) / self.stride\n"
           + ind + "    vis = vis.clone()\n"
           + ind + "    vis[0][:, idx] = wv.to(vis)")
    src = src.replace(line, add, 1)
    ns = dict(off_mod.__dict__)
    exec(src, ns)
    model.forward = types.MethodType(ns["forward"], model)
    model._warm = None


class DinoCheck:
    """DINOv2 look-matching at the handover: moves the point to where it best matches its original look."""

    def __init__(self, frames, q, radius=10.0, margin=0.05, size=448):
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(DEV).eval()
        self.frames, self.q, self.radius, self.margin, self.size = frames, q, radius, margin, size
        self.cache, self.d0 = {}, {}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV)[:, None, None]
        self.moved = 0

    def fmap(self, t):
        if t not in self.cache:
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            x = torch.from_numpy(self.frames[t]).permute(2, 0, 1).float().to(DEV) / 255.0
            x = F.interpolate(x[None], (self.size, self.size), mode="bilinear", align_corners=False)[0]
            x = ((x - self.mean) / self.std)[None]
            with torch.no_grad():
                tok = self.m.forward_features(x)["x_norm_patchtokens"][0]
            g = self.size // 14
            self.cache[t] = F.normalize(tok.T.reshape(-1, g, g), dim=0)       # C g g
        return self.cache[t]

    def sample(self, fm, xy):
        g = fm.shape[-1]
        u = torch.tensor([[[[xy[0] / (RES - 1) * 2 - 1, xy[1] / (RES - 1) * 2 - 1]]]], device=DEV, dtype=fm.dtype)
        return F.normalize(F.grid_sample(fm[None], u, align_corners=True)[0, :, 0, 0], dim=0)

    def refine(self, t, xy, n):
        if n not in self.d0:
            self.d0[n] = self.sample(self.fmap(int(self.q[n, 0])), self.q[n, 1:])
        fm = self.fmap(t)
        sim = F.interpolate((self.d0[n][:, None, None] * fm).sum(0)[None, None], (RES, RES),
                            mode="bilinear", align_corners=True)[0, 0]          # 256 x 256
        x0 = min(max(int(round(float(xy[0]))), 0), RES - 1)   # positions can drift slightly off the image
        y0 = min(max(int(round(float(xy[1]))), 0), RES - 1)
        r = int(self.radius)
        ys, xs = slice(max(0, y0 - r), min(RES, y0 + r + 1)), slice(max(0, x0 - r), min(RES, x0 + r + 1))
        win = sim[ys, xs]
        if win.numel() == 0:
            return xy
        here = sim[min(max(y0, 0), RES - 1), min(max(x0, 0), RES - 1)]
        best = win.max()
        if best - here < self.margin:
            return xy
        w = torch.softmax(win.flatten() / 0.02, 0).reshape(win.shape)
        yy, xx = torch.meshgrid(torch.arange(ys.start, ys.stop, device=DEV), torch.arange(xs.start, xs.stop, device=DEV),
                                indexing="ij")
        self.moved += 1
        return np.array([(w * xx).sum().item(), (w * yy).sum().item()], np.float32)


def run_handover(pred, model, anchor, video, q, L=60, O=20, warm=True, mix=1.0, dino=None, damp=0.9, k=5,
                 speed=True):
    T, N = video.shape[1], len(q)
    if T <= L:
        return run_full(pred, video, q)
    traj, vis = np.zeros((T, N, 2), np.float32), np.zeros((T, N), np.float32)
    started, first = np.zeros(N, bool), np.zeros(N, int)
    templ = {}
    scale = np.array([(INTERP[1] - 1) / (RES - 1), (INTERP[0] - 1) / (RES - 1)], np.float32)
    s, prev_e = 0, None
    qt = q[:, 0].astype(int)
    while True:
        e = min(s + L, T)
        if prev_e is None:
            new, handed = qt < e, np.zeros(N, bool)
        else:
            handed, new = started.copy(), (~started) & (qt < e)
        act = np.where(handed | new)[0]
        if len(act):
            lq, cut = np.zeros((len(act), 3), np.float32), np.zeros(len(act), int)
            w_idx, w_c, w_v = [], [], []
            for i, n in enumerate(act):
                if new[n]:
                    lq[i], cut[i] = [qt[n] - s, q[n, 1], q[n, 2]], s
                    continue
                cand = np.arange(max(s, qt[n]), prev_e)
                t_star = cand[np.argmax(vis[cand, n])]
                xy = traj[t_star, n].copy()
                shift = np.zeros(2, np.float32)
                if dino is not None:
                    new_xy = dino.refine(t_star, xy, n)
                    shift, xy = new_xy - xy, new_xy
                lq[i], cut[i] = [t_star - s, xy[0], xy[1]], t_star
                if warm:
                    ov = np.clip(np.arange(s, prev_e), first[n], None)
                    path = np.zeros((e - s, 2), np.float32)
                    vl = np.zeros(e - s, np.float32)
                    path[:prev_e - s] = traj[ov, n] + shift
                    p = np.clip(vis[ov, n], 0.02, 0.98)
                    vl[:prev_e - s] = np.log(p / (1 - p))
                    hist = [u for u in range(prev_e - k, prev_e) if u >= first[n] and vis[u, n] > 0.6]
                    v = (traj[hist[-1], n] - traj[hist[0], n]) / (hist[-1] - hist[0]) if len(hist) >= 2 else 0 * xy
                    if not speed:  # hold the last position for the new frames, as the online model does
                        v = 0 * xy
                    last = path[prev_e - s - 1]
                    for j in range(e - prev_e):
                        path[prev_e - s + j] = last + v * (1 - damp ** (j + 1)) / (1 - damp)
                    w_idx.append(i)
                    w_c.append(np.clip(path, 0, RES - 1) * scale)
                    w_v.append(vl)
            hand_idx = [i for i, n in enumerate(act) if handed[n] and n in templ]
            override = None
            if hand_idx:
                saved = [(torch.stack([templ[act[i]][l][0] for i in hand_idx]),
                          torch.stack([templ[act[i]][l][1] for i in hand_idx], 1)) for l in range(anchor.levels)]
                override = (torch.tensor(hand_idx, device=DEV), saved)
            anchor.reset(record=True, override=override, mix=mix)
            model._warm = ((torch.tensor(w_idx, device=DEV), torch.from_numpy(np.stack(w_c, 1)).to(DEV),
                            torch.from_numpy(np.stack(w_v, 1)).to(DEV)) if w_idx else None)
            with torch.no_grad():
                tr, vi = pred(video[:, s:e], torch.from_numpy(lq)[None].to(DEV))
            model._warm = None
            for i, n in enumerate(act):
                if new[n]:
                    templ[n] = [(f[i], sp[:, i]) for f, sp in anchor.recorded]
                    first[n] = qt[n]
            anchor.reset()
            tr, vi = tr[0].cpu().numpy(), vi[0].cpu().numpy()
            for i, n in enumerate(act):
                traj[cut[i]:e, n] = tr[cut[i] - s:, i]
                vis[cut[i]:e, n] = vi[cut[i] - s:, i]
            started[act] = True
        if e == T:
            break
        prev_e, s = e, e - O
    return traj, vis


def side_by_side(frames, pts, occ, outs, names, path, max_frames=300):
    """One panel per method: green ring = true position, coloured dot = prediction (hollow = predicted hidden)."""
    import cv2
    import mediapy
    T, N = len(frames), pts.shape[0]
    step = max(1, int(np.ceil(T / max_frames)))
    rng = np.random.default_rng(0)
    cols = [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in range(N)]
    video = []
    for t in range(0, T, step):
        panels = []
        for (tr, vi), name in zip(outs, names):
            im = np.ascontiguousarray(frames[t].copy())
            for n in range(N):
                if not occ[n, t]:
                    cv2.circle(im, tuple(int(v) for v in pts[n, t]), 5, (0, 255, 0), 1, cv2.LINE_AA)
                c = tuple(int(v) for v in tr[t, n])
                cv2.circle(im, c, 3, cols[n], -1 if vi[t, n] > 0.6 else 1, cv2.LINE_AA)
            cv2.rectangle(im, (0, 0), (RES, 18), (0, 0, 0), -1)
            cv2.putText(im, name, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(im, "frame %d" % t, (4, RES - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1,
                        cv2.LINE_AA)
            panels.append(im)
        video.append(np.concatenate(panels, 1))
    mediapy.write_video(path, video, fps=10)


def load(args):
    out = {}
    if args.davis:
        d = pickle.load(open(args.davis, "rb"))
        for ds, name in VIDEOS:
            if ds == "davis":
                out[(ds, name)] = d[name]
        del d
    if args.stacking:
        d = pickle.load(open(args.stacking, "rb"))
        for ds, name in VIDEOS:
            if ds == "stacking":
                out[(ds, name)] = d[name]
        del d
    if args.robotap:
        want = {name for ds, name in VIDEOS if ds == "robotap"}
        for p in sorted(glob.glob(os.path.join(args.robotap, "robotap_split*.pkl"))):
            d = pickle.load(open(p, "rb"))
            for name in list(want):
                if name in d:
                    out[("robotap", name)] = d[name]
                    want.discard(name)
            del d
            if not want:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis", default="")
    ap.add_argument("--stacking", default="")
    ap.add_argument("--robotap", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "lab"))
    ap.add_argument("--set", default="main", help="main: first experiment; hold: running start without the speed guess")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    offline = build_cotracker(os.path.join(HERE, "ckpt", "scaled_offline.pth"), offline=True, window_len=60)
    pred = EvaluationPredictor(offline, interp_shape=INTERP, grid_size=5, local_grid_size=8,
                               single_point=False, n_iters=6).to(DEV).eval()
    online = CoTrackerOnlinePredictor(checkpoint=os.path.join(HERE, "ckpt", "scaled_online.pth"), window_len=16).to(DEV)
    anchor = TemplateAnchor(offline)
    enable_warm_start(offline)

    data = load(args)
    results = []
    for key in VIDEOS:
        if key not in data:
            print("missing", key, flush=True)
            continue
        frames, pts, occ, q = prep(data[key])
        v = to_video(frames)
        T = len(frames)
        dino = DinoCheck(frames, q)
        runs = {}

        def go(name, fn):
            t0 = time.time()
            try:
                runs[name] = fn()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                runs[name] = None
            return time.time() - t0

        secs = {}
        if args.set == "hold":
            secs["chunks, original look (before)"] = go("chunks, original look (before)",
                                                        lambda: run_chunked(pred, v, q, mode="conf", anchor=anchor))
            secs["online"] = go("online", lambda: run_online(online, v, q))
            for nm, kw in [("hold", {}), ("hold + mixed look", {"mix": 0.5}), ("hold + DINOv2 check", {"dino": dino}),
                           ("hold + mixed look + DINOv2", {"mix": 0.5, "dino": dino})]:
                secs[nm] = go(nm, lambda kw=kw: run_handover(pred, offline, anchor, v, q, speed=False, **kw))
        if args.set == "main" and T <= 166:
            secs["whole video"] = go("whole video", lambda: run_full(pred, v, q))
        if args.set == "main":
            secs["online"] = go("online", lambda: run_online(online, v, q))
        if args.set == "main":
            secs["chunks, confident handoff"] = go("chunks, confident handoff",
                                                   lambda: run_chunked(pred, v, q, mode="conf"))
            secs["chunks, original look (before)"] = go("chunks, original look (before)",
                                                        lambda: run_chunked(pred, v, q, mode="conf", anchor=anchor))
            secs["running start"] = go("running start", lambda: run_handover(pred, offline, anchor, v, q))
            secs["running start + mixed look"] = go("running start + mixed look",
                                                    lambda: run_handover(pred, offline, anchor, v, q, mix=0.5))
            secs["DINOv2 check only"] = go("DINOv2 check only",
                                           lambda: run_handover(pred, offline, anchor, v, q, warm=False, dino=dino))
            dino.moved = 0
            secs["running start + DINOv2 check"] = go("running start + DINOv2 check",
                                                      lambda: run_handover(pred, offline, anchor, v, q, dino=dino))
        rec = {"dataset": key[0], "video": str(key[1]), "frames": T, "points": int(len(q)),
               "dino_moves_in_last_run": dino.moved, "score": {}, "seconds": secs}
        for name, out in runs.items():
            rec["score"][name] = None if out is None else {
                k2: round(100 * x, 1) for k2, x in score(q, occ, pts, out[1], out[0]).items()}
        results.append(rec)
        print("%-9s %-34s frames %4d  " % (key[0], str(key[1])[:34], T) + "  ".join(
            "%s %s" % (n, "-" if s is None else "%.1f" % s["average_jaccard"]) for n, s in rec["score"].items()),
              flush=True)
        show = [("online", "online model"), ("chunks, original look (before)", "chunks, before"),
                ("running start", "running start (ours)"), ("running start + DINOv2 check", "running start + DINOv2")]
        if args.set == "hold":
            show = [("online", "online model"), ("chunks, original look (before)", "chunks, before"),
                    ("hold + mixed look", "hold + mixed look (ours)"), ("hold + mixed look + DINOv2", "+ DINOv2 (ours)")]
        np.savez_compressed(os.path.join(args.out, "%s_%s.npz" % (key[0], str(key[1])[:40])), pts=pts, occ=occ, q=q,
                            **{"traj_" + n: r[0] for n, r in runs.items() if r is not None},
                            **{"vis_" + n: r[1] for n, r in runs.items() if r is not None})
        try:
            side_by_side(frames, pts, occ, [runs[a] for a, _ in show], [b for _, b in show],
                         os.path.join(args.out, "%s_%s.mp4" % (key[0], str(key[1])[:40])))
        except Exception as ex:  # keep the scores even if drawing fails
            print("video failed:", repr(ex), flush=True)
        del v, dino
        torch.cuda.empty_cache()
    json.dump(results, open(os.path.join(args.out, "handover_lab.json"), "w"), indent=1)
    print("LAB_START")
    print(json.dumps(results))
    print("LAB_END")


if __name__ == "__main__":
    main()
