"""Long videos: the offline model's memory limit, and tracking in chunks instead. (GPU; run on Colab)

    python long_video.py --stacking tapvid_rgb_stacking.pkl --robotap robotap --robotap-per-split 6

The CoTracker3 paper says the offline model's maximum number of frames is memory-bound
(Section 3.2): it attends over the whole video at once. We measure

1. peak GPU memory and time against video length for the full offline model, for our
   chunked offline tracker and for the online model;
2. accuracy (AJ, delta_avg, OA, query first) on long videos for four ways of tracking:
   - full:        the offline model on the whole video (if it fits in memory),
   - chunk-naive: the offline model on 60-frame chunks with 20 frames of overlap; each
                  point is handed to the next chunk at the chunk's first frame,
   - chunk-conf:  the same, but each point is handed over at the overlap frame where the
                  model was most confident that the point is visible (our change: a
                  point that is hidden at the boundary is not re-anchored to a guess),
   - online:      the released online model (sliding window of 16 frames).
Results go to results/long_results.json; per-video lines to results/long_per_video.jsonl
(the run resumes from it).
"""
import argparse
import glob
import io
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "co-tracker"))
from cotracker.evaluation.core.eval_utils import compute_tapvid_metrics  # noqa: E402
from cotracker.models.build_cotracker import build_cotracker  # noqa: E402
from cotracker.models.evaluation_predictor import EvaluationPredictor  # noqa: E402
from cotracker.predictor import CoTrackerOnlinePredictor  # noqa: E402

RES, THR, KEYS = 256, 0.6, ["average_jaccard", "average_pts_within_thresh", "occlusion_accuracy"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def prep(entry):
    """TAP-Vid entry -> frames [T,256,256,3] uint8, points [N,T,2] px, occluded [N,T], queries [N,3] (t,x,y)."""
    frames = entry["video"]
    if isinstance(frames[0], bytes):
        frames = [np.array(Image.open(io.BytesIO(f)).convert("RGB")) for f in frames]
    frames = np.stack([np.array(Image.fromarray(np.asarray(f)).resize((RES, RES), Image.BILINEAR)) for f in frames])
    pts = entry["points"] * (RES - 1)
    occ = entry["occluded"].astype(bool)
    keep = (~occ).any(1)
    pts, occ = pts[keep], occ[keep]
    first = np.argmax(~occ, 1)
    idx = np.arange(len(first))
    q = np.stack([first, pts[idx, first, 0], pts[idx, first, 1]], 1).astype(np.float32)
    return frames, pts.astype(np.float32), occ, q


def to_video(frames):
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float()[None].to(DEV)


def run_full(pred, video, q):
    with torch.no_grad():
        traj, vis = pred(video, torch.from_numpy(q)[None].to(DEV))
    return traj[0].cpu().numpy(), vis[0].cpu().numpy()


class TemplateAnchor:
    """Lets the offline model reuse a point's original appearance ("template") in later chunks.

    The offline model samples each query's template (features at its query frame and position,
    at every pyramid level) inside forward() through get_track_feat. When a point is handed to
    a new chunk, that template is re-sampled at the handed-over position, so any position error
    also changes what is being tracked, and errors compound from chunk to chunk. The online
    model avoids this by sampling the template once and keeping it. This class records the
    templates in the chunk where each point starts, and can substitute them in later chunks.
    """

    def __init__(self, model):
        self.model, self.orig = model, model.get_track_feat
        self.levels = model.corr_levels
        self.reset()
        model.get_track_feat = self  # instance attribute: called as self.get_track_feat(...)

    def reset(self, record=False, override=None, mix=1.0):
        self.level, self.recorded = 0, ([] if record else None)
        self.override = override      # (indices into this call's queries, [(feat [K,C], support [S,K,C]) per level])
        self.mix = mix                # 1 = original template only; 0.5 = average of original and freshly sampled

    def __call__(self, fmaps, queried_frames, queried_coords, support_radius=0):
        feat, support = self.orig(fmaps, queried_frames, queried_coords, support_radius)
        i, self.level = self.level, self.level + 1
        if self.recorded is not None:
            self.recorded.append((feat[0, 0].detach().clone(), support[0].detach().clone()))
        if self.override is not None:
            idx, saved = self.override
            feat, support = feat.clone(), support.clone()
            if self.mix >= 1.0:
                feat[0, 0, idx] = saved[i][0]
                support[0][:, idx] = saved[i][1]
            else:  # mix, then back to unit length like the feature maps
                f = self.mix * saved[i][0] + (1 - self.mix) * feat[0, 0, idx]
                sp = self.mix * saved[i][1] + (1 - self.mix) * support[0][:, idx]
                feat[0, 0, idx] = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                support[0][:, idx] = sp / sp.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feat, support


def run_chunked(pred, video, q, L=60, O=20, mode="conf", anchor=None, gt=None, mix=1.0, guide=None):
    """Offline model on overlapping chunks. Handoff: 'naive' (first overlap frame), 'conf' (most
    confident overlap frame), 'oracle' (true position at a truly visible overlap frame; diagnostic
    only, uses ground truth). With `anchor`, handed-over points keep their original template."""
    T, N = video.shape[1], len(q)
    if T <= L:
        return run_full(pred, video, q)
    traj, vis = np.zeros((T, N, 2), np.float32), np.zeros((T, N), np.float32)
    started = np.zeros(N, bool)
    templ = {}                                       # point -> [(feat [C], support [S,C]) per level]
    s, prev_e = 0, None
    while True:
        e = min(s + L, T)
        qt = q[:, 0].astype(int)
        if prev_e is None:
            new, handed = qt < e, np.zeros(N, bool)
        else:
            handed, new = started.copy(), (~started) & (qt < e)
        act = np.where(handed | new)[0]
        if len(act):
            lq, cut = np.zeros((len(act), 3), np.float32), np.zeros(len(act), int)
            for i, n in enumerate(act):
                if new[n]:
                    lq[i] = [qt[n] - s, q[n, 1], q[n, 2]]
                    cut[i] = s
                    continue
                cand = np.arange(max(s, qt[n]), prev_e)
                if mode == "naive":
                    t_star = cand[0]
                elif mode == "oracle" and (~gt[1][n, cand]).any():
                    t_star = cand[~gt[1][n, cand]][0]
                else:
                    t_star = cand[np.argmax(vis[cand, n])]
                xy = gt[0][n, t_star] if (mode == "oracle" and not gt[1][n, t_star]) else traj[t_star, n]
                if guide is not None:  # hybrid: take the handoff position from another tracker (the online model)
                    xy = guide[t_star, n]
                lq[i] = [t_star - s, xy[0], xy[1]]
                cut[i] = t_star
            if anchor is not None:
                hand_idx = [i for i, n in enumerate(act) if handed[n] and n in templ]
                override = None
                if hand_idx:
                    saved = [(torch.stack([templ[act[i]][l][0] for i in hand_idx]),
                              torch.stack([templ[act[i]][l][1] for i in hand_idx], 1)) for l in range(anchor.levels)]
                    override = (torch.tensor(hand_idx, device=DEV), saved)
                anchor.reset(record=True, override=override, mix=mix)
            with torch.no_grad():
                tr, vi = pred(video[:, s:e], torch.from_numpy(lq)[None].to(DEV))
            if anchor is not None:
                for i, n in enumerate(act):
                    if new[n]:
                        templ[n] = [(f[i], sp[:, i]) for f, sp in anchor.recorded]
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


def run_online(online, video, q):
    T = video.shape[1]
    step = online.step
    online(video_chunk=video, is_first_step=True, queries=torch.from_numpy(q)[None].to(DEV), add_support_grid=False)
    tracks = visib = None
    for ind in range(0, T - step, step):
        tracks, visib = online(video_chunk=video[:, ind:ind + step * 2], add_support_grid=False, grid_size=0)
    tr, vi = tracks[0].cpu().numpy(), visib[0].float().cpu().numpy()
    if tr.shape[0] < T:  # pad the last frames, if any were not processed, with the last estimate
        pad = T - tr.shape[0]
        tr = np.concatenate([tr, np.repeat(tr[-1:], pad, 0)])
        vi = np.concatenate([vi, np.repeat(vi[-1:], pad, 0)])
    return tr, vi


def score(q, occ, pts, vis, traj):
    qq = np.stack([q[:, 0], q[:, 2], q[:, 1]], 1)[None]
    m = compute_tapvid_metrics(qq, occ[None], pts[None], ~(vis > THR).T[None], traj.transpose(1, 0, 2)[None],
                               query_mode="first")
    return {k: float(np.mean(m[k])) for k in KEYS}


def measure(fn):
    """Run fn, return (result, seconds, peak GPU GB) or (None, None, 'OOM')."""
    if DEV == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.time()
    try:
        out = fn()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None, "OOM"
    if DEV == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
    else:
        peak = 0.0
    return out, time.time() - t0, peak


def videos(args):
    if args.davis:   # DAVIS videos longer than one chunk: the whole-video model still fits, so chunks can be compared to it
        data = pickle.load(open(args.davis, "rb"))
        for name in sorted(data):
            if len(data[name]["video"]) > 60:
                yield "davis (over 60 frames)", "davis_" + name, data[name]
        del data
    if args.stacking:
        data = pickle.load(open(args.stacking, "rb"))
        for i, e in enumerate(data[: args.limit or None]):
            yield "stacking", "stacking_%02d" % i, e
        del data
    if args.robotap:
        for path in sorted(glob.glob(os.path.join(args.robotap, "robotap_split*.pkl"))):
            data = pickle.load(open(path, "rb"))
            for name in sorted(data)[: args.robotap_per_split]:
                yield "robotap", "robotap_" + str(name), data[name]
            del data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stacking", default="")
    ap.add_argument("--davis", default="")
    ap.add_argument("--robotap", default="")
    ap.add_argument("--robotap-per-split", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--memory-only", action="store_true")
    ap.add_argument("--skip-memory", action="store_true")
    ap.add_argument("--methods", default="full,chunk-naive,chunk-conf,online")
    ap.add_argument("--tag", default="", help="suffix for the output files, for extra passes")
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out_json = os.path.join(HERE, "results", "long_results%s.json" % args.tag)
    per_path = os.path.join(HERE, "results", "long_per_video%s.jsonl" % args.tag)

    offline = build_cotracker(os.path.join(HERE, "ckpt", "scaled_offline.pth"), offline=True, window_len=60)
    pred = EvaluationPredictor(offline, interp_shape=(384, 512), grid_size=5, local_grid_size=8,
                               single_point=False, n_iters=6).to(DEV).eval()
    online = CoTrackerOnlinePredictor(checkpoint=os.path.join(HERE, "ckpt", "scaled_online.pth"), window_len=16).to(DEV)
    anchor = TemplateAnchor(offline)
    methods = {"full": lambda v, q, gt: run_full(pred, v, q),
               "chunk-naive": lambda v, q, gt: run_chunked(pred, v, q, mode="naive"),
               "chunk-conf": lambda v, q, gt: run_chunked(pred, v, q, mode="conf"),
               "online": lambda v, q, gt: run_online(online, v, q),
               # longer chunks (120 frames still fit on a T4): half as many handoffs
               "chunk-conf-120": lambda v, q, gt: run_chunked(pred, v, q, L=120, O=40, mode="conf"),
               # keep each point's original template across chunks (what the online model does)
               "chunk-anchor": lambda v, q, gt: run_chunked(pred, v, q, mode="conf", anchor=anchor),
               "chunk-anchor-120": lambda v, q, gt: run_chunked(pred, v, q, L=120, O=40, mode="conf", anchor=anchor),
               "chunk-mix": lambda v, q, gt: run_chunked(pred, v, q, mode="conf", anchor=anchor, mix=0.5),
               "chunk-mix-120": lambda v, q, gt: run_chunked(pred, v, q, L=120, O=40, mode="conf", anchor=anchor, mix=0.5),
               # hybrid: the online model gives the handoff positions, the offline model tracks inside each chunk
               "chunk-hybrid": lambda v, q, gt: run_chunked(pred, v, q, mode="conf", anchor=anchor,
                                                            guide=run_online(online, v, q)[0]),
               "chunk-hybrid-120": lambda v, q, gt: run_chunked(pred, v, q, L=120, O=40, mode="conf", anchor=anchor,
                                                                guide=run_online(online, v, q)[0]),
               # same positions from the online model, but a fresh template (re-sampled there) or a 50/50 mix
               "chunk-hybrid-fresh": lambda v, q, gt: run_chunked(pred, v, q, mode="conf", guide=run_online(online, v, q)[0]),
               "chunk-hybrid-mix": lambda v, q, gt: run_chunked(pred, v, q, mode="conf", anchor=anchor, mix=0.5,
                                                                guide=run_online(online, v, q)[0]),
               # diagnostics with ground truth at the handoff (not a usable method)
               "chunk-oracle": lambda v, q, gt: run_chunked(pred, v, q, mode="oracle", gt=gt),
               "chunk-oracle-anchor": lambda v, q, gt: run_chunked(pred, v, q, mode="oracle", gt=gt, anchor=anchor)}
    methods = {m: methods[m] for m in args.methods.split(",")}

    # 1. memory and time against length: one RGB-Stacking video played forward and back to make it longer
    memory = {}
    if args.stacking and not args.skip_memory:
        frames, pts, occ, q = prep(pickle.load(open(args.stacking, "rb"))[0])
        long = np.concatenate([frames, frames[::-1]] * 4)
        q0 = q[q[:, 0] == 0]
        for T in [60, 120, 250, 500, 750, 1000]:
            v = to_video(long[:T])
            memory[T] = {}
            for m, fn in methods.items():
                _, sec, peak = measure(lambda: fn(v, q0, None))
                memory[T][m] = {"seconds": sec, "peak_gb": peak}
                print("memory T=%d %-12s %s" % (T, m, memory[T][m]), flush=True)
            del v
    if memory:
        json.dump({"memory": memory}, open(out_json, "w"), indent=1)
    elif os.path.exists(out_json):
        memory = json.load(open(out_json)).get("memory", {})
    if args.memory_only:
        return

    # 2. accuracy on long videos
    done = set()
    if os.path.exists(per_path):
        done = {json.loads(l)["video"] for l in open(per_path)}
    for ds, name, entry in videos(args):
        if name in done:
            continue
        frames, pts, occ, q = prep(entry)
        v = to_video(frames)
        rec = {"dataset": ds, "video": name, "T": int(frames.shape[0]), "N": int(len(q))}
        for m, fn in methods.items():
            out, sec, peak = measure(lambda: fn(v, q, (pts, occ)))
            rec[m] = {"seconds": sec, "peak_gb": peak,
                      "metrics": score(q, occ, pts, out[1], out[0]) if out is not None else None}
        open(per_path, "a").write(json.dumps(rec) + "\n")
        print("%-28s T=%4d N=%3d  " % (name, rec["T"], rec["N"]) + "  ".join(
            "%s %s" % (m, "OOM" if rec[m]["metrics"] is None else "%.1f" % (100 * rec[m]["metrics"]["average_jaccard"]))
            for m in methods), flush=True)
        del v

    # summary per dataset; "full" is averaged only over the videos where it fit, and each
    # method is also averaged over exactly those videos so the comparison is fair
    recs = [json.loads(l) for l in open(per_path)]
    summary = {}
    for ds in sorted({r["dataset"] for r in recs}):
        rs = [r for r in recs if r["dataset"] == ds]
        fit = [r for r in rs if "full" in r and r["full"]["metrics"] is not None]
        summary[ds] = {"videos": len(rs), "frames_min_median_max": [int(np.min([r["T"] for r in rs])),
                                                                    int(np.median([r["T"] for r in rs])),
                                                                    int(np.max([r["T"] for r in rs]))],
                       "full_fits": len(fit), "all_videos": {}, "videos_where_full_fits": {}}
        for m in methods:
            ok = [r for r in rs if r[m]["metrics"] is not None]
            summary[ds]["all_videos"][m] = {k: 100 * float(np.mean([r[m]["metrics"][k] for r in ok])) for k in KEYS}
            summary[ds]["all_videos"][m]["n"] = len(ok)
            summary[ds]["videos_where_full_fits"][m] = {k: 100 * float(np.mean([r[m]["metrics"][k] for r in fit]))
                                                        for k in KEYS} if fit else None
    res = {"memory": memory, "summary": summary}
    json.dump(res, open(out_json, "w"), indent=1)
    print("SUMMARY_START")
    print(json.dumps(res))
    print("SUMMARY_END")


if __name__ == "__main__":
    main()
