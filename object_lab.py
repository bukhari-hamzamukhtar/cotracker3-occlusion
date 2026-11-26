"""Object-aware tracking: SAM 2 tells each point which object it is on; drifting points are pulled back.

    python object_lab.py --davis tapvid_davis.pkl --stacking tapvid_rgb_stacking.pkl --robotap robotap --out objlab

Failure we saw: a point on a car slides onto the hedge next to it, because the tracker only
compares small image patches and has no idea which object the point belongs to.

Fix, without retraining:
  1. SAM 2 (Meta's video segmentation model) is given each point at its query frame and outlines
     the object it lies on. Points whose outlines are the same object form one group.
  2. SAM 2 follows every object through the video (a label for every pixel of every frame).
  3. A point is "on its object" if its object's label is within 3 px of it.
  4. If a tracked point leaves its object:
       - relative check (the user's idea): the other points on the same object remember how far
         they were from it at the last frame where it was still on the object; each one "votes"
         for where it should be now (its own position plus that offset), and we take the median;
       - otherwise we move it with the object's centre.
     The corrected spot must itself be on the object, else the point is left alone.
  5. Optional: if the object is gone (fully covered), the point is marked hidden.
We apply this to the online model (the authors' best for long videos) and to the whole-video
offline model where it fits. Long videos are cut to their first 300 frames here, because SAM 2
keeps every frame in memory.
"""
import argparse
import os
import shutil
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from long_video import DEV, prep, run_full, run_online, score, to_video
from handover_lab import VIDEOS, load
from cotracker.models.build_cotracker import build_cotracker
from cotracker.models.evaluation_predictor import EvaluationPredictor
from cotracker.predictor import CoTrackerOnlinePredictor

HERE = os.path.dirname(os.path.abspath(__file__))
RES, THR, MAXT = 256, 0.6, 300


def sam_objects(predictor, frames, q, tmp):
    """Label every pixel of every frame with the object of each point group. Returns
    group_of [N], label [T,H,W] (0 = none), area [G+1,T], centre [G+1,T,2], n_groups."""
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for t, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(tmp, "%05d.jpg" % t), quality=95)
    state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True)
    N, T = len(q), len(frames)
    first = q[:, 0].astype(int)
    masks = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):  # SAM 2 expects bfloat16
        for n in range(N):  # one outline per point, on its own query frame
            predictor.reset_state(state)
            _, _, logits = predictor.add_new_points_or_box(
                state, frame_idx=int(first[n]), obj_id=1, points=np.array([q[n, 1:]], np.float32),
                labels=np.array([1], np.int32))
            masks.append((logits[0, 0] > 0).float().cpu().numpy() > 0.5)
    # group points whose outlines are the same object (same query frame and overlap > 0.6)
    parent = list(range(N))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a in range(N):
        for b in range(a + 1, N):
            if first[a] != first[b]:
                continue
            inter = (masks[a] & masks[b]).sum()
            union = (masks[a] | masks[b]).sum()
            if union and inter / union > 0.6:
                parent[root(b)] = root(a)
    roots = sorted({root(i) for i in range(N)})
    sizes = {r: sum(root(i) == r for i in range(N)) for r in roots}
    roots = [r for r in roots if sizes[r] >= 3]   # only objects with 3+ points can be checked; follow only those
    group_of = np.array([roots.index(root(i)) + 1 if root(i) in roots else 0 for i in range(N)])
    G = len(roots)
    label = np.zeros((T, RES, RES), np.uint8)
    area = np.zeros((G + 1, T), np.float32)
    centre = np.zeros((G + 1, T, 2), np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):  # SAM 2 expects bfloat16
        predictor.reset_state(state)
        for g in range(1, G + 1):
            mem = np.where(group_of == g)[0]
            predictor.add_new_points_or_box(state, frame_idx=int(first[mem[0]]), obj_id=int(g),
                                            points=q[mem, 1:].astype(np.float32),
                                            labels=np.ones(len(mem), np.int32))
        for t, ids, logits in (predictor.propagate_in_video(state) if G else []):
            lg = logits[:, 0].float()
            best, arg = lg.max(0)
            lab = torch.as_tensor(ids, device=lg.device)[arg]
            lab = torch.where(best > 0, lab, torch.zeros_like(lab)).cpu().numpy().astype(np.uint8)
            label[t] = lab
            for g in range(1, G + 1):
                ys, xs = np.nonzero(lab == g)
                area[g, t] = len(xs)
                if len(xs):
                    centre[g, t] = [xs.mean(), ys.mean()]
    predictor.reset_state(state)
    shutil.rmtree(tmp, ignore_errors=True)
    return group_of, label, area, centre, G


def object_fix(traj, vis, q, group_of, label, area, centre, mates=True, hide=False, tol=3, min_area=20):
    """Pull points that left their object back onto it. Returns traj, vis, counts."""
    T, N = traj.shape[:2]
    out, ov = traj.copy(), vis.copy()
    members = defaultdict(list)
    for n, g in enumerate(group_of):
        members[g].append(n)
    first = q[:, 0].astype(int)
    trusted = first.copy()
    fixed = hidden = 0

    def on_obj(p, g, t):
        x, y = int(round(float(p[0]))), int(round(float(p[1])))
        if not (-tol <= x < RES + tol and -tol <= y < RES + tol):
            return False
        win = label[t, max(0, y - tol):min(RES, y + tol + 1), max(0, x - tol):min(RES, x + tol + 1)]
        return bool((win == g).any())

    for t in range(T):
        for n in range(N):
            if t <= first[n]:
                continue
            g = group_of[n]
            if g == 0 or area[g, t] < min_area:   # no object, or its object is not visible in this frame
                if hide and ov[t, n] > THR:
                    ov[t, n] = 0.0
                    hidden += 1
                continue
            tr = trusted[n]
            vote = None
            if mates:  # relative positions: the other points on this object remember how far they were
                a0 = first[n]  # from this one when it was picked; each votes for where it should be now
                ms = [m for m in members[g] if m != n and first[m] <= a0
                      and on_obj(out[t, m], g, t) and on_obj(out[a0, m], g, a0)]
                if len(ms) >= 2:
                    vote = np.median([out[t, m] + (out[a0, n] - out[a0, m]) for m in ms], 0)
            if on_obj(out[t, n], g, t):
                # still on its object; with the relative check it must also agree with its object-mates
                # (the limit grows with the object's size, since objects bend and turn)
                limit = max(10.0, 0.25 * np.sqrt(area[g, t]))
                if vote is None or np.linalg.norm(out[t, n] - vote) <= limit:
                    trusted[n] = t
                    continue
            cand = vote if (vote is not None and on_obj(vote, g, t)) else None
            if cand is None and area[g, tr] >= min_area:  # move with the object's centre
                e = out[tr, n] + (centre[g, t] - centre[g, tr])
                if on_obj(e, g, t):
                    cand = e
            if cand is not None:
                out[t, n] = cand
                fixed += 1
    return out, ov, {"moved": fixed, "hidden": hidden}


def shape_predict(out, n, t, a0, mates, kind, k=8):
    """Where should point n be at frame t? Fit how its object-mates moved from frame a0 to t
    (the 4-point idea: a perspective or affine map handles moving, turning, growing and tilting)
    using the k mates nearest to it, and apply that map to its position at a0."""
    import cv2
    if len(mates) < 2:
        return None
    d = np.linalg.norm(out[a0, mates] - out[a0, n], axis=1)
    near = [mates[i] for i in np.argsort(d)[:k]]
    src = out[a0, near].astype(np.float32)
    dst = out[t, near].astype(np.float32)
    p = np.array([out[a0, n, 0], out[a0, n, 1], 1.0], np.float32)
    M = None
    # each fit needs enough mates to outvote one wrong mate: perspective 7+, affine 5+, else a plain shift
    if kind == "perspective" and len(near) >= 7:
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is not None:
            r = H @ p
            if abs(r[2]) > 1e-6:
                return (r[:2] / r[2]).astype(np.float32)
    if kind in ("perspective", "affine") and len(near) >= 5:
        M, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if M is not None:
            return (M @ p).astype(np.float32)
    if len(near) >= 3:
        return np.median(dst - src, 0) + out[a0, n]   # few mates: plain shift (median ignores one liar)
    return None


def object_fix_strict(traj, vis, q, group_of, label, area, centre, shape=None, tol=2, min_area=20,
                      max_area_frac=0.3):
    """Safer, object-level version (the 4-point idea applied to every object and frame).
    For each object and each frame we fit ONE motion that maps where its points were when they were
    picked to where the tracker puts them now: a perspective map (7+ points), an affine map that
    handles moving, turning and resizing (5+ points), or a plain shift (3+ points). RANSAC finds the
    motion most points agree on, so a few drifting points cannot spoil it. A point is corrected only
    on strong evidence: it landed on a DIFFERENT object, or (with shape on) it is far from where the
    fitted motion says it should be. It is moved to that predicted spot if the spot is on its object.
    Big background regions (over 30% of the frame) are left alone, and no point is ever hidden."""
    import cv2
    T, N = traj.shape[:2]
    out = traj.copy()
    first = q[:, 0].astype(int)
    moved = jumps = drifts = 0

    def where(p, g, t):
        x, y = int(round(float(p[0]))), int(round(float(p[1])))
        if not (0 <= x < RES and 0 <= y < RES):
            return "none"
        win = label[t, max(0, y - tol):y + tol + 1, max(0, x - tol):x + tol + 1]
        if (win == g).any():
            return "own"
        other = win[win > 0]
        return "other" if len(other) and (other != g).mean() > 0.5 else "none"

    for g in sorted(set(group_of)):
        if g == 0:
            continue
        mem = np.where(group_of == g)[0]
        a0 = first[mem[0]]
        if len(mem) < 3 or area[g, a0] > max_area_frac * RES * RES:
            continue
        src = traj[a0, mem].astype(np.float32)
        for t in range(a0 + 1, T):
            if area[g, t] < min_area:
                continue
            dst = traj[t, mem].astype(np.float32)
            pred, inl = None, None
            if shape == "perspective" and len(mem) >= 7:
                H, m = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if H is not None:
                    h = np.concatenate([src, np.ones((len(mem), 1), np.float32)], 1) @ H.T
                    pred, inl = h[:, :2] / h[:, 2:3], m.ravel().astype(bool)
            if pred is None and shape in ("perspective", "affine") and len(mem) >= 5:
                M, m = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
                if M is not None:
                    pred = np.concatenate([src, np.ones((len(mem), 1), np.float32)], 1) @ M.T
                    inl = m.ravel().astype(bool)
            if pred is None:   # plain shift: the median motion of the object's points
                pred = src + np.median(dst - src, 0)
                inl = np.linalg.norm(pred - dst, axis=1) < 4.0
            trusted_fit = inl.sum() >= max(3, int(np.ceil(0.6 * len(mem))))
            limit = max(8.0, 0.2 * np.sqrt(area[g, t]))
            for i, n in enumerate(mem):
                w = where(dst[i], g, t)
                bad = w == "other"
                if bad:
                    jumps += 1
                elif shape and trusted_fit and np.linalg.norm(dst[i] - pred[i]) > limit:
                    bad = True
                    drifts += 1
                if bad and trusted_fit and where(pred[i], g, t) == "own":
                    out[t, n] = pred[i]
                    moved += 1
    return out, vis.copy(), {"moved": moved, "jumped_to_other_object": jumps, "drifted_from_shape": drifts}


def video_panels(frames, pts, occ, label, runs, names, path, max_frames=300):
    import cv2
    import mediapy
    T, N = len(frames), pts.shape[0]
    rng = np.random.default_rng(0)
    cols = [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in range(N)]
    ocols = rng.integers(40, 255, (256, 3)).astype(np.uint8)
    ocols[0] = 0
    step = max(1, int(np.ceil(T / max_frames)))
    video = []
    for t in range(0, T, step):
        panels = []
        for k, ((tr, vi), name) in enumerate(zip(runs, names)):
            im = np.ascontiguousarray(frames[t].copy())
            if k == len(runs) - 1:  # last panel: the objects SAM 2 sees
                over = ocols[label[t]]
                m = label[t] > 0
                im[m] = (0.45 * im[m] + 0.55 * over[m]).astype(np.uint8)
            for n in range(N):
                if not occ[n, t]:
                    cv2.circle(im, tuple(int(v) for v in pts[n, t]), 5, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.circle(im, tuple(int(v) for v in tr[t, n]), 3, cols[n], -1 if vi[t, n] > THR else 1, cv2.LINE_AA)
            cv2.rectangle(im, (0, 0), (RES, 18), (0, 0, 0), -1)
            cv2.putText(im, name, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(im, "frame %d" % t, (4, RES - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1,
                        cv2.LINE_AA)
            panels.append(im)
        video.append(np.concatenate(panels, 1))
    mediapy.write_video(path, video, fps=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis", default="")
    ap.add_argument("--stacking", default="")
    ap.add_argument("--robotap", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "objlab"))
    ap.add_argument("--sam-ckpt", default=os.path.join(HERE, "ckpt", "sam2.1_hiera_small.pt"))
    ap.add_argument("--sam-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from sam2.build_sam import build_sam2_video_predictor
    sam = build_sam2_video_predictor(args.sam_cfg, args.sam_ckpt, device=DEV)

    offline = build_cotracker(os.path.join(HERE, "ckpt", "scaled_offline.pth"), offline=True, window_len=60)
    pred = EvaluationPredictor(offline, interp_shape=(384, 512), grid_size=5, local_grid_size=8,
                               single_point=False, n_iters=6).to(DEV).eval()
    online = CoTrackerOnlinePredictor(checkpoint=os.path.join(HERE, "ckpt", "scaled_online.pth"), window_len=16).to(DEV)
    data = load(args)
    results = []
    for key in VIDEOS:
        if key not in data:
            print("missing", key, flush=True)
            continue
        frames, pts, occ, q = prep(data[key])
        T0 = len(frames)
        if T0 > MAXT:  # keep the first 300 frames and the points that start in them
            keep = q[:, 0] < MAXT
            frames, pts, occ, q = frames[:MAXT], pts[keep][:, :MAXT], occ[keep][:, :MAXT], q[keep]
        T = len(frames)
        t0 = time.time()
        cache = os.path.join(args.out, "sam_%s_%s.npz" % (key[0], str(key[1])[:40]))
        if os.path.exists(cache):
            c = np.load(cache)
            group_of, label, area, centre, G = c["group_of"], c["label"], c["area"], c["centre"], int(c["G"])
        else:
            group_of, label, area, centre, G = sam_objects(sam, frames, q, os.path.join(args.out, "_frames"))
            np.savez_compressed(cache, group_of=group_of, label=label, area=area, centre=centre, G=G)
        sam_s = time.time() - t0
        v = to_video(frames)
        runs = {"online": run_online(online, v, q)}
        if T <= 166:
            runs["whole video"] = run_full(pred, v, q)
        counts = {}
        for base in list(runs):
            tr, vi = runs[base]
            o = object_fix(tr, vi, q, group_of, label, area, centre)          # first version, for reference
            runs["%s + old object check" % base] = o[:2]
            counts["%s + old object check" % base] = o[2]
            for nm, shp in [("strict jump check", None), ("strict + shape (affine)", "affine"),
                            ("strict + shape (perspective)", "perspective")]:
                o = object_fix_strict(tr, vi, q, group_of, label, area, centre, shape=shp)
                runs["%s + %s" % (base, nm)] = o[:2]
                counts["%s + %s" % (base, nm)] = o[2]
        rec = {"dataset": key[0], "video": str(key[1]), "frames": T, "frames_in_full_video": T0,
               "points": int(len(q)), "objects": int(G), "sam_seconds": round(sam_s, 1), "changes": counts,
               "score": {k: {k2: round(100 * x, 1) for k2, x in score(q, occ, pts, r[1], r[0]).items()}
                         for k, r in runs.items()}}
        results.append(rec)
        print("%-9s %-34s frames %4d objects %2d  " % (key[0], str(key[1])[:34], T, G) + "  ".join(
            "%s %.1f" % (k, s["average_jaccard"]) for k, s in rec["score"].items()), flush=True)
        try:
            ours = "online + strict + shape (perspective)"
            video_panels(frames, pts, occ, label, [runs["online"], runs[ours], runs[ours]],
                         ["online model", "online + object-aware (ours)", "SAM 2 objects + ours"],
                         os.path.join(args.out, "%s_%s.mp4" % (key[0], str(key[1])[:40])))
        except Exception as ex:
            print("video failed:", repr(ex), flush=True)
        del v
        torch.cuda.empty_cache()
    import json
    json.dump(results, open(os.path.join(args.out, "object_lab.json"), "w"), indent=1)
    print("OBJ_START")
    print(json.dumps(results))
    print("OBJ_END")


if __name__ == "__main__":
    main()
