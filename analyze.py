"""Metrics, the occlusion study and the motion prior, from saved predictions.

    python analyze.py

Reads preds/*.npz (from run_davis.py) and writes results/results.json,
results/results.md and the figures in results/.

1. Reproduction: AJ, delta_avg and OA with the repo's own compute_tapvid_metrics,
   visibility threshold 0.6, averaged over videos (the TAP-Vid convention).
2. Occlusion study: DAVIS has no ground truth for a point while it is hidden, so we
   measure where the tracker puts the point when it comes back. For every occlusion
   gap in a track (after its query frame), we take the first 3 visible frames after
   the gap and record the position error, grouped by gap length.
3. Motion prior: on frames the model itself marks as occluded, replace its position
   with an extrapolation from the frames before the occlusion. Two variants:
   constant velocity (damped), and neighbour motion (the median displacement of
   nearby tracks the model still sees). Scored with the same metrics.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "co-tracker"))
from cotracker.evaluation.core.eval_utils import compute_tapvid_metrics  # noqa: E402

THR = 0.6
OUT = os.path.join(HERE, "results")
BINS = [(1, 5), (6, 20), (21, 10 ** 6)]
BIN_NAMES = ["1-5 frames", "6-20 frames", "over 20 frames"]
VARIANTS = ["model", "constant velocity", "neighbour motion", "50/50 blend", "matched neighbours",
            "model + matched (average)"]


def metrics(queries, occluded, points, pred_vis, traj):
    """One video. queries [N,3] t,x,y; occluded [N,T]; points [N,T,2]; pred_vis [T,N] bool; traj [T,N,2]."""
    q = np.stack([queries[:, 0], queries[:, 2], queries[:, 1]], 1)[None]  # t, y, x
    m = compute_tapvid_metrics(q, occluded[None], points[None], ~pred_vis.T[None],
                               traj.transpose(1, 0, 2)[None], query_mode="first")
    return {k: float(np.mean(v)) for k, v in m.items()}


def gaps(occ_row, start):
    """(first hidden frame, gap length, first frame after) for each hidden run after `start`."""
    out, t, T = [], start + 1, len(occ_row)
    while t < T:
        if occ_row[t]:
            s = t
            while t < T and occ_row[t]:
                t += 1
            if t < T:
                out.append((s, t - s, t))
        t += 1
    return out


def constant_velocity(traj, vis, damp=0.9, k=5):
    out = traj.copy()
    T, N, _ = traj.shape
    for n in range(N):
        last_seen = None
        for t in range(T):
            if vis[t, n]:
                last_seen = t
                continue
            if last_seen is None:
                continue
            seen = [s for s in range(max(0, last_seen - k), last_seen + 1) if vis[s, n]]
            if len(seen) < 2:
                out[t, n] = traj[last_seen, n]
                continue
            v = (traj[seen[-1], n] - traj[seen[0], n]) / (seen[-1] - seen[0])
            steps = t - last_seen
            out[t, n] = traj[last_seen, n] + v * (1 - damp ** steps) / (1 - damp)
    return out


def neighbour_motion(traj, vis, radius=40.0):
    out = traj.copy()
    T, N, _ = traj.shape
    for n in range(N):
        last_seen = None
        for t in range(T):
            if vis[t, n]:
                last_seen = t
                continue
            if last_seen is None:
                continue
            others = [m for m in range(N) if m != n and vis[last_seen, m] and vis[t, m]
                      and np.linalg.norm(traj[last_seen, m] - traj[last_seen, n]) < radius]
            if others:
                d = np.median([traj[t, m] - traj[last_seen, m] for m in others], axis=0)
                out[t, n] = traj[last_seen, n] + d
            else:
                out[t, n] = traj[last_seen, n]
    return out


def matched_neighbours(traj, vis, radius=64.0, k=5, tau=1.0, min_n=3):
    """Our prior: follow only the neighbours that moved WITH the point before it was hidden.

    The idea comes from line-of-sight occlusion (as in Longshadow, where a hill blocks the Sun):
    a point disappears because something passes in front of it, and the visible points
    closest to it are often on that occluder. Plain neighbour motion follows them and gets
    dragged away. Here a neighbour counts only if, over the last k frames before the point
    was hidden, its velocity was within tau px/frame of the point's own velocity, so it is
    most likely on the same surface and not on the occluder. With fewer than min_n such
    neighbours, or no velocity history, we keep the model's own estimate.
    """
    out = traj.copy()
    T, N, _ = traj.shape
    for n in range(N):
        last_seen, keep = None, None
        for t in range(T):
            if vis[t, n]:
                last_seen, keep = t, None
                continue
            if last_seen is None:
                continue
            if keep is None:                      # choose the neighbours once per occlusion
                s = last_seen
                hist = [u for u in range(max(0, s - k), s + 1) if vis[u, n]]
                keep = []
                if len(hist) >= 2:
                    v_n = (traj[hist[-1], n] - traj[hist[0], n]) / (hist[-1] - hist[0])
                    for m in range(N):
                        if m == n or not vis[s, m] or np.linalg.norm(traj[s, m] - traj[s, n]) > radius:
                            continue
                        hm = [u for u in hist if vis[u, m]]
                        if len(hm) < 2:
                            continue
                        v_m = (traj[hm[-1], m] - traj[hm[0], m]) / (hm[-1] - hm[0])
                        if np.linalg.norm(v_m - v_n) < tau:
                            keep.append(m)
            ok = [m for m in keep if vis[t, m]]
            if len(ok) >= min_n:
                d = np.median([traj[t, m] - traj[last_seen, m] for m in ok], axis=0)
                out[t, n] = traj[last_seen, n] + d
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(HERE, "preds", "*.npz")))
    per_video, reapp = {}, {"model": [[] for _ in BINS], "constant velocity": [[] for _ in BINS],
                            "neighbour motion": [[] for _ in BINS],
                            "50/50 blend": [[] for _ in BINS], "matched neighbours": [[] for _ in BINS],
                            "model + matched (average)": [[] for _ in BINS]}
    steady = []
    for f in files:
        d = np.load(f)
        traj, vis_p, pts, occ, qs = d["traj"], d["vis"], d["points"], d["occluded"], d["queries"]
        vis = vis_p > THR
        nb = neighbour_motion(traj, vis)
        mn = matched_neighbours(traj, vis)
        variants = {"model": traj, "constant velocity": constant_velocity(traj, vis),
                    "neighbour motion": nb, "50/50 blend": 0.5 * traj + 0.5 * nb,
                    "matched neighbours": mn, "model + matched (average)": 0.5 * traj + 0.5 * mn}
        name = os.path.basename(f)[:-4]
        per_video[name] = {k: metrics(qs, occ, pts, vis, v) for k, v in variants.items()}
        for n in range(len(qs)):
            start = int(qs[n, 0])
            gl = gaps(occ[n], start)
            hidden_soon = np.zeros(occ.shape[1], bool)
            for s, L, e in gl:
                hidden_soon[e:e + 10] = True
                b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= L <= hi)
                for k, v in variants.items():
                    fr = [t for t in range(e, min(e + 3, occ.shape[1])) if not occ[n, t]]
                    if fr:
                        reapp[k][b].append(float(np.mean(np.linalg.norm(v[fr, n] - pts[n, fr], axis=1))))
            for t in range(start + 1, occ.shape[1]):
                if not occ[n, t] and not hidden_soon[t] and not occ[n, :t].any():
                    steady.append(float(np.linalg.norm(traj[t, n] - pts[n, t])))

    keys = ["average_jaccard", "average_pts_within_thresh", "occlusion_accuracy"]
    summary = {k: {m: 100 * float(np.mean([pv[k][m] for pv in per_video.values()])) for m in keys}
               for k in VARIANTS}
    rng = np.random.default_rng(0)

    def ci(xs):
        xs = np.asarray(xs)
        if len(xs) == 0:
            return [None, None, None, 0]
        b = [np.median(rng.choice(xs, len(xs))) for _ in range(2000)]
        return [float(np.median(xs)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(xs)]

    occlusion = {k: {BIN_NAMES[i]: ci(v[i]) for i in range(len(BINS))} for k, v in reapp.items()}
    occlusion["model"]["never hidden (reference)"] = ci(steady)
    res = {"videos": len(files), "summary": summary, "reappearance_error_px_median_ci_n": occlusion,
           "per_video": per_video}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    lines = ["# CoTracker3 on TAP-Vid-DAVIS (query first, %d videos)" % len(files), "",
             "| positions on hidden frames | AJ | delta_avg | OA |", "|---|---|---|---|"]
    for k, v in summary.items():
        lines.append("| %s | %.1f | %.1f | %.1f |" % (k, v[keys[0]], v[keys[1]], v[keys[2]]))
    lines += ["", "Error (px, 256x256) in the first 3 visible frames after an occlusion, median [95% CI] (n):", "",
              "| gap length | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for name in BIN_NAMES:
        row = [occlusion[k][name] for k in VARIANTS]
        lines.append("| %s | " % name + " | ".join(
            "%.2f [%.2f, %.2f] (%d)" % tuple(r) if r[0] is not None else "-" for r in row) + " |")
    s = occlusion["model"]["never hidden (reference)"]
    lines.append("| never hidden (reference) | %.2f [%.2f, %.2f] (%d) |" % tuple(s) + " |" * (len(VARIANTS) - 1))
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = np.arange(len(BIN_NAMES))
    for j, k in enumerate(VARIANTS):
        med = [occlusion[k][b][0] or np.nan for b in BIN_NAMES]
        lo = [occlusion[k][b][1] or np.nan for b in BIN_NAMES]
        hi = [occlusion[k][b][2] or np.nan for b in BIN_NAMES]
        ax.errorbar(xs + (j - 2.5) * 0.07, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)],
                    fmt="o-", capsize=3, label=k)
    ax.axhline(s[0], color="grey", ls="--", lw=1, label="never hidden")
    ax.set_xticks(xs, BIN_NAMES)
    ax.set_xlabel("length of the occlusion")
    ax.set_ylabel("error after reappearing (px)")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "reappearance_error.png"), dpi=160)


if __name__ == "__main__":
    main()
