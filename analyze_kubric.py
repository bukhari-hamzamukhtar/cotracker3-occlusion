"""Kubric: error on hidden points, where ground truth exists.

    python analyze_kubric.py

Reads kubric_preds/*.npz (from kubric_colab.ipynb, same format as preds/) and writes
results/kubric_results.json, results/kubric_results.md and results/kubric_hidden_error.png.

For every frame after the query where the point is truly hidden, we record the position
error, grouped by how many frames the point has been hidden so far. Same four variants
as on DAVIS: the model, and the model with each motion prior on frames it calls hidden.
Confidence intervals come from resampling videos, since frames in one video are not
independent.
"""
import glob
import json
import os

import numpy as np

from analyze import HERE, OUT, THR, VARIANTS, constant_velocity, matched_neighbours, metrics, neighbour_motion

BINS = [(1, 2), (3, 5), (6, 10), (11, 10 ** 6)]
BIN_NAMES = ["1-2 frames", "3-5 frames", "6-10 frames", "over 10 frames"]
DELTAS = [1, 2, 4, 8, 16]


def hidden_age(occ, start):
    """For each frame, how many frames the point has been hidden (0 if visible or before the query)."""
    age = np.zeros(len(occ), int)
    for t in range(start + 1, len(occ)):
        age[t] = age[t - 1] + 1 if occ[t] else 0
    return age


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(HERE, "kubric_preds", "*.npz")))
    per_video = []          # per video: summary metrics and hidden-frame errors per variant and bin
    for f in files:
        d = np.load(f)
        traj, vis, pts, occ, qs = d["traj"], d["vis"] > THR, d["points"], d["occluded"], d["queries"]
        nb = neighbour_motion(traj, vis)
        mn = matched_neighbours(traj, vis)
        var = {"model": traj, "constant velocity": constant_velocity(traj, vis),
               "neighbour motion": nb, "50/50 blend": 0.5 * traj + 0.5 * nb,
               "matched neighbours": mn, "model + matched (average)": 0.5 * traj + 0.5 * mn}
        age = np.stack([hidden_age(occ[n], int(qs[n, 0])) for n in range(len(qs))])     # N T
        rec = {"metrics": {k: metrics(qs, occ, pts, vis, v) for k, v in var.items()}, "err": {}}
        for k, v in var.items():
            e = np.linalg.norm(v.transpose(1, 0, 2) - pts, axis=-1)                         # N T
            rec["err"][k] = [e[(age >= lo) & (age <= hi)] for lo, hi in BINS]
            rec["err"][k].append(e[age > 0])                                                 # all hidden
        T = occ.shape[1]
        seen = (~occ) & (np.arange(T)[None] > qs[:, :1])
        rec["visible_err"] = np.linalg.norm(traj.transpose(1, 0, 2) - pts, axis=-1)[seen]
        per_video.append(rec)

    rng = np.random.default_rng(0)
    names = BIN_NAMES + ["all hidden frames"]

    def stat(get):
        """Median error and delta_hidden pooled over videos, with a 95% CI from resampling videos."""
        def one(idx):
            x = np.concatenate([get(per_video[i]) for i in idx])
            return np.median(x), 100 * np.mean([(x < t).mean() for t in DELTAS]), len(x)
        allidx = np.arange(len(per_video))
        med, dl, n = one(allidx)
        boot = np.array([one(rng.choice(allidx, len(allidx)))[:2] for _ in range(500)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        return {"median_px": [float(med), float(lo[0]), float(hi[0])],
                "delta_hidden": [float(dl), float(lo[1]), float(hi[1])], "n": int(n)}

    hidden = {k: {names[b]: stat(lambda r, k=k, b=b: r["err"][k][b]) for b in range(len(names))}
              for k in VARIANTS}
    visible = stat(lambda r: r["visible_err"])
    keys = ["average_jaccard", "average_pts_within_thresh", "occlusion_accuracy"]
    summary = {k: {m: 100 * float(np.mean([r["metrics"][k][m] for r in per_video])) for m in keys}
               for k in VARIANTS}
    res = {"videos": len(files), "summary": summary, "hidden": hidden, "visible_reference": visible,
           "hidden_frames_per_video": float(np.mean([len(r["err"]["model"][-1]) for r in per_video]))}
    json.dump(res, open(os.path.join(OUT, "kubric_results.json"), "w"), indent=1)

    L = ["# CoTracker3 on Kubric MOVi-E validation (query first, %d videos)" % len(files), "",
         "| positions on hidden frames | AJ | delta_avg | OA |", "|---|---|---|---|"]
    L += ["| %s | %.1f | %.1f | %.1f |" % ((k,) + tuple(summary[k][m] for m in keys)) for k in VARIANTS]
    L += ["", "Error on truly hidden frames, by how long the point has been hidden. "
          "Median px [95% CI over videos]; delta_hidden = share within 1,2,4,8,16 px.", "",
          "| hidden for | n frames | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
    for b in names:
        L.append("| %s | %d | " % (b, hidden["model"][b]["n"]) + " | ".join(
            "%.2f [%.2f, %.2f] / %.1f" % (tuple(hidden[k][b]["median_px"]) + (hidden[k][b]["delta_hidden"][0],))
            for k in VARIANTS) + " |")
    L.append("| visible (reference) | %d | %.2f [%.2f, %.2f] / %.1f |" % (
        (visible["n"],) + tuple(visible["median_px"]) + (visible["delta_hidden"][0],)) + " |" * (len(VARIANTS) - 1))
    open(os.path.join(OUT, "kubric_results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(res)


def plot(res):
    hidden, visible = res["hidden"], res["visible_reference"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = np.arange(len(BIN_NAMES))
    for j, k in enumerate([v for v in VARIANTS if v in hidden]):
        m = np.array([hidden[k][b]["median_px"] for b in BIN_NAMES])
        ax.errorbar(xs + (j - 2.5) * 0.07, m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
                    fmt="o-", capsize=3, label=k)
    ax.axhline(visible["median_px"][0], color="grey", ls="--", lw=1, label="visible frames")
    ax.set_xticks(xs, BIN_NAMES)
    ax.set_xlabel("frames the point has been hidden")
    ax.set_ylabel("error while hidden (px)")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kubric_hidden_error.png"), dpi=160)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--plot"]:      # redraw from results/kubric_results.json only
        plot(json.load(open(os.path.join(OUT, "kubric_results.json"))))
    else:
        main()
