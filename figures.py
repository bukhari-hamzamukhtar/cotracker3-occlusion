"""One figure from a real video: a point that is hidden for a long time.

    python figures.py

Picks the track with the longest occlusion gap in TAP-Vid-DAVIS and draws it on
four frames (before, during and after the gap): ground truth in green, the model
in red (hollow when the model says the point is hidden), neighbour motion in blue.
"""
import glob
import os
import pickle

import numpy as np
from PIL import Image

from analyze import HERE, OUT, THR, gaps, neighbour_motion
from run_davis import RES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    best = None
    for f in sorted(glob.glob(os.path.join(HERE, "preds", "*.npz"))):
        d = np.load(f)
        for n in range(len(d["queries"])):
            for s, L, e in gaps(d["occluded"][n], int(d["queries"][n, 0])):
                if best is None or L > best[2]:
                    best = (f, n, L, s, e)
    f, n, L, s, e = best
    name = os.path.basename(f)[:-4]
    d = np.load(f)
    traj, vis = d["traj"], d["vis"] > THR
    nb = neighbour_motion(traj, vis)
    pts = d["points"]
    entry = pickle.load(open(os.path.join(HERE, "data", "tapvid_davis", "tapvid_davis.pkl"), "rb"))[name]
    frames = entry["video"]
    T = len(frames)
    show = [max(s - 1, 0), s + L // 3, s + 2 * L // 3, min(e + 1, T - 1)]
    labels = ["before (visible)", "hidden", "hidden", "back in view"]

    fig, axs = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, t, lab in zip(axs, show, labels):
        img = Image.fromarray(frames[t]).resize((RES, RES))
        ax.imshow(img)
        ax.plot(*traj[max(s - 15, 0):t + 1, n].T, color="red", lw=1, alpha=0.6)
        if not d["occluded"][n, t]:
            ax.scatter(*pts[n, t], s=70, facecolors="none", edgecolors="lime", lw=2, label="ground truth")
        ax.scatter(*traj[t, n], s=40, c="red" if vis[t, n] else "none", edgecolors="red", lw=1.5,
                   label="CoTracker3")
        if not vis[t, n]:
            ax.scatter(*nb[t, n], s=40, marker="x", c="deepskyblue", lw=1.5, label="neighbour motion")
        ax.set_title("frame %d: %s" % (t, lab), fontsize=9)
        ax.axis("off")
    handles = {h.get_label(): h for a in axs for h in a.collections}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("%s, track %d: hidden for %d frames" % (name, n, L), fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, "long_occlusion_example.png"), dpi=150)
    print(name, n, L, s, e)


if __name__ == "__main__":
    main()
