"""Figures for the long-video experiment, from results/long_results.json.

    python plot_long.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def main():
    r = json.load(open(os.path.join(OUT, "long_results.json")))
    mem = {int(k): v for k, v in r["memory"].items()}
    Ts = sorted(mem)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. memory and time against video length
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    style = {"full": ("offline, whole video", "C0"), "chunk-conf": ("offline, 60-frame chunks", "C2"),
             "online": ("online model", "C3")}
    for m, (label, c) in style.items():
        xs = [T for T in Ts if mem[T][m]["peak_gb"] != "OOM"]
        axs[0].plot(xs, [mem[T][m]["peak_gb"] for T in xs], "o-", color=c, label=label)
        axs[1].plot(xs, [mem[T][m]["seconds"] for T in xs], "o-", color=c, label=label)
    oom = [T for T in Ts if mem[T]["full"]["peak_gb"] == "OOM"]
    axs[0].scatter(oom, [15.0] * len(oom), marker="x", color="C0", s=60, zorder=5, label="whole video: out of memory")
    axs[0].axhline(15.0, color="red", ls="--", lw=1)
    axs[0].text(Ts[-1], 14.2, "T4 GPU limit (15 GB)", fontsize=8, color="red", ha="right")
    axs[0].scatter([250, 500, 750, 1000], [11.8] * 4, marker="_", s=0)  # keep the axis range
    axs[0].set_ylim(0, 16.5)
    axs[0].set_xlabel("video length (frames)")
    axs[0].set_ylabel("peak GPU memory (GB)")
    axs[1].set_xlabel("video length (frames)")
    axs[1].set_ylabel("time (s)")
    axs[0].legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.39))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "long_memory.png"), dpi=160)

    # 2. RoboTAP accuracy by video length
    rows = r["summary"]["robotap"]["by_length_AJ"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    methods = [("chunk-naive", "60-frame chunks, naive handoff", "#f4a259"),
               ("chunk-conf", "60, confident handoff", "#e07a1f"),
               ("chunk-anchor", "60, confident + original template (ours)", "#2a9d8f"),
               ("chunk-anchor-120", "120, confident + original template (ours)", "#1d6f65"),
               ("online", "online model", "#c0392b"),
               ("chunk-oracle (ground truth)", "60, true handoff position (diagnostic)", "#bbbbbb")]
    xs = np.arange(len(rows))
    w = 0.13
    for j, (m, label, c) in enumerate(methods):
        ax.bar(xs + (j - 2.5) * w, [row[m] for row in rows], w, color=c, label=label,
               hatch="//" if "oracle" in m else None, edgecolor="white" if "oracle" in m else None)
    ax.set_xticks(xs, ["%s frames\n(%d videos)" % (row["frames"], row["n"]) for row in rows])
    ax.set_ylabel("AJ")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "long_by_length.png"), dpi=160)
    print("saved")


if __name__ == "__main__":
    main()
