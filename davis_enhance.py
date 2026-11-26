"""Does classic image enhancement help CoTracker3? (GPU; run on Colab)

    python davis_enhance.py --pkl tapvid_davis/tapvid_davis.pkl

Gamma, log, histogram equalisation (CLAHE) and Fourier high-boost filtering make dark or
low-contrast detail easier for a person to see. They cannot show what is behind an
object, but they might help points that sit in shadow or low light, which a tracker can
lose or wrongly call hidden. Each enhancement is applied to every frame, CoTracker3 runs
with the same settings as run_davis.py, and we score all points and the darkest quarter
of points (lowest brightness around the query point).
"""
import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "co-tracker"))
from cotracker.evaluation.core.eval_utils import compute_tapvid_metrics  # noqa: E402
from cotracker.models.build_cotracker import build_cotracker  # noqa: E402
from cotracker.models.evaluation_predictor import EvaluationPredictor  # noqa: E402
from run_davis import load_video  # noqa: E402

KEYS = ["average_jaccard", "average_pts_within_thresh", "occlusion_accuracy"]


def gamma(f, g=0.5):
    return (255 * (f / 255.0) ** g).astype(np.uint8)


def log_t(f):
    return (255 * np.log1p(f.astype(np.float32)) / np.log(256)).astype(np.uint8)


def clahe(f):
    c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    lab[..., 0] = c.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def fourier_boost(f, sigma=0.05, k=1.0):
    """High-boost in the frequency domain: add back k times the high frequencies."""
    H, W = f.shape[:2]
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    low = np.exp(-(fx ** 2 + fy ** 2) / (2 * sigma ** 2))
    x = f.astype(np.float32)
    lowpass = np.real(np.fft.ifft2(np.fft.fft2(x, axes=(0, 1)) * low[..., None], axes=(0, 1)))
    return np.clip(x + k * (x - lowpass), 0, 255).astype(np.uint8)


ENH = {"original": lambda f: f, "gamma 0.5": gamma, "log": log_t, "CLAHE": clahe, "Fourier high-boost": fourier_boost}


def scores(q, occ, pts, vis, traj):
    qq = np.stack([q[:, 0], q[:, 2], q[:, 1]], 1)[None]
    m = compute_tapvid_metrics(qq, occ[None], pts[None], ~vis.T[None], traj.transpose(1, 0, 2)[None], query_mode="first")
    return {k: float(np.mean(m[k])) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "enhance_results.json"))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_cotracker(os.path.join(HERE, "ckpt", "scaled_offline.pth"), offline=True, window_len=60)
    pred = EvaluationPredictor(model, interp_shape=(384, 512), grid_size=5, local_grid_size=8,
                               single_point=False, n_iters=6).to(dev).eval()
    data = pickle.load(open(args.pkl, "rb"))
    videos = {name: load_video(data[name]) for name in sorted(data)}
    del data

    # brightness around each query point on the original frame (9x9 patch, grey)
    bright = {}
    for name, (frames, pts, occ, q) in videos.items():
        b = []
        for t, x, y in q:
            g = frames[int(t)].mean(-1)
            xi, yi = int(round(x)), int(round(y))
            b.append(g[max(0, yi - 4):yi + 5, max(0, xi - 4):xi + 5].mean())
        bright[name] = np.array(b)
    cut = np.percentile(np.concatenate(list(bright.values())), 25)

    res = {"dark_cutoff_grey_level": float(cut), "variants": {}}
    for ename, fn in ENH.items():
        allv, dark = [], []
        for name, (frames, pts, occ, q) in videos.items():
            f2 = np.stack([fn(f) for f in frames])
            v = torch.from_numpy(f2).permute(0, 3, 1, 2).float()[None].to(dev)
            with torch.no_grad():
                traj, vis = pred(v, torch.from_numpy(q).float()[None].to(dev))
            traj, vis = traj[0].cpu().numpy(), vis[0].cpu().numpy() > 0.6
            allv.append(scores(q, occ, pts, vis, traj))
            d = bright[name] < cut
            if d.any():
                dark.append(scores(q[d], occ[d], pts[d], vis[:, d], traj[:, d]))
        res["variants"][ename] = {"all": {k: 100 * np.mean([s[k] for s in allv]) for k in KEYS},
                                  "dark quarter": {k: 100 * np.mean([s[k] for s in dark]) for k in KEYS},
                                  "dark videos": len(dark)}
        print(ename, json.dumps(res["variants"][ename]), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
