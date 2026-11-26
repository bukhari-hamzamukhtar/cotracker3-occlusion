"""Run CoTracker3 (offline) on TAP-Vid-DAVIS, query-first, and save every prediction.

    python run_davis.py                 # all videos
    python run_davis.py --limit 2       # quick check

Follows the repo's own protocol (cotracker/evaluation/evaluate.py with
offline_model=True, window_len=60): frames resized to 256x256, query = first
visible frame of each track, joint tracking with a 5x5 support grid, 6 iterations,
model input 384x512. Predictions go to preds/<video>.npz so the analysis and the
motion prior can be run later without the model.
"""
import argparse
import io
import os
import pickle
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "co-tracker"))
from cotracker.models.build_cotracker import build_cotracker  # noqa: E402
from cotracker.models.evaluation_predictor import EvaluationPredictor  # noqa: E402

RES = 256


def load_video(entry):
    frames = entry["video"]
    if isinstance(frames[0], bytes):
        frames = np.array([np.array(Image.open(io.BytesIO(f)).convert("RGB")) for f in frames])
    frames = np.stack([np.array(Image.fromarray(f).resize((RES, RES), Image.LANCZOS)) for f in frames])
    points = entry["points"] * np.array([RES - 1, RES - 1])      # [N, T, 2] x, y
    occluded = entry["occluded"].astype(bool)                     # [N, T]
    keep = (~occluded).sum(1) > 0
    points, occluded = points[keep], occluded[keep]
    first = np.array([np.where(~o)[0][0] for o in occluded])
    queries = np.stack([first, points[np.arange(len(first)), first, 0],
                        points[np.arange(len(first)), first, 1]], 1)  # [N, 3] t, x, y
    return frames, points, occluded, queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=os.path.join(HERE, "data", "tapvid_davis", "tapvid_davis.pkl"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "ckpt", "scaled_offline.pth"))
    ap.add_argument("--out", default=os.path.join(HERE, "preds"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count())
    os.makedirs(args.out, exist_ok=True)
    data = pickle.load(open(args.pkl, "rb"))
    names = sorted(data)[: args.limit or None]

    model = build_cotracker(args.ckpt, offline=True, window_len=60)
    predictor = EvaluationPredictor(model, interp_shape=(384, 512), grid_size=5,
                                    local_grid_size=8, single_point=False, n_iters=6).eval()

    for i, name in enumerate(names):
        path = os.path.join(args.out, name + ".npz")
        if os.path.exists(path):
            continue
        frames, points, occluded, queries = load_video(data[name])
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float()[None]  # 1 T 3 H W
        q = torch.from_numpy(queries).float()[None]
        t0 = time.time()
        with torch.no_grad():
            traj, vis = predictor(video, q)
        np.savez_compressed(path, traj=traj[0].numpy(), vis=vis[0].numpy(), points=points,
                            occluded=occluded, queries=queries)
        print("%2d/%d %-20s T=%3d N=%3d  %.0fs" % (i + 1, len(names), name, video.shape[1],
                                                   len(queries), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
