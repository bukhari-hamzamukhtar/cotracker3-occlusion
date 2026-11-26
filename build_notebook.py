"""Writes kubric_colab.ipynb: CoTracker3 on Kubric (MOVi-E validation) on a free GPU.

    python build_notebook.py

Kubric is synthetic, so it has the true position of every point while it is hidden,
which DAVIS does not. The notebook builds the TAP-Vid-Kubric tracks with Google's
own code (streamed from the public gs://kubric-public bucket), runs CoTracker3 with
the same settings as run_davis.py and saves predictions in the same format.
Download kubric_preds.zip at the end, unzip into G:/CV_Project/kubric_preds and run
analyze_kubric.py.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = r'''# 1. Setup (about 2 min). Runtime > Change runtime type > T4 GPU first.
!nvidia-smi -L
!pip -q install mediapy einops
%cd /content
!test -d co-tracker || git clone -q https://github.com/facebookresearch/co-tracker
!cd co-tracker && git checkout -q 82e02e8 || echo "using latest co-tracker"
!mkdir -p ckpt && test -s ckpt/scaled_offline.pth || wget -q -O ckpt/scaled_offline.pth https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth
!wget -q -O kubric_pt.py https://raw.githubusercontent.com/google-research/kubric/main/challenges/point_tracking/dataset.py
# Colab has no Google Cloud credentials, so download the public validation split over HTTPS (64 files, 6.6 GB)
# and point Kubric's loader at the local copy (validation only).
B = "https://storage.googleapis.com/kubric-public/tfds/movi_e/256x256/1.0.0"
!mkdir -p /content/tfds/movi_e/256x256/1.0.0
!cd /content/tfds/movi_e/256x256/1.0.0 && for f in dataset_info.json features.json instances-category.labels.txt; do wget -q -nc {B}/$$f; done
!cd /content/tfds/movi_e/256x256/1.0.0 && seq -f "%05g" 0 63 | xargs -P 16 -I@ wget -q -nc {B}/movi_e-validation.tfrecord-@-of-00064
!du -sh /content/tfds
src = open("kubric_pt.py").read()
src = src.replace("gs://kubric-public/tfds", "/content/tfds").replace("      **kwargs)

  ds = ds[split]", "      split=split, **kwargs)
")
assert "split=split, **kwargs)" in src
open("kubric_pt.py", "w").write(src)

# Kubric's code needs one function from tensorflow_graphics, which often fails to install.
# This is the same formula (quaternion x, y, z, w to a rotation matrix).
import os
os.makedirs("tensorflow_graphics/geometry/transformation", exist_ok=True)
for d in ["tensorflow_graphics", "tensorflow_graphics/geometry"]:
    open(d + "/__init__.py", "w").close()
open("tensorflow_graphics/geometry/transformation/__init__.py", "w").write("from . import rotation_matrix_3d\n")
open("tensorflow_graphics/geometry/transformation/rotation_matrix_3d.py", "w").write("""
import tensorflow as tf
def from_quaternion(quaternion):
    q = tf.convert_to_tensor(quaternion)
    x, y, z, w = tf.unstack(q, axis=-1)
    tx, ty, tz = 2.0 * x, 2.0 * y, 2.0 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    m = tf.stack((1.0 - (tyy + tzz), txy - twz, txz + twy,
                  txy + twz, 1.0 - (txx + tzz), tyz - twx,
                  txz - twy, tyz + twx, 1.0 - (txx + tyy)), axis=-1)
    return tf.reshape(m, tf.concat((tf.shape(q)[:-1], (3, 3)), axis=-1))
""")
print("setup done")
'''

RUN = r'''# 2. Build Kubric tracks and run CoTracker3 (about 10 min for 250 videos on a T4).
N_VIDEOS = 250          # the MOVi-E validation split has 250 videos
FRAMES_FOR = 20         # also save the frames of the first 20 videos, for figures

import os, sys, time
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")   # TF builds the tracks on CPU, the GPU is for PyTorch
tf.random.set_seed(0)                      # same tracks on every run
import torch
sys.path[:0] = ["/content", "/content/co-tracker"]
import kubric_pt
from cotracker.models.build_cotracker import build_cotracker
from cotracker.models.evaluation_predictor import EvaluationPredictor

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
model = build_cotracker("/content/ckpt/scaled_offline.pth", offline=True, window_len=60)
pred = EvaluationPredictor(model, interp_shape=(384, 512), grid_size=5, local_grid_size=8,
                           single_point=False, n_iters=6).to(dev).eval()

ds = kubric_pt.create_point_tracking_dataset(split="validation", shuffle_buffer_size=None, repeat=False,
                                             random_crop=False, tracks_to_sample=256,
                                             num_parallel_point_extraction_calls=4)
os.makedirs("/content/kubric_preds", exist_ok=True)
t0 = time.time()
for i, d in enumerate(ds.as_numpy_iterator()):
    if i >= N_VIDEOS:
        break
    path = "/content/kubric_preds/kubric_%03d.npz" % i
    if os.path.exists(path):
        continue
    video = np.clip(np.round((d["video"] + 1) * 127.5), 0, 255).astype(np.uint8)   # T H W 3
    occ = d["occluded"].astype(bool)                     # N T
    pts = d["target_points"].astype(np.float32)          # N T 2, x y in pixels (256x256)
    keep = (~occ).any(1)
    occ, pts = occ[keep], pts[keep]
    first = np.argmax(~occ, 1)                           # query = first visible frame
    idx = np.arange(len(first))
    queries = np.stack([first, pts[idx, first, 0], pts[idx, first, 1]], 1).astype(np.float32)
    v = torch.from_numpy(video).permute(0, 3, 1, 2).float()[None].to(dev)
    with torch.no_grad():
        traj, vis = pred(v, torch.from_numpy(queries)[None].to(dev))
    extra = {"frames": video} if i < FRAMES_FOR else {}
    np.savez_compressed(path, traj=traj[0].cpu().numpy(), vis=vis[0].cpu().numpy(), points=pts,
                        occluded=occ, queries=queries, **extra)
    if i % 10 == 0:
        print("%3d  T=%d N=%d  hidden frames %.0f%%  %.0fs" % (i, video.shape[0], len(queries),
              100 * occ.mean(), time.time() - t0), flush=True)
print("done:", len(os.listdir("/content/kubric_preds")), "videos")
'''

CHECK = r'''# 3. Quick check: AJ, delta_avg, OA (query first) and error on hidden points.
import glob
from cotracker.evaluation.core.eval_utils import compute_tapvid_metrics
ms, hid = [], []
for f in sorted(glob.glob("/content/kubric_preds/*.npz")):
    d = np.load(f)
    q = d["queries"][:, [0, 2, 1]][None]
    m = compute_tapvid_metrics(q, d["occluded"][None], d["points"][None], ~(d["vis"] > 0.6).T[None],
                               d["traj"].transpose(1, 0, 2)[None], query_mode="first")
    ms.append({k: float(np.mean(v)) for k, v in m.items()})
    T = d["occluded"].shape[1]
    after = np.arange(T)[None] > d["queries"][:, :1]
    mask = d["occluded"] & after
    err = np.linalg.norm(d["traj"].transpose(1, 0, 2) - d["points"], axis=-1)[mask]
    hid.extend(err.tolist())
for k in ["average_jaccard", "average_pts_within_thresh", "occlusion_accuracy"]:
    print("%-28s %.1f" % (k, 100 * np.mean([m[k] for m in ms])))
print("median error on hidden frames: %.2f px (%d frames)" % (np.median(hid), len(hid)))
'''

ENHANCE = r'''# 4. Optional: classic image enhancement on DAVIS (gamma, log, CLAHE, Fourier high-boost), about 15 min.
# Upload run_davis.py and davis_enhance.py from the project to /content first.
!cd /content && test -s tapvid_davis/tapvid_davis.pkl || (wget -q https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip && unzip -q -o tapvid_davis.zip)
!cd /content && python davis_enhance.py --pkl tapvid_davis/tapvid_davis.pkl
'''

LONG = r'''# 5. Long videos: the offline model's memory limit, chunked tracking and the online model (about 1.5 hours).
# Upload run_davis.py and long_video.py to /content first. RoboTAP is a 13.5 GB download.
import glob, os
%cd /content
!test -s ckpt/scaled_online.pth || wget -q -O ckpt/scaled_online.pth https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth
find = lambda n: glob.glob('/content/' + n) + glob.glob('/content/*/' + n)
if not find('tapvid_rgb_stacking.pkl'):
    !wget -q https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip && unzip -q -o tapvid_rgb_stacking.zip && rm tapvid_rgb_stacking.zip
if not find('robotap_split0.pkl'):
    !wget -q https://storage.googleapis.com/dm-tapnet/robotap/robotap.zip && unzip -q -o robotap.zip && rm robotap.zip
STK, RBT = find('tapvid_rgb_stacking.pkl')[0], os.path.dirname(find('robotap_split0.pkl')[0])
!cd /content && python long_video.py --stacking {STK} --robotap {RBT} --robotap-per-split 6
!cd /content && python long_video.py --davis tapvid_davis/tapvid_davis.pkl --skip-memory
'''

ZIP = r'''# 6. Download the predictions.
!cd /content && zip -q -r kubric_preds.zip kubric_preds && ls -lh kubric_preds.zip
try:
    from google.colab import files
    files.download("/content/kubric_preds.zip")
except ImportError:
    print("Not on Colab: download /content/kubric_preds.zip from the file panel.")
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [cell("# CoTracker3 on Kubric: error on hidden points\nSet the runtime to a T4 GPU, then Run all.",
                     "markdown"), cell(SETUP), cell(RUN), cell(CHECK), cell(ENHANCE), cell(LONG), cell(ZIP)]}
out = os.path.join(HERE, "kubric_colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print(out)
