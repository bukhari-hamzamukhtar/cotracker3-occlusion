# Tracking Through Occlusion and Long Videos: CoTracker3 on DAVIS, Kubric, RGB-Stacking and RoboTAP

Computer Vision semester project. Syed Hamza Mukhtar Bukhari (2023682), Syed Ahmad Shah (2023667).

Paper: Karaev et al., *CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos*, 2024 ([arXiv](https://arxiv.org/abs/2410.11831), [code](https://github.com/facebookresearch/co-tracker)).

We did four things:

1. **Reproduced** the released CoTracker3 offline model on all 30 TAP-Vid-DAVIS videos.
2. **Measured** how tracking error grows with the length of an occlusion: on DAVIS after the point comes back, and on 250 synthetic Kubric videos, where the true position of a hidden point is known, during the occlusion itself.
3. **Tested** motion priors for hidden points, including our own occluder-aware one, and classic image enhancement (gamma, log, CLAHE, Fourier). Our prior fixes the main failure of the simple ones, but nothing beat CoTracker3 itself.
4. **Measured a limitation the authors name**, the offline model's memory limit on long videos, and tested chunked tracking with a handoff of our own. Our handoff beats the naive one on 67 of 80 long videos. We then found why chunks lose to the online model (the template is re-sampled at an estimated position at every handoff) and fixed most of it by keeping the original template: on the longest videos this more than doubles AJ (22.5 to 47.0), though the online model is still ahead.
5. **Tried three more ideas on 7 chosen videos**: a "running start" for each chunk, a DINOv2 appearance check at each handover, and object-aware tracking with SAM 2 (keep points on their own object, and use the shape of each object's points to correct drifting ones). None of them beat the online model; we report them as negative results.

DAVIS ran on a laptop CPU (Intel i5, 8 threads), 76 minutes for the full benchmark. Kubric, the enhancement test and the long-video test ran on a free Colab T4 GPU ([kubric_colab.ipynb](kubric_colab.ipynb)).

## 1. Reproduction

Protocol from the repo: query-first, frames resized to 256x256, model input 384x512, joint tracking of all points with a 5x5 support grid, 6 iterations, visibility threshold 0.6. Metrics come from the repo's own `compute_tapvid_metrics`, averaged over videos.

| | AJ | δavg (visible) | OA |
|---|---|---|---|
| Paper, Table 1 (offline, Kubric + 15k real videos) | 64.4 | 76.9 | 91.2 |
| Repo README (released checkpoint) | - | 76.9 | - |
| **Ours** (`scaled_offline.pth`) | **64.8** | **76.8** | **91.7** |

All three numbers are within 0.5 points of the paper. The paper evaluates one point at a time (`single_point=True`), while we track all points together. The README says this is the protocol that gives "similar" numbers, and that is what we see.

Per-video AJ varies a lot. blackswan scores 99.0, car-shadow 87.4 and cows 86.5. The worst are parkour (26.7), shooting (42.6) and libby (43.6), with fast motion, small objects and long occlusions.

## 2. What happens to a point after it is hidden

DAVIS has no ground truth for a point while it is hidden. So we measure where the tracker puts the point **when it comes back**. For every occlusion gap in a track, we take the first 3 visible frames after the gap and record the position error, grouped by how long the point was hidden. As a reference, we use visible frames of points that were never hidden.

Median error in pixels (256x256 frames), 95% bootstrap CI, number of gaps:

| gap length | CoTracker3 |
|---|---|
| never hidden (reference) | 1.14 [1.12, 1.17] (19,154 frames) |
| 1-5 frames | 1.65 [1.50, 1.82] (272) |
| 6-20 frames | 1.88 [1.53, 2.18] (160) |
| over 20 frames | 4.08 [2.68, 9.84] (39) |

Error rises from 1.1 px for points that stay visible to 1.7 px after a short occlusion and about 4 px after a long one, and the spread grows much larger (the upper CI reaches 10 px). Short occlusions cost little. Long ones are where the tracker loses points.

![Error after reappearing](results/reappearance_error.png)

## 3. Motion priors for hidden points

While the model says a point is hidden (visibility < 0.6), we replace its position with:

- **constant velocity**: the velocity over the last 5 visible frames, damped by 0.9 per frame;
- **neighbour motion**: the point moves by the median motion of tracks within 40 px that the model still sees;
- **50/50 blend**: the average of the model and neighbour motion;
- **matched neighbours** (our idea, see section 4): like neighbour motion, but only neighbours that moved *with* the point before it was hidden count;
- **model + matched (average)**: the average of the model and matched neighbours.

| positions on hidden frames | AJ | δavg | OA |
|---|---|---|---|
| CoTracker3 | **64.8** | **76.8** | 91.7 |
| constant velocity | 64.8 | 75.6 | 91.7 |
| neighbour motion | 64.8 | 75.9 | 91.7 |
| 50/50 blend | 64.8 | 76.2 | 91.7 |
| matched neighbours | 64.8 | 76.7 | 91.7 |
| model + matched (average) | 64.8 | **76.8** | 91.7 |

Error after reappearing (median px):

| gap length | CoTracker3 | constant velocity | neighbour motion | 50/50 blend | matched neighbours | model + matched |
|---|---|---|---|---|---|---|
| 1-5 frames | **1.65** | 1.69 | 1.75 | 1.67 | 1.67 | **1.65** |
| 6-20 frames | **1.88** | 2.11 | 2.09 | 2.08 | 2.05 | 1.93 |
| over 20 frames | 4.08 | 6.93 | 4.18 | 4.08 | **3.64** | 4.08 |

On DAVIS no prior clearly beats the model. Matched neighbours comes close and has the lowest median on long gaps (3.64 vs 4.08 px), but the intervals overlap heavily (only 39 gaps), so this is not a real win. AJ and OA cannot change, because AJ only scores positions on frames the model calls visible and the priors do not change visibility.

The example below is one of the failures. The point (on a breakdancer) is hidden for 58 frames. The model loses it, and neighbour motion cannot recover it either, because the neighbours sit on a body that is rotating.

![Long occlusion example](results/long_occlusion_example.png)

## 4. Kubric: error while the point is hidden

DAVIS cannot tell us where a hidden point really is. Kubric can: it is rendered from 3D scenes, so every point has a true position on every frame, hidden or not. We used the 250 videos of the MOVi-E validation split (24 frames each, 256 tracks per video) with Google's own TAP-Vid-Kubric track code, the same CoTracker3 settings, the same query-first protocol and a fixed seed. There is no paper number for this exact setting. Kubric is close to CoTracker3's training data, so it is an easy case for the model. Overall: AJ 82.3, δavg 90.1, OA 95.4. The priors bring δavg down to between 89.5 and 90.0.

Median error in pixels on frames where the point is truly hidden, by how long it has been hidden (95% CI from resampling videos):

| hidden for | frames | CoTracker3 | constant velocity | neighbour motion | 50/50 blend | matched neighbours | model + matched |
|---|---|---|---|---|---|---|---|
| visible (reference) | 1,237,477 | 0.37 [0.36, 0.39] | | | | | |
| 1-2 frames | 45,675 | **1.65** [1.52, 1.80] | 2.30 | 4.20 | 3.19 | 1.89 [1.76, 2.03] | 1.74 [1.59, 1.88] |
| 3-5 frames | 43,624 | **3.34** [2.92, 3.78] | 5.98 | 10.94 | 7.33 | 4.13 [3.80, 4.54] | 3.67 [3.33, 4.03] |
| 6-10 frames | 41,703 | **5.74** [5.01, 6.78] | 13.31 | 20.48 | 12.69 | 7.27 [6.58, 8.05] | 6.39 [5.62, 7.33] |
| over 10 frames | 23,515 | **8.74** [7.27, 10.26] | 26.34 | 31.80 | 19.09 | 11.06 [9.85, 12.52] | 9.65 [8.41, 11.23] |

![Error while hidden](results/kubric_hidden_error.png)

What we found:

- **The model's guess drifts steadily while a point is hidden.** Error goes from 0.4 px on visible frames to 1.7 px after 1-2 hidden frames and 8.7 px after more than 10. On DAVIS we could only see the end of this, after the point came back.
- **Simple priors are much worse, and the gap grows with time.** After more than 10 hidden frames, constant velocity is 3 times worse than the model and neighbour motion 3.6 times.
- **Why neighbour motion fails, and our fix.** A point disappears because something passes in front of it, and the visible points closest to it are often on that occluder. Following them drags the hidden point away with the occluder. The idea came from line-of-sight occlusion in our NASA Space Apps project [Longshadow](https://github.com/bukhari-hamzamukhtar/longshadow), where a hill blocks the Sun: first ask what is blocking the view. *Matched neighbours* keeps only neighbours whose velocity over the 5 frames before the occlusion was within 1 px/frame of the point's own, so they are likely on the same surface and not on the occluder. It needs at least 3 such neighbours within 64 px, and otherwise keeps the model's estimate. This cuts the error of neighbour motion about 3 times (31.8 to 11.1 px after 10+ frames, and 11.4 to 4.7 px over all hidden frames), which supports the occluder explanation.
- **It still does not beat CoTracker3.** Even averaging the model with matched neighbours (9.65 px) stays behind the model alone (8.74 px). The two estimates make similar mistakes, so averaging does not cancel them. CoTracker3's attention already picks which neighbours to follow, and it also uses the image.

The settings of matched neighbours (64 px, 1 px/frame, 5 frames, 3 neighbours) were fixed before the Kubric run and not tuned.

## 5. Classic image enhancement

Gamma, log, histogram equalisation and Fourier filtering make dark or low-contrast detail easier for people to see. They cannot reveal what is behind an object, but they might help points in shadow or low light. We applied each to every DAVIS frame and reran CoTracker3 (Colab T4, [davis_enhance.py](davis_enhance.py)). "Dark quarter" is the 25% of points with the darkest 9x9 patch around the query point (grey level under 77).

| frames | AJ | δavg | OA | AJ, dark quarter | OA, dark quarter |
|---|---|---|---|---|---|
| original | **64.8** | **76.8** | **91.7** | **62.4** | **89.2** |
| gamma 0.5 (brighten) | 64.3 | 76.6 | 91.2 | 61.9 | 89.1 |
| log | 63.4 | 76.2 | 90.3 | 59.9 | 85.5 |
| CLAHE (local histogram equalisation) | 64.2 | 76.4 | 91.3 | 61.9 | 89.0 |
| Fourier high-boost (σ 0.05, k 1) | 63.8 | 76.4 | 90.8 | 61.0 | 87.9 |

Every enhancement makes tracking slightly worse, including for the darkest points. CoTracker3 was trained on normal video, and its features already handle brightness changes. Changing the image moves it away from what the model learned, and log and high-boost also amplify noise. The original run on the GPU gives the same numbers as the CPU run (64.8 / 76.8 / 91.7), which shows the two setups agree.

## 6. Long videos: the offline model's memory limit (a limitation the authors name)

The paper says the offline model's "maximum number of tracked frames is memory-bound" (Section 3.2), because it looks at the whole video at once. We measured this on a free Colab T4 (15 GB) and tested the obvious workaround: run the offline model on overlapping chunks and hand each point from one chunk to the next ([long_video.py](long_video.py)).

**How much memory?** One RGB-Stacking video, played forward and back to make it longer:

| frames | 60 | 120 | 250 | 500 | 750 | 1000 |
|---|---|---|---|---|---|---|
| offline, whole video (GB) | 6.7 | 11.8 | out of memory | out of memory | out of memory | out of memory |
| offline, 60-frame chunks (GB) | 6.7 | 6.7 | 6.8 | 7.0 | 7.2 | 7.4 |
| online model (GB) | 1.3 | 1.4 | 1.5 | 1.6 | 1.8 | 2.0 |

![Memory and time against video length](results/long_memory.png)

On a T4 the whole-video model stops somewhere between 120 and 250 frames (on RoboTAP the longest that fit was 166 frames, the shortest that did not was 215). That is under 10 seconds of 25 fps video.

**Chunking, and our handoff.** We cut the video into 60-frame chunks with 20 frames of overlap. Each point that is already being tracked has to be handed to the next chunk as a new query: a frame and a position taken from the previous chunk's prediction.

- *Naive handoff*: use the first frame of the new chunk.
- *Confident handoff* (ours): use the frame in the overlap where the model was most confident the point is visible. If the point happens to be hidden at the boundary, the naive version re-anchors it on a guess. Ours picks a frame where it can be seen.

**Accuracy (AJ / δavg / OA, query first).** RGB-Stacking: all 50 videos, 250 frames each. RoboTAP: 30 real robot videos (the first 6 of each split), 53 to 1,337 frames, median 226. DAVIS: the 16 videos longer than 60 frames (66 to 104), where the whole-video model still fits.

| method | RGB-Stacking (50) | RoboTAP (30) | DAVIS over 60 frames (16) |
|---|---|---|---|
| offline, whole video | does not fit | fits 12 of 30 | **62.4** / 75.0 / **90.1** |
| offline, 60-frame chunks, naive handoff | 57.5 / 75.9 / 85.7 | 45.2 / 63.1 / 78.0 | 57.6 / 73.0 / 87.0 |
| offline, 60-frame chunks, confident handoff (ours) | 60.9 / 78.4 / 87.3 | 47.9 / 65.4 / 79.5 | 60.2 / 75.0 / 88.6 |
| offline, 120-frame chunks, confident handoff | 68.3 / **83.1** / 90.3 | 53.3 / 69.3 / 85.1 | (same as whole video) |
| online model | **69.9** / 82.9 / **90.9** | **63.1** / **75.5** / **91.5** | 62.3 / **75.4** / 89.9 |

On the 12 RoboTAP videos where the whole-video model fits: whole video 72.7 AJ, online 72.0, 120-frame chunks 71.4, 60-frame chunks 65.7 (ours) and 63.6 (naive).

![RoboTAP AJ by video length](results/long_by_length.png)

What we found:

- **Our confident handoff helps, consistently.** It beats the naive handoff on 44 of 50 RGB-Stacking videos (+3.4 AJ on average, sign test p < 0.0001) and 23 of 30 RoboTAP videos (+2.7 AJ, p = 0.005). On the 16 DAVIS videos the gain is similar on average (+2.6 AJ) but only 9 of 16 videos improve, which is not significant.
- **Every handoff adds drift, so fewer handoffs is better.** 120-frame chunks (half as many handoffs, about 11.8 GB, still fits on a T4) beat 60-frame chunks on 49 of 50 RGB-Stacking and 26 of 30 RoboTAP videos (+7.4 and +5.4 AJ). On RoboTAP the gap to the online model grows with length: about 6 AJ for 121-300 frames, but 58.2 vs 31.4 AJ beyond 300 frames.
- **For long videos, use the online model.** It needs only 1.3 to 2 GB, it wins on 73 of 80 long videos against our 60-frame chunks, and on videos where the whole-video model fits it is within 1 AJ of it. The offline model is only slightly better, and only where it fits.

### Why do chunks lose to the online model?

We looked at what the two models do differently. Each point has a **template**: its appearance features, sampled at the query frame and position. The online model samples the template once and keeps it for the whole video. Our chunked offline tracker re-samples it at every handoff, at the *estimated* position. So any position error also changes what the next chunk tracks, and errors compound from chunk to chunk. We tested this with two more runs on the same 80 videos:

- **Oracle handoff (diagnostic, uses ground truth):** hand each point over at its true position.
- **Anchored handoff (our fix):** confident handoff, but every chunk reuses the point's original template, recorded in the chunk where it started ([`TemplateAnchor`](long_video.py)). Only the starting position comes from the previous chunk. No retraining.

| AJ / δavg / OA | RGB-Stacking (50) | RoboTAP (30) | RoboTAP over 300 frames (7), AJ |
|---|---|---|---|
| 60-frame chunks, confident handoff | 60.9 / 78.4 / 87.3 | 47.9 / 65.4 / 79.5 | 22.5 |
| **60-frame chunks, anchored (ours)** | 65.4 / 83.1 / 87.7 | 54.3 / 73.6 / 81.5 | 47.0 |
| **120-frame chunks, anchored (ours)** | 68.6 / 84.0 / 89.6 | 57.8 / 74.9 / 86.0 | 50.5 |
| online model | **69.9** / 82.9 / **90.9** | **63.1** / 75.5 / **91.5** | **58.2** |
| oracle handoff, 60 frames (ground truth) | 79.5 / 93.5 / 89.0 | 67.7 / 88.0 / 83.5 | 68.4 |

- **The gap is caused by the handoff.** With the true position at each handoff, chunked offline tracking beats the online model by about 10 AJ on RGB-Stacking and 5 on RoboTAP. Inside a chunk the offline model is the better tracker; it loses everything at the boundaries.
- **Keeping the original template fixes most of the drift on long videos.** On RoboTAP videos over 300 frames, where 60-frame chunks had collapsed (22.5 AJ), anchoring raises AJ to 47.0, more than double. Over all videos it adds 4.5 AJ on RGB-Stacking and 6.4 on RoboTAP. In a paired run on all 50 RGB-Stacking videos it wins on 40 (sign test p = 0.00002). With 120-frame chunks it reaches 68.6 on RGB-Stacking, within 1.3 AJ of the online model, and gives the best δavg of the usable methods there (84.0 vs 82.9 for online).
- **It does not beat the online model.** We tried the obvious next steps in one more run on all 50 RGB-Stacking videos, with every method on the same videos (table below).

| AJ, RGB-Stacking (50 videos, paired) | mean | vs. anchored (wins of 50) | vs. online (wins of 50) |
|---|---|---|---|
| 60-frame chunks, confident handoff | 60.9 | 10 | |
| **60-frame chunks, anchored (ours)** | **65.4** | | |
| anchored, 50/50 mix of original and fresh template | 64.1 | 19 | |
| hybrid: handoff position from the online model, original template | 65.4 | 26 (p = 0.89) | |
| hybrid with a fresh template | 64.5 | 19 | |
| hybrid with a 50/50 template mix | 65.8 | 27 | 5 |
| hybrid, 120-frame chunks | 68.3 | | 15 (p = 0.007) |
| online model | **69.9** | | |

- **Anchoring is a real, significant gain:** it beats the confident handoff on 40 of 50 videos (sign test p = 0.00002).
- **Better handoff positions from the online model do not help** (65.4 vs 65.4, 26 of 50 wins). Neither does a fresh or mixed template. So the gap to the online model is not one bad position per point. The online model carries every point's whole estimated track (all frames of the overlap) into the next window and keeps refining it. Our chunks restart each point from one position, with every frame initialised at that position. The oracle only looked so strong because its handoff frame and position came from the ground truth, with no estimation error at all.
- The next fix would be a warm start: initialise each chunk with the previous chunk's predicted track for the overlap frames, as the online model does. In CoTracker3's offline code this means changing the start of `forward()`, which we leave as future work.

### Handover lab: running start and a DINOv2 check, on 7 chosen videos

Idea: the online model passes each point's recent path into the next window, so the next chunk should get a "running start" too. We tested this on 7 hand-picked videos, short and long ([handover_lab.py](handover_lab.py), Colab T4): DAVIS car-roundabout (75 frames) and breakdance (84), RGB-Stacking videos 0 and 13 (250), and RoboTAP videos of 134, 249 and 1,231 frames.

- **Running start:** the new chunk begins from the previous chunk's predicted path and visibility over the 20 overlap frames, and after that either keeps moving at the point's last speed or holds its last position (the online model holds). This needed a small patch to the start of CoTracker3's offline `forward()`.
- **Mixed look:** the point's template is a 50/50 mix of its original look and its look at the handover.
- **DINOv2 check:** DINOv2 (the image part of many vision-language models) describes what each patch of a frame looks like. At each handover we compare the point's original description with a small area (10 px) around the handed-over position and move the point if another spot matches clearly better. A full vision-language model cannot point at exact pixels and is too slow for hundreds of points, so we used its vision part.

Mean score (AJ) over the 7 videos:

| method | mean AJ |
|---|---|
| online model | **65.2** |
| chunks, original look (our earlier best) | 57.0 |
| DINOv2 check only | 56.5 |
| hold (running start without the speed guess) | 56.2 |
| running start with the speed guess | 56.0 |
| running start + DINOv2 check | 55.9 |
| hold + mixed look | 55.8 |
| hold + mixed look + DINOv2 | 50.2 |

None of these beat our earlier best on average, and none come close to the online model. They help on some videos and hurt on others: running start with a mixed look beat the online model on RGB-Stacking video 13 (52.3 to 53.7 vs 50.4) but collapsed on the 1,231-frame RoboTAP video (25 vs 40 before). The DINOv2 check moved only a few points (8 and 11 on the two DAVIS videos) and changed little. Seven videos are too few to call small differences either way, so we report this as a negative result: giving the offline model a running start from outside does not reproduce what the online model learns to do, probably because the offline model was never trained to start from such guesses. All per-video numbers are in `results/handover_lab_main.json` and `results/handover_lab_hold.json`, and the notebook plays a side-by-side video per test video (online, before, ours, ours with DINOv2; green rings mark the true positions).

### Object-aware tracking: SAM 2 says which object each point is on

Idea: a person knows a dot on a car should stay on the car. If a dot slides onto the grass or a hedge, something went wrong. And dots on the same rigid object keep their layout: if the object turns or comes closer, the dots move together in a pattern that a simple warp can describe, like the 4-corner "perspective" warp used to straighten a photo of a page. So the dots on one object can tell us where a lost dot should be ([object_lab.py](object_lab.py), Colab T4).

- **Objects:** SAM 2.1 (small) gives the object mask under each query point, points with the same mask are grouped into one object, and SAM 2 follows each object with 3 or more points through the video (up to 300 frames per video).
- **Jump check:** a point whose predicted position lands on a *different* object is flagged. It is moved only if its own object's other points agree on a confident spot for it (a RANSAC fit with at least 60% of the points agreeing), and that spot lies on its own object. Points are never hidden.
- **Shape check (the 4-point idea):** in every frame we fit one warp per object from its points at the query frame to their positions now: perspective (7 or more points), affine (5 or more) or a plain shift. A point far from where its object's warp puts it (more than 8 px, or 20% of the object's size) is treated as drifting and moved to the warp's spot.
- A first version that moved points to the object's average motion and hid points whose object disappeared made things worse (mean 63.8), so the checks above are deliberately strict.

AJ on the same 7 videos, starting from the online model's tracks (the 1,231-frame RoboTAP video is cut to its first 300 frames here):

| video | online | jump check | shape, affine | shape, perspective | first version |
|---|---|---|---|---|---|
| DAVIS car-roundabout | 53.4 | 53.4 | 46.7 | 46.7 | 47.1 |
| DAVIS breakdance | 71.4 | 71.4 | 70.0 | 70.0 | 70.8 |
| RGB-Stacking 0 | 69.5 | 69.5 | 69.5 | 69.2 | 68.0 |
| RGB-Stacking 13 | 50.4 | 50.4 | 44.7 | 48.8 | 42.4 |
| RoboTAP gear1 | 75.5 | 75.5 | 75.5 | 75.5 | 75.5 |
| RoboTAP gear2 | 77.5 | 77.5 | 77.5 | 77.5 | 77.0 |
| RoboTAP 1566945906580783105 | 71.5 | 71.5 | 70.4 | 70.4 | 65.7 |
| **mean** | **67.0** | **67.0** | 64.9 | 65.4 | 63.8 |

Starting from the whole-video model on the 3 videos where it fits gives the same picture (car 55.7 stays 55.7 with the jump check and drops to 49.6 with the shape check).

- **The jump check is safe but has nothing to fix.** It flags points that land on another object (51 on car-roundabout, 480 point-frames on RGB-Stacking 13), but almost never finds a confident spot to move them to (2 moves in total), so scores do not change. When the online model's point is on the wrong object, the rest of that object usually does not agree on a better spot either.
- **The shape check moves correct points.** Points that do not fit their object's 2D warp are mostly correct points on an object that is turning in 3D (the car on the roundabout), bending (the dancer), or partly hidden behind the robot arm. The tracker already follows these better than a flat warp can, so "correcting" them costs up to 6.7 AJ. On the rigid robot videos, where the idea should work best, it changes nothing or costs about 1 AJ.
- **Conclusion:** CoTracker3 already uses the motion of nearby points on the same surface, through attention between tracks, and it uses the image too. An object mask and a 2D warp added on top do not carry information the tracker is missing. All numbers and the number of points each check moved are in `results/object_lab_v2.json`; the notebook plays a side-by-side video per test video (online, online + checks, and SAM 2's objects).

Practical advice for a small GPU: under about 120 frames, run the offline model on the whole video; beyond that, use the online model. If you must use the offline model on a long video (for example, to track backwards from a late query), use chunks that are as long as memory allows, hand points over at a frame where they are visible, and keep each point's original template.

## Limitations

- Only 39 DAVIS gaps are longer than 20 frames, so that bin has wide intervals. Kubric clips are only 24 frames, so they cannot test very long occlusions either.
- Joint-point evaluation, not the paper's one-point-at-a-time protocol.
- Long videos: 30 of the 265 RoboTAP videos (the first 6 of each split, not a random sample), and chunk sizes of 60 and 120 frames only.
- The handover lab and the object-aware test use 7 hand-picked videos, too few to call differences of 1 to 2 AJ.
- The priors and enhancements are tested at inference time only. Training CoTracker3 with an occluder-aware signal could do better, but that needs far more GPU time than we had.

## Run it

```
git clone https://github.com/facebookresearch/co-tracker   # commit 82e02e8
pip install torch einops hydra-core omegaconf matplotlib pillow
# ckpt/scaled_offline.pth from huggingface.co/facebook/cotracker3
# data/tapvid_davis/tapvid_davis.pkl from the TAP-Vid release
python run_davis.py        # predictions -> preds/*.npz (about 76 min on CPU)
python analyze.py          # metrics, occlusion study, priors -> results/
python figures.py          # example figure -> results/
```

Kubric: open `kubric_colab.ipynb` in Colab with a T4 GPU and run all (about 10 minutes, including a 6.6 GB download of the validation split). Copy `kubric_preds/` back, then run `python analyze_kubric.py`. `python analyze_kubric.py --plot` redraws the figure from `results/kubric_results.json`. The enhancement test is cell 4 of the notebook (needs `run_davis.py` and `davis_enhance.py` in `/content`). The long-video test is cell 5 (needs `run_davis.py` and `long_video.py`; RoboTAP is a 13.5 GB download, about 1.5 hours in total); `python plot_long.py` redraws its figures from `results/long_results.json`.

The handover lab and the object-aware test need `long_video.py`, `handover_lab.py` and `object_lab.py` in `/content` on a Colab T4, plus SAM 2 (`SAM2_BUILD_CUDA=0 pip install --no-deps git+https://github.com/facebookresearch/sam2.git`, then `hydra-core iopath`) and its `sam2.1_hiera_small.pt` checkpoint in `ckpt/`. Run `python object_lab.py --davis ... --out objlab`, then `--stacking ...` and `--robotap ...` as separate runs (one process for all three runs out of memory). RoboTAP's 5 split files are about 7 GB each, so on a 12 GB Colab copy the 3 test videos into a small pickle first.

Files: `run_davis.py` (inference), `analyze.py` (metrics, occlusion study, motion priors), `figures.py`, `kubric_colab.ipynb` (built by `build_notebook.py`), `analyze_kubric.py`, `davis_enhance.py`, `long_video.py`, `handover_lab.py`, `object_lab.py`, `plot_long.py`, `results/results.json`, `results/kubric_results.json`, `results/enhance_results.json` and `results/long_results.json` (all numbers), `results/results.md`.
