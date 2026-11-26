# CoTracker3 on TAP-Vid-DAVIS (query first, 30 videos)

| positions on hidden frames | AJ | delta_avg | OA |
|---|---|---|---|
| model | 64.8 | 76.8 | 91.7 |
| constant velocity | 64.8 | 75.6 | 91.7 |
| neighbour motion | 64.8 | 75.9 | 91.7 |
| 50/50 blend | 64.8 | 76.2 | 91.7 |
| matched neighbours | 64.8 | 76.7 | 91.7 |
| model + matched (average) | 64.8 | 76.8 | 91.7 |

Error (px, 256x256) in the first 3 visible frames after an occlusion, median [95% CI] (n):

| gap length | model | constant velocity | neighbour motion | 50/50 blend | matched neighbours | model + matched (average) |
|---|---|---|---|---|---|---|
| 1-5 frames | 1.65 [1.50, 1.82] (272) | 1.69 [1.51, 1.86] (272) | 1.75 [1.59, 1.89] (272) | 1.67 [1.57, 1.84] (272) | 1.67 [1.54, 1.84] (272) | 1.65 [1.51, 1.82] (272) |
| 6-20 frames | 1.88 [1.53, 2.18] (160) | 2.11 [1.71, 3.31] (160) | 2.09 [1.67, 2.54] (160) | 2.08 [1.62, 2.57] (160) | 2.05 [1.54, 2.24] (160) | 1.93 [1.50, 2.21] (160) |
| over 20 frames | 4.08 [2.68, 9.84] (39) | 6.93 [3.29, 31.32] (39) | 4.18 [3.27, 37.13] (39) | 4.08 [3.27, 20.34] (39) | 3.64 [2.93, 9.84] (39) | 4.08 [2.68, 9.84] (39) |
| never hidden (reference) | 1.14 [1.12, 1.17] (19154) | | | | | |
