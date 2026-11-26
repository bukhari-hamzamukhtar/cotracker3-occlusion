"""Short project report as a PDF, from results/results.json and the figures.

    python build_report.py
"""
import json
import os
from xml.sax.saxutils import escape

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "results.json")))
RK = json.load(open(os.path.join(HERE, "results", "kubric_results.json")))
RE = json.load(open(os.path.join(HERE, "results", "enhance_results.json")))
RL = json.load(open(os.path.join(HERE, "results", "long_results.json")))
S = {
    "t": ParagraphStyle("t", fontName="Times-Bold", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=4),
    "a": ParagraphStyle("a", fontName="Times-Roman", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=10),
    "h": ParagraphStyle("h", fontName="Times-Bold", fontSize=13, leading=16, spaceBefore=8, spaceAfter=3),
    "b": ParagraphStyle("b", fontName="Times-Roman", fontSize=11, leading=14.5, spaceAfter=5),
    "c": ParagraphStyle("c", fontName="Times-Roman", fontSize=10, leading=12),
    "cap": ParagraphStyle("cap", fontName="Times-Italic", fontSize=10, leading=12.5, spaceAfter=8),
}
W = A4[0] - 2 * inch


def p(text, st="b"):
    parts = escape(text).split("**")
    return Paragraph("".join(("<b>%s</b>" % x) if i % 2 else x for i, x in enumerate(parts)), S[st])


def table(rows, widths):
    t = Table([[p(c, "c") for c in r] for r in rows], colWidths=[W * w for w in widths])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, "black"), ("BACKGROUND", (0, 0), (-1, 0), "#E8E8E8"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def fig(name, width, caption):
    path = os.path.join(HERE, "results", name)
    from PIL import Image as PI
    w, h = PI.open(path).size
    return [Image(path, width=width, height=width * h / w), p(caption, "cap")]


def main():
    sm, oc = R["summary"], R["reappearance_error_px_median_ci_n"]
    K = ["average_jaccard", "average_pts_within_thresh", "occlusion_accuracy"]
    V = ["model", "constant velocity", "neighbour motion", "50/50 blend", "matched neighbours",
         "model + matched (average)"]
    SHORT = {"model": "model", "constant velocity": "const. velocity", "neighbour motion": "neighbour",
             "50/50 blend": "50/50 blend", "matched neighbours": "matched (ours)",
             "model + matched (average)": "model + matched"}
    bins = ["1-5 frames", "6-20 frames", "over 20 frames"]

    def ci(r):
        return "%.2f [%.2f, %.2f] (n=%d)" % tuple(r)

    s = [p("Tracking Through Occlusion and Long Videos: Reproducing and Testing CoTracker3", "t"),
         p("Syed Hamza Mukhtar Bukhari (2023682), Syed Ahmad Shah (2023667). Computer Vision, GIKI, November 2026", "a"),
         p("1. Summary", "h"),
         p("We ran the released CoTracker3 offline model (Karaev et al., 2024) on all 30 TAP-Vid-DAVIS videos on a "
           "laptop CPU and matched the paper's numbers within 0.5 points. We then measured how error grows with the "
           "length of an occlusion, on DAVIS after a point comes back and on 250 synthetic Kubric videos (free Colab "
           "GPU) while it is still hidden. We tested simple motion priors for hidden points, an occluder-aware prior "
           "of our own, and classic image enhancement (gamma, log, CLAHE, Fourier high-boost). Our prior fixes the "
           "main failure of the simple ones, cutting their error about 3 times, but **nothing beat CoTracker3 "
           "itself**, and we explain why. Finally we measured a limitation the authors name, the offline model's "
           "memory limit on long videos: on a T4 it stops between 120 and 250 frames. Chunked tracking with our "
           "confident handoff beats a naive handoff on 67 of 80 long videos, and keeping each point's original "
           "template more than doubles accuracy on the longest videos, but the online model stays ahead. Three "
           "more ideas (a running start for each chunk, a DINOv2 appearance check, and object-aware tracking with "
           "SAM 2) did not beat the online model either; we report them as negative results."),
         p("2. Reproduction", "h"),
         p("Query-first protocol from the official repo: 256x256 frames, model input 384x512, all points tracked "
           "jointly with a 5x5 support grid, 6 iterations, visibility threshold 0.6, metrics from the repo's "
           "compute_tapvid_metrics averaged over videos. The full run took 76 minutes on an Intel i5 CPU."),
         table([["", "AJ", "delta_avg (visible)", "OA"],
                ["Paper, Table 1 (offline, Kubric + 15k)", "64.4", "76.9", "91.2"],
                ["**Ours** (scaled_offline.pth)"] + ["**%.1f**" % sm["model"][k] for k in K]],
               [0.46, 0.18, 0.18, 0.18]),
         Spacer(1, 4),
         p("The small gap comes from the evaluation mode: the paper scores one point at a time, we score all points "
           "together, which the repo README says gives similar numbers. Per video, AJ ranges from 26.7 (parkour) to "
           "99.0 (blackswan)."),
         p("3. Error after an occlusion", "h"),
         p("DAVIS has no ground truth while a point is hidden, so we measure where the tracker puts the point when "
           "it comes back: the mean error over the first 3 visible frames after each occlusion gap, grouped by gap "
           "length. The reference is visible frames of points that were never hidden. Medians with 95% bootstrap "
           "intervals, in pixels at 256x256."),
         table([["gap length", "CoTracker3 error (px)"], ["never hidden (reference)", ci(oc["model"]["never hidden (reference)"])]]
               + [[b, ci(oc["model"][b])] for b in bins], [0.4, 0.6]),
         Spacer(1, 4),
         p("Short occlusions cost about half a pixel. After more than 20 hidden frames the median error is about "
           "4 px, 3.6 times the reference, and the spread is much wider (upper interval near 10 px). Long "
           "occlusions are where points get lost."),
         p("4. Motion prior for hidden points", "h"),
         p("On frames the model marks as hidden, we replace its position with (a) constant velocity from the last "
           "5 visible frames, damped by 0.9 per frame, (b) neighbour motion, the median motion of tracks within "
           "40 px that are still visible, (c) a 50/50 blend of the model and (b), (d) matched neighbours, our "
           "occluder-aware version of (b) explained in section 5, or (e) the average of the model and (d). No "
           "retraining."),
         table([["positions on hidden frames", "AJ", "delta_avg", "OA"]]
               + [[v] + ["%.1f" % sm[v][k] for k in K] for v in V], [0.46, 0.18, 0.18, 0.18]),
         Spacer(1, 6),
         table([["gap length"] + [SHORT[v] for v in V]] + [[b] + ["%.2f" % oc[v][b][0] for v in V] for b in bins],
               [0.16, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14]),
         Spacer(1, 6)]
    s += fig("reappearance_error.png", W * 0.78, "Figure 1. Error after a point reappears, by occlusion length "
             "(median and 95% bootstrap interval, log scale). The dashed line is never-hidden points.")
    s += [p("No prior clearly beats the model on DAVIS. Matched neighbours comes closest and has the lowest median "
            "on long gaps (3.64 vs 4.08 px), but with only 39 such gaps the intervals overlap heavily. AJ and OA do "
            "not move, because AJ only scores positions on frames the model calls visible and the priors do not "
            "change visibility. CoTracker3 tracks points jointly with attention, so a hidden point already follows "
            "its visible neighbours, and it uses the image as well.")]
    s += fig("long_occlusion_example.png", W, "Figure 2. A failure case: a point on a breakdancer is hidden for "
             "58 frames. Green: ground truth. Red: CoTracker3 (hollow means the model says hidden). Blue: neighbour "
             "motion. Neither recovers the point, because the neighbours move with a rotating body.")
    hk, sk = RK["hidden"], RK["summary"]
    kb = ["1-2 frames", "3-5 frames", "6-10 frames", "over 10 frames"]
    s += [p("5. Kubric: error while the point is hidden", "h"),
          p("Kubric is rendered from 3D scenes, so every point has a true position even while it is hidden. We "
            "ran the same model and protocol on the 250 videos of the MOVi-E validation split (24 frames, 256 "
            "tracks each, built with Google's TAP-Vid-Kubric code, fixed seed) on a free Colab T4 GPU. "
            "Overall: AJ %.1f, delta_avg %.1f, OA %.1f. Kubric is close to the model's training data, so these are "
            "high, and there is no paper number for this exact setting." % tuple(
                sk["model"][k] for k in K)),
          table([["hidden for", "frames"] + [SHORT[v] for v in V]]
                + [["visible (ref.)", "{:,}".format(RK["visible_reference"]["n"]),
                    "%.2f" % RK["visible_reference"]["median_px"][0]] + [""] * (len(V) - 1)]
                + [[b, "{:,}".format(hk["model"][b]["n"])] + ["%.2f" % hk[v][b]["median_px"][0] for v in V]
                   for b in kb], [0.14, 0.12, 0.12, 0.13, 0.12, 0.12, 0.13, 0.12]),
          Spacer(1, 6)]
    s += fig("kubric_hidden_error.png", W * 0.78, "Figure 3. Kubric: median error on truly hidden frames by how "
             "long the point has been hidden (95% interval from resampling videos, log scale).")
    s += [p("The model's guess drifts steadily while a point is hidden: 0.4 px on visible frames, 1.7 px after 1-2 "
            "hidden frames and 8.7 px after more than 10. The simple priors are much worse, and the gap grows with "
            "time: after more than 10 frames constant velocity is 3 times worse and neighbour motion 3.6 times."),
          p("**Our occluder-aware prior.** A point disappears because something passes in front of it, and the "
            "visible points closest to it are often on that occluder, so plain neighbour motion drags the hidden "
            "point away with it. The idea came from line-of-sight occlusion in our NASA Space Apps 2026 project "
            "Longshadow, where a hill blocks the Sun: first ask what is blocking the view. Matched neighbours keeps "
            "only neighbours within 64 px whose velocity over the 5 frames before the occlusion was within 1 "
            "px/frame of the point's own, so they are likely on the same surface. It needs at least 3 of them and "
            "otherwise keeps the model's estimate. These settings were fixed before the Kubric run. It cuts the "
            "error of neighbour motion about 3 times (31.8 to 11.1 px after 10+ frames; 11.4 to 4.7 px over all "
            "hidden frames), which supports the occluder explanation. It still does not beat CoTracker3, and "
            "neither does averaging the two (9.65 vs 8.74 px), because they make similar mistakes."),
          p("6. Classic image enhancement", "h"),
          p("Gamma, log, CLAHE and Fourier high-boost make dark or low-contrast detail easier for people to see. "
            "They cannot show what is behind an object, but might help points in shadow. We applied each to every "
            "DAVIS frame and reran the model on the GPU. 'Dark' is the quarter of points with the darkest patch "
            "around the query point."),
          table([["frames", "AJ", "delta_avg", "OA", "AJ, dark", "OA, dark"]]
                + [[k, "%.1f" % v["all"]["average_jaccard"], "%.1f" % v["all"]["average_pts_within_thresh"],
                    "%.1f" % v["all"]["occlusion_accuracy"], "%.1f" % v["dark quarter"]["average_jaccard"],
                    "%.1f" % v["dark quarter"]["occlusion_accuracy"]] for k, v in RE["variants"].items()],
                [0.3, 0.14, 0.14, 0.14, 0.14, 0.14]),
          Spacer(1, 4),
          p("Every enhancement makes tracking slightly worse, including for the darkest points. CoTracker3 was "
            "trained on normal video and its features already handle brightness changes, so changing the image "
            "moves it away from what the model learned, and log and high-boost also amplify noise. The original "
            "frames on the GPU give the same numbers as the CPU run, which shows the two setups agree."),
          p("7. Long videos: the offline model's memory limit", "h"),
          p("The paper says the offline model's maximum number of tracked frames is memory-bound (Section 3.2). "
            "We measured peak GPU memory on a free T4 (15 GB), using one RGB-Stacking video played forward and back "
            "to make it longer, and tested running the offline model on 60-frame chunks with 20 frames of overlap. "
            "Each point is handed to the next chunk as a new query. Naive handoff uses the chunk's first frame. "
            "Our confident handoff uses the overlap frame where the model was most confident that the point is "
            "visible, so a point hidden at the boundary is not re-anchored on a guess."),
          table([["frames"] + [str(T) for T in sorted(int(k) for k in RL["memory"])]]
                + [[name] + [("OOM" if RL["memory"][str(T)][m]["peak_gb"] == "OOM" else
                              "%.1f" % RL["memory"][str(T)][m]["peak_gb"]) for T in sorted(int(k) for k in RL["memory"])]
                   for m, name in [("full", "whole video (GB)"), ("chunk-conf", "60-frame chunks (GB)"),
                                   ("online", "online model (GB)")]],
                [0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12]),
          Spacer(1, 6)]
    s += fig("long_memory.png", W, "Figure 4. Peak GPU memory and time against video length on a T4. The whole-video "
             "offline model runs out of memory between 120 and 250 frames.")
    LS = RL["summary"]

    def aj(ds, m):
        v = LS[ds]["all_videos"].get(m)
        return "%.1f" % v["average_jaccard"] if v else "-"
    s += [p("Accuracy (AJ) on RGB-Stacking (all 50 videos, 250 frames), RoboTAP (30 real robot videos, 53 to 1,337 "
            "frames) and the 16 DAVIS videos over 60 frames, where the whole-video model still fits:"),
          table([["method", "RGB-Stacking", "RoboTAP", "DAVIS > 60 frames"],
                 ["whole video", "does not fit", "fits 12 of 30", aj("davis (over 60 frames)", "full")],
                 ["60-frame chunks, naive"] + [aj(d, "chunk-naive") for d in ["stacking", "robotap", "davis (over 60 frames)"]],
                 ["60-frame chunks, ours"] + [aj(d, "chunk-conf") for d in ["stacking", "robotap", "davis (over 60 frames)"]],
                 ["120-frame chunks, ours", aj("stacking", "chunk-conf-120"), aj("robotap", "chunk-conf-120"), "= whole video"],
                 ["online model"] + [aj(d, "online") for d in ["stacking", "robotap", "davis (over 60 frames)"]]],
                [0.34, 0.22, 0.22, 0.22]),
          Spacer(1, 6)]
    s += fig("long_by_length.png", W * 0.7, "Figure 5. RoboTAP AJ by video length.")
    s += [p("Our confident handoff beats the naive one on 44 of 50 RGB-Stacking videos (+3.4 AJ, sign test p < "
            "0.0001) and 23 of 30 RoboTAP videos (+2.7 AJ, p = 0.005); on DAVIS the average gain is similar (+2.6) "
            "but not significant (9 of 16). Each handoff adds drift: 120-frame chunks, which still fit at about "
            "11.8 GB, beat 60-frame chunks on 49 of 50 and 26 of 30 videos. But the online model wins on 73 of 80 "
            "long videos, uses only 1.3 to 2 GB, and where the whole-video model fits it is within 1 AJ of it. "
            "Beyond 300 frames chunking collapses (31.4 AJ with 120-frame chunks vs 58.2 online). Advice for a "
            "small GPU: whole video under about 120 frames, the online model beyond that."),
          p("**Why chunks lose to the online model.** Each point has a template: its features at the query frame "
            "and position. The online model samples it once and keeps it. Our chunks re-sample it at every handoff, "
            "at the estimated position, so position errors change what is tracked and compound. Two more runs on "
            "the same videos test this: an oracle handoff that uses the true position (a diagnostic), and our "
            "anchored handoff, which reuses each point's original template in every chunk (no retraining)."),
          table([["AJ", "RGB-Stacking", "RoboTAP", "RoboTAP > 300 frames"],
                 ["60-frame chunks, confident", "60.9", "47.9", "22.5"],
                 ["**60-frame chunks, anchored (ours)**", "65.4", "54.3", "47.0"],
                 ["**120-frame chunks, anchored (ours)**", "68.6", "57.8", "50.5"],
                 ["online model", "**69.9**", "**63.1**", "**58.2**"],
                 ["oracle handoff (ground truth)", "79.5", "67.7", "68.4"]], [0.4, 0.2, 0.2, 0.2]),
          Spacer(1, 4),
          p("With the true handoff position, chunked offline tracking beats the online model by about 10 AJ on "
            "RGB-Stacking and 5 on RoboTAP: the offline model is the better tracker inside a chunk and loses at the "
            "boundaries. Keeping the original template more than doubles AJ on the longest videos (22.5 to 47.0) "
            "and wins on 40 of 50 paired RGB-Stacking videos (p = 0.00002); with 120-frame chunks it comes within "
            "1.3 AJ of the online model. It does not beat it. In a further paired run on all 50 RGB-Stacking "
            "videos, taking the handoff positions from the online model changed nothing (65.4 vs 65.4 AJ, 26 of 50 "
            "wins), and fresh or mixed templates did not help either; the best variant, a hybrid with 120-frame "
            "chunks, reached 68.3 and beat the online model on only 15 of 50 videos. So the gap is not one bad "
            "position per point: the online model carries each point's whole estimated track into the next window, "
            "while our chunks restart each point from a single position. The oracle looked strong only because "
            "its handoff came from the ground truth. A warm start (initialising each chunk with the previous "
            "chunk's predicted track) is the natural next step."),
          p("8. Three more ideas, on 7 chosen videos", "h"),
          p("We picked 7 short and long test videos: DAVIS car-roundabout (75 frames) and breakdance (84), "
            "RGB-Stacking videos 0 and 13 (250), and RoboTAP videos of 134, 249 and 1,231 frames, and ran each idea "
            "on a Colab T4 with side-by-side videos for inspection."),
          p("**Running start and a DINOv2 check.** We patched the start of the offline model's forward pass so a "
            "new chunk begins from the previous chunk's predicted path and visibility over the 20 overlap frames, "
            "as the online model does. Separately, at each handover a DINOv2 check (the image encoder used by many "
            "vision-language models) compares each point's original appearance with a 10 px area around its "
            "handed-over position and moves it if another spot matches clearly better."),
          table([["mean AJ over the 7 videos", ""],
                 ["online model", "**65.2**"],
                 ["chunks, original template (our earlier best)", "57.0"],
                 ["DINOv2 check only", "56.5"],
                 ["running start, hold last position", "56.2"],
                 ["running start, keep last speed", "56.0"],
                 ["running start + DINOv2 check", "55.9"],
                 ["hold + 50/50 template mix + DINOv2", "50.2"]], [0.7, 0.3]),
          Spacer(1, 4),
          p("None of them beat our earlier best on average. They help on some videos and hurt on others: a running "
            "start with a mixed template beat the online model on RGB-Stacking video 13 (52.3 vs 50.4) but collapsed "
            "on the 1,231-frame RoboTAP video (24.7 vs 39.8). The offline model was never trained to start from "
            "such guesses, so feeding them in from outside does not reproduce what the online model learned."),
          p("**Object-aware tracking.** SAM 2.1 gives the object under each query point; points on the same mask "
            "form one object, and SAM 2 follows each object with 3 or more points. A jump check flags a point "
            "that lands on another object and moves it only if its object's other points agree on a confident "
            "spot on that object (RANSAC, at least 60% agreeing). A shape check fits one warp per object and frame "
            "from the query positions to the current ones (perspective with 7 or more points, affine with 5, "
            "otherwise a shift), like the 4-corner warp used to straighten a photo of a page, and moves points "
            "more than 8 px (or 20% of the object's size) away from it. Points are never hidden. Starting from the "
            "online model's tracks (the 1,231-frame video cut to 300 frames):"),
          table([["AJ", "online", "jump check", "shape, affine", "shape, persp."],
                 ["DAVIS car-roundabout", "53.4", "53.4", "46.7", "46.7"],
                 ["DAVIS breakdance", "71.4", "71.4", "70.0", "70.0"],
                 ["RGB-Stacking 0", "69.5", "69.5", "69.5", "69.2"],
                 ["RGB-Stacking 13", "50.4", "50.4", "44.7", "48.8"],
                 ["RoboTAP gear1", "75.5", "75.5", "75.5", "75.5"],
                 ["RoboTAP gear2", "77.5", "77.5", "77.5", "77.5"],
                 ["RoboTAP long (300 frames)", "71.5", "71.5", "70.4", "70.4"],
                 ["**mean**", "**67.0**", "**67.0**", "64.9", "65.4"]], [0.36, 0.16, 0.16, 0.16, 0.16]),
          Spacer(1, 4),
          p("The jump check is safe but has almost nothing to fix: it flags points on the wrong object (480 "
            "point-frames on RGB-Stacking 13) but finds a confident new spot only twice. The shape check moves "
            "correct points, because points that break a flat 2D warp are mostly on objects turning in 3D, bending, "
            "or partly hidden by the robot arm, which the tracker already follows better. An earlier, looser version "
            "that also hid points was worse (mean 63.8). CoTracker3 already shares motion between points on the "
            "same surface through attention between tracks, so object masks add little it does not already use."),
          p("9. Limitations", "h"),
          p("Only 39 DAVIS gaps are longer than 20 frames, and Kubric clips are 24 frames, so very long occlusions "
            "are thin in both. Kubric tracks were sampled with a fixed seed (about "
            "154,000 hidden frames). We used joint-point evaluation, not the paper's single-point mode. Priors "
            "and enhancements were tested at inference time only; training with an occluder-aware signal could "
            "do better but needs far more GPU time. For long videos we used 30 of the 265 RoboTAP videos (the first "
            "6 of each split) and chunk sizes of 60 and 120 frames only. The ideas in section 8 were tested on 7 "
            "videos, too few to call differences of 1 to 2 AJ."),
          p("Code and all numbers: run_davis.py, analyze.py, figures.py, kubric_colab.ipynb, analyze_kubric.py, "
            "davis_enhance.py, long_video.py, handover_lab.py, object_lab.py, plot_long.py and the JSON files in "
            "results/.")]
    out = os.path.join(HERE, "CV_Project_Report_2023682_2023667.pdf")
    SimpleDocTemplate(out, pagesize=A4, leftMargin=inch, rightMargin=inch, topMargin=0.8 * inch,
                      bottomMargin=0.8 * inch, title="Tracking Through Occlusion",
                      author="Syed Hamza Mukhtar Bukhari, Syed Ahmad Shah").build(s)
    print(out)


if __name__ == "__main__":
    main()
