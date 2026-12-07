#!/usr/bin/env python3
"""
deepfake_detection.py — deepfake / AI-manipulated face detection in video.

YuNet face detection crops each face; a manipulation score built from
classical artifact cues — blending-boundary edge density around the
face, frequency-domain irregularity, and unnatural skin-texture
smoothness — gives a live REAL / SUSPECT verdict per face with a
confidence bar and a timestamped event log on verdict changes.

Detector: YuNet (OpenCV's DNN face detector, face_detection_yunet_2023mar
.onnx, 233 KB, shipped alongside this script). No torch, no MediaPipe,
no deep classifier — the score is a transparent, classical-cue flag for
human review. It is NOT forensic proof that a face is fake (or real).

Real mode:  --source video.mp4 | 0 (webcam) | pick (file chooser)
Simulation: --simulate renders a presenter whose face is natural for
the first seconds and then manipulated (visible blending seam and heavy
smoothing/flattening); the simulation's face source finds the
face with a skin-colour mask + contours — the scoring, verdict and
event logic are the exact same code as real mode, and the scorer never
sees the simulation's ground truth.

Usage:
    python deepfake_detection.py                    # file picker
    python deepfake_detection.py --source face.mp4
    python deepfake_detection.py --source 0         # webcam
    python deepfake_detection.py --simulate --max-seconds 30 --no-display
    python deepfake_detection.py --source clip.mp4 --loop --max-seconds 30

In the display window, press Q to quit. Outputs next to --out
(default output.mp4): output.mp4, output_summary.txt, output_events.log
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

# ---------------------------------------------------------------- constants

MODEL_DEFAULT = "face_detection_yunet_2023mar.onnx"
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SCORE_THRESHOLD = 0.6
NMS_THRESHOLD = 0.3
MIN_FACE_HEIGHT_FRAC = 0.25  # skip YuNet boxes shorter than 25% of the
# frame height: YuNet fires on small background patches at that size
# (on the demo clip, 64 false boxes at 12-18% height, scores up to
# 0.81, vs the real face at 39-48% height, score >= 0.89), and the
# texture/frequency cues need more pixels to mean anything anyway
HOLD_FRAMES = 6  # keep the last boxes this long so the verdict never flickers

# Manipulation-score thresholds, calibrated on the real demo clip
# (Pexels 8048249, woman talking to camera): ring density 0.000-0.032,
# high-freq share 0.11-0.20, Laplacian variance 4-132 (mean 77).
RING_OK = 0.03        # ring edge density at/below this scores 0
RING_BAD = 0.12        # at/above this scores 1
HF_LOW, HF_HIGH = 0.10, 0.21   # normal high-frequency energy share band
LAP_OK = 40.0         # Laplacian variance at/above this scores 0
LAP_BAD = 5.0         # at/below this scores 1
W_RING, W_FREQ, W_SMOOTH = 0.40, 0.30, 0.30
SUSPECT_THRESHOLD = 50.0       # score >= 50 -> SUSPECT, else REAL
SMOOTH_FRAMES = 10            # rolling mean of the score, per face

CANVAS_W, CANVAS_H = 1280, 720
VIDEO_W, VIDEO_H = 960, 720
PANEL_X = 960


# ----------------------------------------------------------------- detector

class FaceDetector:
    """YuNet face detector (cv2.dnn)."""

    def __init__(self, model_path, score_threshold=SCORE_THRESHOLD):
        if not os.path.exists(model_path):
            raise RuntimeError(
                "Face model not found: %s\nDownload it with:\n"
                "  curl -L -o %s %s" % (model_path, MODEL_DEFAULT, MODEL_URL))
        self.model_path = model_path
        self.score_threshold = score_threshold
        self.detector = None
        self.input_size = None

    def detect(self, frame_bgr):
        """Return a list of (x, y, w, h, score) face boxes."""
        h, w = frame_bgr.shape[:2]
        if self.detector is None or self.input_size != (w, h):
            self.detector = cv2.FaceDetectorYN_create(
                self.model_path, "", (w, h), self.score_threshold,
                NMS_THRESHOLD, 20)
            self.input_size = (w, h)
        _, faces = self.detector.detect(frame_bgr)
        if faces is None:
            return []
        out = []
        for f in faces:
            x, y, fw, fh = (float(v) for v in f[:4])
            score = float(f[-1])
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + fw)), min(h, int(y + fh))
            if x1 - x0 >= 12 and y1 - y0 >= 12 and \
                    (y1 - y0) >= MIN_FACE_HEIGHT_FRAC * h:
                out.append((x0, y0, x1 - x0, y1 - y0, score))
        out.sort(key=lambda b: b[0])  # left to right, stable numbering
        return out


# -------------------------------------------------------------- artifact cues

def artifact_cues(face_gray):
    """Classical manipulation cues for one cropped face (grayscale).

    Returns dict with:
      ring      - Canny edge density in a band just inside the box edge
                  (a face-swap blending seam shows up here)
      hf_share  - share of FFT energy above 0.55 Nyquist (deepfakes are
                  often over-smoothed, or carry resampling spikes)
      lap_var   - Laplacian variance of the face interior (natural skin
                  has texture; a swapped/smoothed face is unnaturally flat)
    """
    h, w = face_gray.shape
    ix0, iy0 = int(w * 0.2), int(h * 0.2)
    ix1, iy1 = int(w * 0.8), int(h * 0.85)
    interior = face_gray[iy0:iy1, ix0:ix1]
    if interior.size == 0:
        interior = face_gray

    edges = cv2.Canny(face_gray, 50, 150)
    b = max(2, int(min(w, h) * 0.06))
    ring = np.zeros(edges.shape, dtype=bool)
    ring[:b, :] = True
    ring[-b:, :] = True
    ring[:, :b] = True
    ring[:, -b:] = True
    ring_density = float((edges[ring] > 0).mean()) if ring.any() else 0.0

    f = np.fft.fftshift(np.fft.fft2(interior.astype(np.float32)))
    mag = np.abs(f)
    cy, cx = mag.shape[0] // 2, mag.shape[1] // 2
    yy, xx = np.ogrid[:mag.shape[0], :mag.shape[1]]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(cy, cx)
    total = mag.sum() + 1e-9
    hf_share = float(mag[r > 0.55].sum() / total)

    lap_var = float(cv2.Laplacian(interior, cv2.CV_64F).var())
    return {"ring": ring_density, "hf_share": hf_share,
            "lap_var": lap_var}


def _clamp01(v):
    return max(0.0, min(1.0, v))


def manipulation_score(cues):
    """Combine the three cues into a 0-100 manipulation score.

    Each cue is normalised to 0 (looks natural) .. 1 (looks manipulated)
    against thresholds measured on real footage, then weighted.
    """
    s_ring = _clamp01((cues["ring"] - RING_OK) / (RING_BAD - RING_OK))
    if cues["hf_share"] < HF_LOW:
        s_freq = _clamp01((HF_LOW - cues["hf_share"]) / 0.06)
    elif cues["hf_share"] > HF_HIGH:
        s_freq = _clamp01((cues["hf_share"] - HF_HIGH) / 0.08)
    else:
        s_freq = 0.0
    s_smooth = _clamp01((LAP_OK - cues["lap_var"]) / (LAP_OK - LAP_BAD))
    score = 100.0 * (W_RING * s_ring + W_FREQ * s_freq
                     + W_SMOOTH * s_smooth)
    subs = {"boundary": s_ring, "frequency": s_freq, "smoothness": s_smooth}
    return score, subs


# --------------------------------------------------------------- simulation

def render_sim_scene(t, w=1280, h=720, seed=7):
    """Rendered presenter at a desk. Natural face for t < 8 s, then the
    face is manipulated: a visible blending seam, heavy smoothing and
    resampling banding. The sim face source finds the face from the
    pixels only — the scorer never sees the renderer's ground truth."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (196, 205, 214), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w, 300), (222, 226, 232), -1)   # wall
    cv2.rectangle(img, (0, 300), (w, 320), (150, 155, 160), -1)  # shelf line
    for x in range(60, w - 60, 170):  # books on the shelf
        cv2.rectangle(img, (x, 250, 40, 50)[0:2], (x + 40, 300),
                      (60 + int(rng.integers(0, 120)), 80, 160), -1)
    cv2.rectangle(img, (0, 560), (w, h), (120, 105, 90), -1)    # desk
    # presenter: shoulders + head, centred, slowly nodding
    cx, cy = 640, 330
    nod = int(4 * np.sin(t * 1.4))
    cy += nod
    cv2.rectangle(img, (cx - 150, cy + 130), (cx + 150, 560),
                  (45, 60, 110), -1)                            # shirt
    cv2.rectangle(img, (cx - 150, cy + 130), (cx + 150, cy + 165),
                  (200, 205, 210), -1)                          # collar
    skin = (120, 160, 210)  # BGR warm tan — inside the sim source's HSV range
    head = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(head, (cx, cy), (95, 118), 0, 0, 360, 255, -1)
    cv2.ellipse(head, (cx, cy - 18), (95, 62), 0, 180, 360, 255, -1)  # hair cut
    # skin with fine grain so the natural face has real-looking texture
    grain = rng.normal(0, 3.0, (h, w)).astype(np.float32)
    skin_img = np.zeros((h, w, 3), dtype=np.float32)
    skin_img[:] = skin
    skin_img += grain[:, :, None]
    # soft low-frequency shading (jaw shadow + cheek light) so the
    # natural face keeps most FFT energy at low frequencies, like real skin
    shade = np.zeros((h, w, 3), dtype=np.float32)
    cv2.ellipse(shade, (cx, cy + 55), (80, 55), 0, 0, 360,
                (14, 12, 10), -1)
    cv2.ellipse(shade, (cx, cy - 30), (55, 35), 0, 0, 360,
                (-10, -8, -6), -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 25)
    skin_img += shade
    face_region = np.zeros((h, w, 3), dtype=np.uint8)
    face_region[:] = np.clip(skin_img, 0, 255).astype(np.uint8)
    img[head > 0] = face_region[head > 0]
    # hair with a feathered bottom edge, so the hairline is a soft
    # gradient (like real hair) rather than a hard line in the scorer's
    # boundary ring band
    hair_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(hair_mask, (cx, cy - 26), (96, 58), 0, 180, 360, 1.0, -1)
    hair_mask = cv2.GaussianBlur(hair_mask, (0, 0), 6.0)
    hair_col = np.zeros((h, w, 3), dtype=np.float32)
    hair_col[:] = (28, 24, 20)
    alpha = hair_mask[:, :, None]
    img = (img.astype(np.float32) * (1 - alpha)
           + hair_col * alpha).astype(np.uint8)
    # eyes, brows, nose, mouth — drawn on a layer, then softened so the
    # natural face keeps most FFT energy at low frequencies, like real skin
    feat = np.zeros((h, w, 3), dtype=np.uint8)
    for ex in (-36, 36):
        cv2.ellipse(feat, (cx + ex, cy - 12), (13, 8), 0, 0, 360,
                    (245, 245, 245), -1)
        cv2.circle(feat, (cx + ex, cy - 12), 5, (20, 20, 20), -1)
        cv2.ellipse(feat, (cx + ex, cy - 32), (18, 5), 0, 180, 360,
                    (40, 32, 26), -1)
    cv2.line(feat, (cx, cy - 6), (cx - 4, cy + 26), (90, 120, 160), 3)
    cv2.ellipse(feat, (cx, cy + 52), (26, 9), 0, 0, 180, (60, 60, 140), -1)
    feat = cv2.GaussianBlur(feat, (0, 0), 2.0)
    img[head > 0] = cv2.add(img, feat)[head > 0]
    # gentle whole-face softening: keeps feature edges from dominating
    # the high-frequency share the way a real face's shading does
    soft = cv2.GaussianBlur(img, (0, 0), 0.8)
    img[head > 0] = soft[head > 0]

    if t >= 8.0:
        # --- manipulated face: same pixels, then seam + smoothing.
        # Only the skin part of the head (below the hairline) is
        # touched, so the hair — and the detected box — stay put.
        # The face interior is heavily blurred and flattened toward its
        # mean colour (kills skin texture and high-frequency energy),
        # and a dark seam rectangle is drawn just inside the face
        # boundary — the same box the skin-mask source detects, so the
        # seam lands in the scorer's boundary ring band.
        x0, y0 = cx - 95, cy - 118
        face_mask = head.copy()
        face_mask[:cy - 28, :] = 0
        roi = img[y0:cy + 118, x0:cx + 95].copy()
        mask = face_mask[y0:cy + 118, x0:cx + 95]
        blurred = cv2.GaussianBlur(roi, (0, 0), 12)
        mean_col = cv2.mean(roi, mask=mask)[:3]
        flat = np.zeros_like(blurred, dtype=np.float32)
        flat[:] = mean_col
        blended = (0.4 * blurred.astype(np.float32)
                   + 0.6 * flat).astype(np.uint8)
        img[y0:cy + 118, x0:cx + 95][mask > 0] = blended[mask > 0]
        # blending seam: warm dark-red rectangles hugging the face edge.
        # The colour stays inside the skin HSV range, so the detected box
        # does not move — the seam lands in the scorer's boundary ring
        # band — but its grey-level step (~40) is sharp enough for Canny.
        sx0, sy0 = cx - 95, cy - 28
        cv2.rectangle(img, (sx0 + 2, sy0 + 2),
                      (sx0 + 188, sy0 + 143), (65, 100, 210), 6)
        cv2.rectangle(img, (sx0 + 12, sy0 + 12),
                      (sx0 + 178, sy0 + 133), (45, 80, 190), 2)
    noise = rng.integers(0, 4, (h, w, 1), dtype=np.uint8)
    return cv2.add(img, np.repeat(noise, 3, axis=2))


def sim_face_source(frame_bgr):
    """Find the rendered presenter's head from pixels only: skin-colour
    mask in HSV + contour filtering. Same output shape as YuNet."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([4, 40, 90])
    upper = np.array([22, 180, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if 0.4 < w / max(h, 1) < 2.0 and h > 18:
            boxes.append((x, y, w, h, 0.99))
    boxes.sort(key=lambda b: b[0])
    return boxes


# -------------------------------------------------------------------- render

def draw_bar(panel, x, y, w, frac, color, label, value_text):
    cv2.putText(panel, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (220, 220, 220), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (x, y), (x + w, y + 12), (60, 60, 60), -1)
    cv2.rectangle(panel, (x, y), (x + int(w * max(0.0, min(1.0, frac))), y + 12),
                  color, -1)
    cv2.putText(panel, value_text, (x + w + 8, y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1,
                cv2.LINE_AA)


def compose(frame_bgr, faces, frame_idx, verdict_changes, fps):
    """Video panel (left) + verdict panel (right) with score and cue bars."""
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    video = cv2.resize(frame_bgr, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / frame_bgr.shape[1], VIDEO_H / frame_bgr.shape[0]
    for i, f in enumerate(faces):
        x, y, w, h, _ = f["box"]
        score, verdict = f["score"], f["verdict"]
        lx, ly, lw, lh = int(x * sx), int(y * sy), int(w * sx), int(h * sy)
        color = (0, 0, 255) if verdict == "SUSPECT" else (0, 200, 0)
        cv2.rectangle(video, (lx, ly), (lx + lw, ly + lh), color, 3)
        tag = "FACE %d  %s  %.0f" % (i + 1, verdict, score)
        tx = min(lx, VIDEO_W - 250)
        if ly >= 34:  # tag above the box; otherwise below it
            cv2.rectangle(video, (tx, ly - 30), (tx + 250, ly), color, -1)
            cv2.putText(video, tag, (tx + 6, ly - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                        cv2.LINE_AA)
        else:
            cv2.rectangle(video, (tx, ly + lh), (tx + 250, ly + lh + 30),
                          color, -1)
            cv2.putText(video, tag, (tx + 6, ly + lh + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                        cv2.LINE_AA)
        # confidence bar along the inside bottom edge of the box
        bx0, by0 = lx, ly + lh - 12
        cv2.rectangle(video, (bx0, by0), (bx0 + lw, by0 + 10), (40, 40, 40), -1)
        cv2.rectangle(video, (bx0, by0),
                      (bx0 + int(lw * score / 100.0), by0 + 10), color, -1)
    canvas[:, 0:VIDEO_W] = video

    panel = np.zeros((CANVAS_H, CANVAS_W - VIDEO_W, 3), dtype=np.uint8)
    panel[:] = (24, 24, 28)
    cv2.putText(panel, "DEEPFAKE CHECK", (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2,
                cv2.LINE_AA)
    cv2.putText(panel, "YuNet + artifact cues", (16, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1,
                cv2.LINE_AA)
    if faces:
        f = max(faces, key=lambda d: d["box"][2] * d["box"][3])
        x, y, w, h, _ = f["box"]
        crop = frame_bgr[y:y + h, x:x + w]
        if crop.size:
            thumb = cv2.resize(crop, (220, 220))
            panel[80:300, 50:270] = thumb
            vcolor = (0, 0, 255) if f["verdict"] == "SUSPECT" else (0, 200, 0)
            cv2.rectangle(panel, (50, 80), (270, 300), vcolor, 3)
        y0 = 330
        cv2.putText(panel, "FACE 1: %s" % f["verdict"], (16, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, vcolor, 2, cv2.LINE_AA)
        draw_bar(panel, 16, y0 + 30, 200, f["score"] / 100.0,
                 vcolor, "MANIPULATION SCORE", "%.0f / 100" % f["score"])
        draw_bar(panel, 16, y0 + 90, 200, f["subs"]["boundary"],
                 (0, 165, 255), "BLENDING BOUNDARY",
                 "%.2f" % f["cues"]["ring"])
        draw_bar(panel, 16, y0 + 150, 200, f["subs"]["frequency"],
                 (0, 165, 255), "FREQUENCY IRREGULARITY",
                 "hf %.2f" % f["cues"]["hf_share"])
        draw_bar(panel, 16, y0 + 210, 200, f["subs"]["smoothness"],
                 (0, 165, 255), "SKIN SMOOTHNESS",
                 "lap %.0f" % f["cues"]["lap_var"])
        cv2.putText(panel, "threshold: score >= %.0f = SUSPECT" % SUSPECT_THRESHOLD,
                    (16, y0 + 250), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (180, 180, 180), 1, cv2.LINE_AA)
    else:
        cv2.putText(panel, "NO FACE IN FRAME", (16, 330),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2,
                    cv2.LINE_AA)
    cv2.putText(panel, "frame %d   verdict changes: %d"
                % (frame_idx, verdict_changes), (16, CANVAS_H - 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
                cv2.LINE_AA)
    cv2.putText(panel, "score = flag for review,", (16, CANVAS_H - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1,
                cv2.LINE_AA)
    cv2.putText(panel, "never forensic proof.", (16, CANVAS_H - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1,
                cv2.LINE_AA)
    canvas[:, PANEL_X:CANVAS_W] = panel
    # top banner spans the video panel only, so it never clips the
    # verdict panel's title
    cv2.rectangle(canvas, (0, 0), (VIDEO_W, 30), (0, 0, 0), -1)
    cv2.putText(canvas, "DEEPFAKE DETECTION — REAL / SUSPECT per face",
                (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------- main

def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def parse_source(value):
    if value is None or value == "pick":
        return pick_file()
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true",
                    help="rendered presenter (internal logic check only)")
    ap.add_argument("--max-seconds", type=float, default=30)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    detector = None if args.simulate else FaceDetector(args.model)

    cap = None
    if not args.simulate:
        src = parse_source(args.source)
        if not src:
            print("No video chosen. Exiting.")
            return 1
        try:
            src = int(src)
        except (TypeError, ValueError):
            pass
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print("Could not open video source: %r" % (src,))
            return 1

    out_path = args.out
    base, _ = os.path.splitext(out_path)
    summary_path = base + "_summary.txt"
    events_path = base + "_events.log"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
        (CANVAS_W, CANVAS_H))
    events = []

    def log_event(t, text):
        line = "[%6.1fs] %s" % (t, text)
        events.append(line)
        print(line)

    total_frames = int(args.max_seconds * args.fps)
    boxes = []
    hold_left = 0
    # per-face (index) state: rolling score history + last verdict
    score_hist = {}
    last_verdict = {}
    frames_with_faces = 0
    max_faces = 0
    verdict_changes = 0
    suspect_frames = 0
    real_frames = 0
    scores_seen = []
    t_start = time.time()
    frame_idx = 0

    while frame_idx < total_frames:
        if args.simulate:
            frame = render_sim_scene(frame_idx / args.fps)
            ok = True
            fresh = sim_face_source(frame)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    print("End of video at frame %d." % frame_idx)
                    break
            # Detect at the source's native resolution first: YuNet
            # throws small false positives on the downscaled frame
            # (background foliage) that it does not see at full size.
            fresh_native = detector.detect(frame)
            fx = 1280 / frame.shape[1]
            fy = 720 / frame.shape[0]
            fresh = [(int(x * fx), int(y * fy), int(w * fx), int(h * fy), s)
                     for (x, y, w, h, s) in fresh_native]
            frame = cv2.resize(frame, (1280, 720))
        t = frame_idx / args.fps

        if fresh:
            boxes, hold_left = fresh, HOLD_FRAMES
        elif hold_left > 0:
            hold_left -= 1
        else:
            boxes = []

        faces = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for i, (x, y, w, h, det_score) in enumerate(boxes):
            roi = gray[y:y + h, x:x + w]
            if roi.size == 0:
                continue
            cues = artifact_cues(roi)
            raw_score, subs = manipulation_score(cues)
            hist = score_hist.setdefault(i, deque(maxlen=SMOOTH_FRAMES))
            hist.append(raw_score)
            score = float(np.mean(hist))
            verdict = "SUSPECT" if score >= SUSPECT_THRESHOLD else "REAL"
            faces.append({"box": (x, y, w, h, det_score), "cues": cues,
                          "subs": subs, "score": score, "verdict": verdict})
            scores_seen.append(score)
            if verdict == "SUSPECT":
                suspect_frames += 1
            else:
                real_frames += 1
            prev = last_verdict.get(i)
            if prev is not None and prev != verdict:
                verdict_changes += 1
                log_event(t, "Face %d verdict changed: %s -> %s "
                          "(score %.0f)" % (i + 1, prev, verdict, score))
            elif prev is None:
                log_event(t, "Face %d first verdict: %s (score %.0f)"
                          % (i + 1, verdict, score))
            last_verdict[i] = verdict

        count = len(faces)
        if count > 0:
            frames_with_faces += 1
        max_faces = max(max_faces, count)

        canvas = compose(frame, faces, frame_idx, verdict_changes, args.fps)
        writer.write(canvas)
        if not args.no_display:
            try:
                cv2.imshow("Deepfake Detection — Q to quit", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
            except cv2.error:
                pass  # headless OpenCV: no GUI available
        frame_idx += 1

    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # headless OpenCV

    wall = time.time() - t_start
    n = max(frame_idx, 1)
    if scores_seen:
        s_min, s_max = min(scores_seen), max(scores_seen)
        s_mean = float(np.mean(scores_seen))
    else:
        s_min = s_max = s_mean = 0.0
    summary = [
        "Deepfake Detection — run summary",
        "mode: %s" % ("simulation (rendered presenter)" if args.simulate
                      else "real footage: %s" % (args.source or "picker")),
        "frames rendered: %d (%.1f s at %d fps)" % (n, n / args.fps, args.fps),
        "frames with >= 1 face: %d (%.1f%%)" % (
            frames_with_faces, 100.0 * frames_with_faces / n),
        "peak faces in one frame: %d" % max_faces,
        "face-frames scored REAL: %d; scored SUSPECT: %d"
        % (real_frames, suspect_frames),
        "manipulation score over scored face-frames: min %.1f, mean %.1f, "
        "max %.1f (threshold %.0f = SUSPECT)" % (s_min, s_mean, s_max,
                                                 SUSPECT_THRESHOLD),
        "verdict changes logged: %d" % verdict_changes,
        "detector: YuNet (OpenCV DNN, score >= %.2f); cues: blending-"
        "boundary edge density, FFT high-frequency share, Laplacian "
        "skin-texture variance" % SCORE_THRESHOLD,
        "wall time: %.1f s (%.1f fps render)" % (wall, n / max(wall, 0.01)),
        "note: the score is a flag for human review, never forensic "
        "proof of a fake.",
    ]
    with open(summary_path, "w") as f:
        f.write("\n".join(summary) + "\n")
    with open(events_path, "w") as f:
        f.write("\n".join(events) + ("\n" if events else ""))
    print("\n".join(summary))
    print("Wrote %s, %s, %s" % (out_path, summary_path, events_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
