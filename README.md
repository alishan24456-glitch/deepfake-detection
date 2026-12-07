# Deepfake Detection — is this face real or AI-manipulated?

YuNet face detection crops each face in a video, and a manipulation
score built from classical artifact cues — blending-boundary edge
density around the face, frequency-domain irregularity, and unnatural
skin-texture smoothness — gives a live **REAL / SUSPECT** verdict per
face, with a confidence bar and a timestamped event log on verdict
changes. The verdict panel shows the score and each cue's value, so
you can see *why* a face was flagged.

**This score is a flag for human review, never forensic proof that a
face is fake (or real).** It uses transparent, classical cues — no
deep classifier — so it can be fooled by a good fake and can flag an
unusual real face. Treat SUSPECT as "look closer", not as a verdict
on a person.

This judges whether a face is **authentic**. It is different from
`face-blur-privacy-shield` (redacts faces), `face-recognition-attendance`
(identifies *who* someone is) and `emotion-recognition` (reads how
someone feels).

## What it does

- **Face detection:** YuNet (OpenCV's DNN face detector,
  `face_detection_yunet_2023mar.onnx`, 233 KB, shipped in this folder)
  — no torch, no MediaPipe, no Haar cascades.
- **Manipulation score (0–100) per face, from three cues:**
  - *Blending boundary* — Canny edge density in a band just inside the
    face-box edge. A face-swap seam shows up here.
  - *Frequency irregularity* — share of FFT energy above 0.55 Nyquist.
    Manipulated faces are often over-smoothed (too little high-frequency
    energy) or carry resampling spikes (too much).
  - *Skin-texture smoothness* — Laplacian variance of the face
    interior. Natural skin has texture; a swapped or smoothed face is
    unnaturally flat.
  - Score ≥ 50 = **SUSPECT**, below = **REAL**. Scores are smoothed
    over a 10-frame rolling mean so a single odd frame never flips a
    verdict.
- **Small-face guard:** YuNet boxes shorter than 25% of the frame
  height are skipped — YuNet fires on small background patches at that
  size, and the texture/frequency cues need more pixels to mean
  anything. Detection runs at the source's native resolution before
  the frame is resized, for the same reason.
- **Live panel:** face crop, verdict, score bar, per-cue bars, frame
  counter and verdict-change count.
- **Event log:** a line every time a face's verdict changes, with the
  timestamp and the score at the change.

## Demo (real footage)

`deepfake-detection-demo.mp4` — free-license Pexels footage, a woman
talking to camera, frontal face (Pexels video 8048249). The clip is
13.6 s, looped to 30 s. Verified 7 Dec 2026 — see
`deepfake-detection-demo_summary.txt` for the exact counters.

- 900 frames rendered (30.0 s at 30 fps), face in 900/900 frames (100%)
- 1 face throughout; **900 face-frames scored REAL, 0 SUSPECT**
- Manipulation score over the run: **min 0.0, mean 4.3, max 7.8**
  (threshold 50 = SUSPECT) — a wide margin
- 0 verdict changes
- Typical per-frame cues on this clip: ring edge density 0.02–0.03,
  high-frequency share 0.11–0.20, Laplacian variance mean 77

**What the demo does NOT show:** the SUSPECT path. Stock footage
contains no known deepfake, so no real manipulated face was available
to film. The SUSPECT verdict is verified in simulation only (below) —
the demo video shows a real face correctly reading REAL, nothing more.

H.264 copy in `../project-demos/linkedin-h264/` (codec-verified h264,
yuv420p, faststart); frames inspected.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a presenter at a desk whose face is natural for
the first 8 seconds, then manipulated: a visible blending seam
rectangle just inside the face boundary, plus heavy blurring and
flattening of the face interior. The simulation's face source finds
the face with a skin-colour mask + contours — the scoring, verdict
and event logic are the exact same code as real mode, and the scorer
never sees the simulation's ground truth. Verified 7 Dec 2026
(15 s run):

- 450 frames, face in 450/450 frames; **247 face-frames REAL,
  203 SUSPECT; 1 verdict change** — REAL → SUSPECT at 8.2 s (score 55)
- Score range 5.8–67.8 (natural face ≈ 6, manipulated face ≈ 67)
- The flip is driven by the boundary cue (ring density 0.03 → 0.12)
  and the frequency cue (high-frequency share 0.18 → 0.25). The
  smoothness cue barely moved in the render (Laplacian variance
  ≈ 30 in both halves) because the renderer's soft shading dominates
  it — on real footage the cue is calibrated from the real clip's
  measured range instead.

## Honest limitations

- **An artifact score is not proof.** A skilled deepfake can pass
  all three cues, and an unusual real face (heavy make-up, beauty
  filter, harsh lighting, low resolution) can score high. Never use
  this to accuse a person.
- A face that is turned away, occluded or very small is skipped or
  may be missed — the count is detected faces, not a census.
- The cues are tuned for frontal, well-lit, talking-head footage.
  Side profiles, fast motion and heavy compression weaken them.
- The simulation's manipulated face is a scripted seam + blur, not
  a real deepfake — it proves the scoring and verdict-change logic
  end to end, not that the tool catches real-world fakes.
- Scores are smoothed over 10 frames, so a verdict change lags a
  sudden manipulation by about a third of a second.

## Thresholds (measured, not guessed)

Calibrated on the real demo clip (41 sampled frames, YuNet):

| cue | real-face range | scores 0 at | scores 1 at |
| --- | --- | --- | --- |
| ring edge density | 0.000–0.032 | ≤ 0.03 | ≥ 0.12 |
| high-frequency share | 0.11–0.20 | 0.10–0.21 | < 0.04 or > 0.29 |
| Laplacian variance | 4–132 (mean 77) | ≥ 40 | ≤ 5 |

Weights: boundary 0.40, frequency 0.30, smoothness 0.30.
Verdict: score ≥ 50 = SUSPECT.

## Weights

`face_detection_yunet_2023mar.onnx` (233 KB, from the OpenCV model
zoo) ships in this folder. If it is missing, the script exits with
the download command.

## Usage

```bash
pip install -r requirements.txt
python deepfake_detection.py                    # file picker
python deepfake_detection.py --source face.mp4
python deepfake_detection.py --source 0         # webcam
python deepfake_detection.py --simulate --max-seconds 30 --no-display
python deepfake_detection.py --source clip.mp4 --loop --max-seconds 30
```

In the display window, press Q to quit. Outputs next to `--out`
(default `output.mp4`): `output.mp4`, `output_summary.txt`,
`output_events.log`.
