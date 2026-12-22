# NOTICE — third-party & weights

## PulseCam (this repository)

PulseCam (Web HUD, demos, docs) is released under the [MIT License](LICENSE).
It is an **rPPG** (remote Photoplethysmography) learning / demo project — **not a medical device**.

## Runtime dependency

Inference depends on the pip package **open-rppg** (MIT):

- https://github.com/KegangWangCCNU/open-rppg
- API docs: https://kegangwangccnu.github.io/open-rppg/

PulseCam wraps camera I/O, HUD, emotion/behavior display layers, and loads a local checkpoint file.

## Checkpoint `PulseCam-HR-v1`

- **Public model id:** `PulseCam-HR-v1`
- **File:** `weights/PulseCam-HR-v1.weights.h5`
- **Loader:** open-rppg **FacePhys** network class (`load_FacePhys`) reads that `.h5`

This id is the name used inside PulseCam. Upstream open-rppg also ships presets such as `FacePhys.rlap`; see that project for preset definitions and training claims. PulseCam does **not** restate upstream training as its own.

Personal study notes on rPPG training concepts: `docs/rppg-training-study.html` (not a claim about this checkpoint’s training run).

## Behavior / expression panels

Gaze / motion / attention on the HUD are **display-side proxies** from face-box motion (not clinical eye-tracking or action recognition). Mood/expression is an interpretive demo layer.
