# Paper Notes: OpenCapBench

**Reference:** Gozlan, Y., Falisse, A., Uhlrich, S., Gatti, A., Black, M., Hicks, J., Delp, S., Chaudhari, A. (2024).
*OpenCapBench: A Benchmark to Bridge Pose Estimation and Biomechanics.* WACV 2024.

## Focus questions

**1. How are joint angles computed via OpenSim?**

Four steps:
1. **2D keypoint extraction** — run a 2D pose model, or a SMPL model, on video
   from two calibrated OpenCap cameras. If using a SMPL model, they don't use
   SMPL's own joints (too crude) — instead they project a fixed set of 35
   SMPL mesh vertices (chosen to match real anatomical markers) onto the
   image.
2. **3D triangulation** — combine the two cameras' 2D points into real 3D
   points using triangulation.
3. **Inverse Kinematics (IK)** — feed those 3D points into OpenSim's IK tool
   together with the **Rajagopal model**, a realistic virtual skeleton (with
   proper joint limits, e.g. a knee that only bends one way). IK means:
   given the measured 3D marker points, solve for the joint angles that make
   this virtual skeleton's own markers match them as closely as possible.
4. **Evaluation** — compare the resulting joint angles to OpenCap's real
   motion-capture ground truth (computed the same way, from real markers),
   using RMSE per joint over the whole movement.

**2. Which coordinates are compared?**

Only lower-body + trunk angles, because Rajagopal is a lower-body model:
Pelvic Tilt, Pelvic List, Pelvic Rotation, Hip Flexion, Hip Adduction, Hip
Rotation, Knee Flexion, Ankle Flexion, Subtalar Inversion/Eversion, Lumbar
Extension, Lumbar Bending, Lumbar Rotation. **No shoulder, elbow, wrist, or
forearm angles at all** — the paper explicitly lists upper-body kinematics
as missing/future work.

**3. How do they handle offsets between model and reference?**

- **Common marker set instead of each model's own joints:** both the
  predicted keypoints and the ground truth are converted into the same
  fixed 35-marker, MoCap-style vocabulary before running IK, so everything
  is compared in the same coordinate space rather than comparing
  differently-defined joints directly.
- **Fixing the sparse-keypoint problem (SynthPose):** standard 2D pose
  models predict very few points (~17-22, COCO-style), which isn't enough
  to pin down how a body segment is rotated (especially around the hips and
  shoulders), causing large angle errors even when the points themselves
  are roughly in the right place. Their fix, SynthPose, retrains existing
  2D pose models (keeping their learned features, just swapping the output
  layer) to predict the denser 35-marker set instead, trained on synthetic
  data (exact labels, no manual-annotation error) mixed with some real data.
  This roughly halves the average joint-angle error compared to using
  sparse keypoints or SMPL-vertex projections from SOTA SMPL models.

## Why this matters for the project

- This is the direct template for the project's own evaluation pipeline:
  predicted joints → common marker/angle convention → RMSE against
  real motion-capture ground truth, the same structure used here with
  OpenCap.
- They explicitly flag the lack of upper-body kinematics as a limitation —
  this project fills exactly that gap.
- Confirms that comparing raw model joints directly is a bad idea;
  converting through a shared marker/angle convention (as this project
  plans to do via ISB angles) is the right approach, matching how this
  paper avoids using SMPL's own joints directly.

## Useful numbers (if needed for the report)

- SynthPose roughly halves average joint-angle RMSE vs. sparse keypoints,
  up to 3-5x reduction for specific joints (Pelvis Tilt, Hip Flexion, Lumbar
  Extension).
- Marker set used: 35 SMPL vertices matching standard MoCap anatomical
  landmarks.
- Dataset: OpenCap (10 subjects, 16 movements each, 2-8 seconds, squats/
  sit-to-stand/drop jumps/walking).