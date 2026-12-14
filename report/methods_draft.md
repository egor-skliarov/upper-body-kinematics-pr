# Methods (draft)

## Model selection

<!-- Task 4d. Draft 13 Dec 2026. TODO: confirm with Ivan what "B3D" refers to, then add one sentence on it below. -->

I evaluate three single-image 3D human models that reach the SKEL skeleton [1] by different routes. HSMR [2] regresses SKEL pose and shape parameters directly from the image, so its joint angles need no conversion. Fast SAM 3D Body [3] predicts parameters of Meta's MHR body model, which I convert to SMPL and then to SKEL with the official tools. As the third model I chose CameraHMR [6], which regresses SMPL parameters directly from a single image and has strong published results on standard 3D pose benchmarks. CameraHMR serves as a simple, widely used SMPL baseline that is independent of the other two models. Together with Fast SAM 3D Body, it lets me measure how much error the SMPL → SKEL conversion adds compared with a model that predicts SKEL natively.

I also considered SKEL-CF [7], which, like HSMR, predicts SKEL parameters directly from a single image and reports lower errors than HSMR (for example, PA-MPJPE of 38.7 mm versus 54.8 mm on 3DPW). I did not include it, because it would be a second model of the same type as HSMR and would add nothing to the comparison between the two routes to SKEL, direct prediction and conversion from SMPL. Adding SKEL-CF as a stronger direct-SKEL model is a natural extension if time permits.

## Inference setup

<!-- TODO (Task 3): add how Fast SAM 3D Body and CameraHMR are run (detector, frame stride) once their runs are final. -->

All models run on one NVIDIA RTX 3090 (24 GB) on the JKU student server, each in its own conda environment with the authors' released code and checkpoints (versions pinned as git submodules, see the README). Every video is processed frame by frame as independent single images; no model uses temporal information.

HSMR needs a person bounding box per frame, which it gets from a ViTDet-H person detector. The detector is the slowest part of the pipeline (about 1 s per frame on the shared GPU), so I run it only on every 5th frame for OpenCap and every 10th frame for Fit3D and interpolate the box in between. On a test video this changed the predicted joints by 2.8 mm on average compared with running the detector on every frame, which is small compared with the errors I measure.

## Conversion to the common format

<!-- TODO (Task 3): fill in the conversion details and the conversion-quality check (vertex-to-vertex fit error) once Fast SAM 3D Body and CameraHMR are evaluated. -->

Every model's output is brought into the same three forms: 3D joint centres, SKEL pose parameters, and ISB joint angles.

- **HSMR** outputs SKEL pose (46 degrees of freedom) and shape parameters directly. I use two sets of joints from it: SKEL's own joint centres, and SMPL-style joints regressed from the SKEL skin mesh, which add the spine, neck and hand points needed for the trunk and wrist angles.
- **Fast SAM 3D Body** outputs an MHR body, which I convert to SMPL with the official MHR conversion tool and then to SKEL with the official SKEL alignment.
- **CameraHMR** outputs SMPL parameters, which I convert to SKEL with the same SKEL alignment.

## Joint angles

I evaluate the trunk (flexion, lateral bending, axial rotation), the shoulder (plane of elevation, elevation, axial rotation), elbow flexion, forearm pronation/supination and wrist flexion, following the ISB recommendations [5]. Angles are obtained in two ways, depending on what the reference provides:

- **From 3D joint positions (Fit3D).** For Fit3D, I compute the angles from joint positions with the same functions for the reference and for every model (`scripts/isb_angles.py`). Segment frames are built from joint centres in the ISB axis convention (X forward, Y up, Z right). The trunk angles are the thorax relative to a level pelvis (Z-X-Y sequence), the shoulder angles the humerus relative to the thorax (Y-X-Y sequence), and elbow and wrist flexion the bend between neighbouring segments. Left-side angles are computed by mirroring the left arm, so that both sides have the same meaning. Forearm pronation/supination cannot be computed from positions, because twisting the forearm does not move any joint centre.
- **From SKEL pose parameters (OpenCap).** SKEL and OpenCap's OpenSim model use the same coordinate names, so I compare the models' SKEL angles directly with OpenCap's IK angles: elbow flexion, pronation/supination, and the trunk. SKEL splits the trunk into a lumbar and a thoracic joint, whose angles I add to match OpenCap's single lumbar joint.

Different body models put the zero of some angles in different places, which shows up as a constant offset between a model and the reference. For each angle I therefore report three numbers per video: the mean absolute error, the constant offset (the mean of prediction minus reference), and the mean absolute error after subtracting that offset. The offset-removed error measures how well a model tracks the movement; the offset measures how differently the angle is defined. Angle differences are wrapped to ±180°.

## Metrics

- **MPJPE** (mean per-joint position error): the mean Euclidean distance between predicted and reference 3D joints, in millimetres, after aligning both skeletons at the mid-point of the hips. I use 13 joints that all models and Fit3D share: pelvis, hips, knees, ankles, shoulders, elbows and wrists, and I report the 6 upper-body joints separately. The reference joints are first transformed into each camera's coordinate frame, so that prediction and reference have the same orientation.
- **PA-MPJPE**: the same after Procrustes alignment, the best rotation, translation and scale of the prediction onto the reference in every frame. It measures whether the pose is right, independent of global position, orientation and body size.
- **Joint-angle error**: the mean absolute error per angle in degrees, with and without the constant offset (see above).
- **Temporal jitter**: the models treat every frame independently, so their output can shake from frame to frame although the real movement is smooth. I measure this as the acceleration error: the mean absolute difference between the second time derivative of the prediction and that of the reference, in °/s² for angles and mm/s² for joints (`scripts/metrics.py`). A constant offset does not change it, and real fast movements that the reference also contains are not counted as jitter. Only evenly spaced frames are used, with the real time step, and all models are compared on the same frames.
- **Inference speed**: frames per second on the RTX 3090, timing the model's forward pass with GPU synchronisation, and reporting the person detector and the conversion to SKEL separately. <!-- TODO (Task 3): fill in from results/speed/. -->

## Evaluation protocol

- **Trials.** OpenCap trials whose reference contains IK artifacts are excluded with the rule described in the Data section (31 of 160 trials, all drop jumps). <!-- TODO: the HSMR evaluation does not apply this filter yet; re-run after adding it. -->
- **Time alignment.** OpenCap's IK time stamps share the video's clock, so video frame k is compared with the IK sample at t = k / fps. A residual offset of up to ±0.5 s is estimated per video by matching knee and hip angles (median +0.02 s). Fit3D's video frames and joint positions are already frame-synchronised.
- **Cameras.** Every camera view is evaluated as a separate video: 5 views per OpenCap trial and 4 per Fit3D sequence. Results are averaged over all videos, weighted by the number of evaluated frames.
- **Same frames for all models.** When models are compared, each video is evaluated only on the frames for which every model has a prediction.

## References (to merge into the report's reference list)

- [1] Keller et al., From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans, ACM TOG (SIGGRAPH Asia) 2023.
- [2] Xia et al., Reconstructing Humans with a Biomechanically Accurate Skeleton, CVPR 2025.
- [3] Yang et al., Fast SAM 3D Body: Accelerating SAM 3D Body for Real-Time Full-Body Human Mesh Recovery.
- [5] Wu et al., ISB recommendations on definitions of joint coordinate systems of various joints, J. Biomech. 2002 (part I) and 2005 (part II).
- [6] Patel and Black, CameraHMR: Aligning People with Perspective, 3DV 2025.
- [7] Li et al., SKEL-CF: Coarse-to-Fine Biomechanical Skeleton and Surface Mesh Recovery, arXiv:2511.20157, 2025.
