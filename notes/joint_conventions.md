# Joint conventions: each model and dataset next to ISB

This note lists how every source we compare defines its joints and angles, where
that differs from ISB, and where a constant offset should be expected. It is the
reference for converting everything into the common ISB table
(`notes/isb_angle_table.md`) and for reading the results.

ISB reference frame for every segment: **X forward, Y up, Z right**.
ISB sequences: trunk Z-X-Y (thorax vs pelvis), shoulder Y-X-Y (humerus vs thorax),
elbow flexion about Z, pronation/supination about the forearm's long axis (Y).

## 1. What each source gives us

| Source | Role | What it outputs | Reference pose (all angles 0) | Frame |
| --- | --- | --- | --- | --- |
| HSMR | model | SKEL pose `q` (46 named DOFs) + SKEL joints and bone orientations | standing, arms down | SKEL / OpenSim: Y up, X forward, Z right |
| Fast SAM 3D Body | model | MHR body; we use the official MHR → SMPL conversion, then SMPL → SKEL | SMPL: T-pose (arms horizontal) | SMPL: Y up, Z forward, X to the body's left |
| CameraHMR | model | SMPL (24 joints, axis-angle per joint) | T-pose (arms horizontal) | camera frame |
| OpenCap | ground truth | OpenSim IK coordinates in `.mot` (e.g. `arm_flex_r`, `elbow_flex_r`, `pro_sup_r`, `lumbar_extension`) | standing, arms down | OpenSim: Y up, X forward, Z right |
| Fit3D | ground truth | 3D positions of 25 joints (`joints3d_25`) only | none (positions) | capture-system world frame; vertical estimated per sequence in `isb_angles.estimate_up` |

## 2. Angle by angle

"Native" = the source's own parameter. "Route" = how we get the ISB angle.

| ISB angle | HSMR (SKEL) | Fast SAM 3D Body / CameraHMR (SMPL) | OpenCap (OpenSim) | Fit3D | Offset expected? |
| --- | --- | --- | --- | --- | --- |
| Trunk flexion / lateral bending / axial rotation | Native: split over two joints, `lumbar_*` and `thorax_*` (bending, extension, twist), each composed in Y-Z-X order, not ISB's Z-X-Y. Route: joint positions → `isb_angles.trunk_angles` | Native: three generic spine ball joints (SMPL 3, 6, 9). Route: positions → `trunk_angles` | Native: `lumbar_extension`, `lumbar_bending`, `lumbar_rotation`. Usable directly (one lumbar joint) | Route: positions → `trunk_angles` | **Yes, small.** Positions can't see pelvis tilt, so all position-based trunk angles are vs a level pelvis. OpenCap's native angles are vs the real pelvis, so a constant difference of a few degrees is likely. |
| Shoulder plane of elevation / elevation / axial rotation | Native: `shoulder_r_x/y/z` is the humerus **relative to the scapula** (which has its own 3 DOFs), rotated about X, then Y, then Z, not Y-X-Y. Not ISB as-is. Route: positions → `shoulder_angles`, or thorax + humerus bone orientations → Y-X-Y | Native: collar (SMPL 13/14) + shoulder (16/17) ball joints, zero = arm horizontal. Route: positions → `shoulder_angles` | Native: `arm_flex`, `arm_add`, `arm_rot` (humerus vs thorax, Z-X-Y order). Route: positions or rotation re-decomposed into Y-X-Y | Route: positions → `shoulder_angles` | **Yes if native rotations are used**: SMPL's zero is arms horizontal (about 90° off in elevation), and SKEL measures from the scapula, not the thorax. **No by definition** on the position route, but each model places the shoulder joint centre slightly differently, which shows up as a small constant bias. |
| Elbow flexion | Native: `elbow_flexion` (1 DOF, axis within ~3° of ISB Z). Directly comparable | Native: elbow ball joint. Route: positions → `elbow_flexion` | Native: `elbow_flex`. Directly comparable | Route: positions → `elbow_flexion` | **Small.** Hinge axis vs straight-line definition and different joint centres can give a few degrees of constant offset. Check the mean difference per model. |
| Forearm pronation/supination | Native: `pro_sup` (radius about its long axis). Directly comparable | Not modelled in SMPL (no separate radius). Only available after SMPL → SKEL | Native: `pro_sup`. Directly comparable | **Not available**: positions can't measure twist (Dec 8 finding) | Unknown until tested. Note the only ground truth is OpenCap, where it barely moves (median range ~10–12°). |
| Wrist flexion | Native: `wrist_flexion` (first hand DOF, rotation about the hand's X axis in SKEL's frame; check the sign against ISB's Z) | Native: wrist ball joint. Route: positions → `wrist_flexion` | **Not modelled** (no wrist joint in the OpenCap model) | Route: positions → `wrist_flexion` (unsigned) | Unknown. Our position-based value is unsigned, so compare magnitudes only. |

## 3. Joint positions for MPJPE / PA-MPJPE

Every source defines "the shoulder joint" a bit differently: SKEL from its bones,
SMPL with a regressor from the mesh surface, Fit3D from the capture system's skeleton,
OpenCap from markers and the OpenSim model. So:

- Compare only a **common subset**: pelvis (or mid-hip), hips, knees, ankles, shoulders, elbows, wrists, neck.
- Expect a **constant per-joint bias** (often largest at hips and shoulders). `metrics.per_joint_error` shows it: a joint whose error is almost the same in every frame is a definition offset, not a tracking error.
- HSMR ships joint regressors (`SMPL_to_J19.pkl`, `J_regressor_SKEL_mix_MALE.pkl`) to put SMPL and SKEL joints on a shared 19-joint set. These are a candidate for making the models comparable with each other.

## 4. Corrections to `notes/isb_angle_table.md`

Reading SKEL's source (`external/SKEL/skel/kin_skel.py`, `skel_model.py`) shows:

- SKEL **does** model the wrist: `wrist_flexion` and `wrist_deviation` on each side.
- SKEL's shoulder parameters are **not** plane of elevation / elevation / axial rotation in a Y-X-Y sequence. They are `shoulder_x/y/z`, for the humerus attached to the scapula (as described in the SKEL paper), plus three scapula DOFs. Getting ISB shoulder angles from HSMR therefore needs a conversion, not just a sign check.
- The trunk sequence in ISB is Z-X-Y (flexion about Z first). The table currently says X-Z-Y.

## 5. Open questions for Ivan

1. **Shoulder and trunk:** is the position-based route acceptable? It treats every model the same way, but can't see scapula motion or pelvis tilt. Or should HSMR be evaluated from SKEL's bone orientations?
2. **Pronation/supination:** Fit3D has no usable ground truth for it (positions only). Is evaluating it on OpenCap alone acceptable, given how little it moves there?
3. **Offsets:** should a constant per-angle offset (mean difference over a trial) be removed before reporting joint-angle error, with the offset itself reported separately?
4. **MPJPE joint set:** use HSMR's 19-joint regressor set, or a hand-picked common subset matched to Fit3D's 25 joints and OpenCap?
