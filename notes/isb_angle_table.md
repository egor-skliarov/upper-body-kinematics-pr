# ISB Target-Angle Table

This table is the common output format every model (HSMR, Fast SAM 3D Body,
third model TBD) and every dataset (OpenCap, Fit3D) will be converted into for
comparison. ISB definitions are from `notes/ISB_recommendations.md`
(Wu et al. Parts I & II). Dataset coverage is from Friday's OpenCap/Fit3D
verification notebooks.

| Angle | ISB definition | Parent segment | Child segment | Rotation sequence |
| --- | --- | --- | --- | --- |
| Trunk flexion/extension | Rotation α around e1 (fixed to the proximal vertebra/pelvis), forward bend positive | Pelvis | Thorax | X-Z-Y (lumbar spine triad; α=flexion-ext, β=lateral bend floating, γ=axial rot) |
| Trunk lateral bending | Rotation β around the floating axis e2, common perpendicular of e1 and e3 | Pelvis | Thorax | X-Z-Y |
| Trunk axial rotation | Rotation γ around e3 (fixed to the distal vertebra/thorax) | Pelvis | Thorax | X-Z-Y |
| Shoulder plane of elevation | Rotation γ1 around e1 (fixed to thorax's Y-axis); 0°=abduction, 90°=forward flexion | Thorax | Humerus | Y-X-Y (Euler, not floating-axis — GH/thoracohumeral special case) |
| Shoulder elevation | Rotation β around e2 (X-axis), how far the arm is raised; ISB convention makes this negative | Thorax | Humerus | Y-X-Y |
| Shoulder axial rotation | Rotation γ2 around e3, aligned with humerus's own long axis; internal (+) / external (−) rotation | Thorax | Humerus | Y-X-Y |
| Elbow flexion | Rotation α around e1 (humerus-fixed, approximating true flexion axis); flexion positive | Humerus | Forearm (ulna) | Z-X-Y (humeroulnar joint) |
| Forearm pronation/supination | Rotation γ around e3 (radius's own long axis, Yr); pronation positive | Humerus | Forearm (radius) | X-Z-Y (radioulnar joint) |
| Wrist flexion/deviation | Rotation α (flexion, around proximal segment Z-axis) and β (radial/ulnar deviation, floating axis) | Forearm (radius) | Hand (3rd metacarpal) | Z-?-Y (global wrist, flexion α / deviation β) |

## Dataset coverage (from data verification)

| Angle | OpenCap | Fit3D |
| --- | --- | --- |
| Trunk flexion/extension | ✅ confirmed, real motion | not primary focus |
| Trunk lateral bending | ✅ confirmed, but weak outside walkingTS trials | not primary focus |
| Trunk axial rotation | ✅ confirmed, but weak (near absent) | not primary focus |
| Shoulder plane of elevation / flexion | ✅ confirmed, real motion (`arm_flex`) | present |
| Shoulder elevation / abduction | weak (`arm_add`, median ~14-17°) | present but weak |
| Shoulder axial rotation | present but weak-to-moderate (`arm_rot`, median ~28-30°), not ISB-convention — needs conversion | present but weak (median ~16°, best 26-34°) |
| Elbow flexion | ✅ confirmed, real motion | ✅ confirmed, real motion |
| Forearm pronation/supination | weak (median ~10-12°) | ✅ confirmed, real motion (median ~52°) |
| Wrist flexion/deviation | ❌ not modeled at all (OpenSim model has no wrist joint) | ✅ flexion confirmed (median ~35°); deviation unconfirmed — check if Fit3D body_pose indices 19/20 include it or only flexion |

**Known gap (already flagged for Monday's proposal to Ivan):** shoulder axial
rotation is weakly covered in both datasets (median ~16-30°) — the single
biggest limitation of the OpenCap+Fit3D combination for this project.

## Model → ISB-angle conversion notes (started; third model not yet chosen)

| Angle | HSMR (SKEL q) | Fast SAM 3D Body (SMPL, via MHR) | Third model |
| --- | --- | --- | --- |
| Trunk (all three) | SKEL's spine is parameterized as 3 joints (lumbar/thoracic/cervical) via its own constant-curvature Euler angles (X-Z-Y per paper 1, Eq. 1) — likely close to ISB convention but needs an explicit axis/sign mapping check, not a free lunch | SMPL spine = generic ball joints, no anatomical convention at all — requires full conversion (fit SKEL to the SMPL mesh, as papers 1/2 describe, or another angle-extraction method) | TBD |
| Shoulder (plane of elevation, elevation, axial rotation) | SKEL's humerus already has 3 DOF named plane-of-elevation/elevation/axial-rotation in a Y-X-Y sequence (paper 1) — this is the closest-to-direct output of any candidate model, likely just needs sign/offset conventions checked | SMPL shoulder = single ball joint, no scapula modeling — requires conversion via SKEL fitting | TBD |
| Elbow flexion | SKEL models elbow as a 1-DOF hinge — directly comparable | SMPL elbow = ball joint — requires conversion | TBD |
| Forearm pronation/supination | SKEL models this as the radius rotating relative to the ulna, 1 DOF — directly comparable, matches ISB radioulnar definition | Not modeled distinctly in SMPL (no separate radius/ulna) — requires conversion | TBD |
| Wrist flexion/deviation | SKEL does not explicitly model a wrist joint beyond the forearm — needs checking in SKEL's source/paper for whether any wrist DOF exists | SMPL hand/wrist is a ball joint (lower fidelity) — requires conversion | TBD |

**Bottom line:** HSMR's SKEL output is structurally the closest to ISB
conventions for every upper-body angle and should need the least conversion
work (mostly axis/sign checks). Fast SAM 3D Body's SMPL output will need a
full SMPL→SKEL-style conversion pipeline (similar to what paper 2's SKELify
or paper 1's optimization does) before any of these angles can be extracted.
The third model's conversion path depends entirely on which output format it
uses — to be filled in once it's chosen (Sunday's task).