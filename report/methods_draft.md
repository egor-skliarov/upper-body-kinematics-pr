# Methods (draft)

## Model selection

<!-- Task 4d. Draft 13 Dec 2026. TODO: confirm with Ivan what "B3D" refers to, then add one sentence on it below. -->

We evaluate three single-image 3D human models that reach the SKEL skeleton [1] by different routes. HSMR [2] regresses SKEL pose and shape parameters directly from the image, so its joint angles need no conversion. Fast SAM 3D Body [3] predicts parameters of Meta's MHR body model, which we convert to SMPL and then to SKEL with the official tools. As the third model we chose CameraHMR [6], which regresses SMPL parameters directly from a single image and has strong published results on standard 3D pose benchmarks. CameraHMR serves as a simple, widely used SMPL baseline that is independent of the other two models. Together with Fast SAM 3D Body, it lets us measure how much error the SMPL → SKEL conversion adds compared with a model that predicts SKEL natively.

We also considered SKEL-CF [7], which, like HSMR, predicts SKEL parameters directly from a single image and reports lower errors than HSMR (for example, PA-MPJPE of 38.7 mm versus 54.8 mm on 3DPW). We did not include it, because it would be a second model of the same type as HSMR and would add nothing to the comparison between the two routes to SKEL, direct prediction and conversion from SMPL. Adding SKEL-CF as a stronger direct-SKEL model is a natural extension if time permits.

References (to merge into the report's reference list):
- [1] Keller et al., From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans, ACM TOG (SIGGRAPH Asia) 2023.
- [2] Xia et al., Reconstructing Humans with a Biomechanically Accurate Skeleton, CVPR 2025.
- [3] Yang et al., Fast SAM 3D Body: Accelerating SAM 3D Body for Real-Time Full-Body Human Mesh Recovery.
- [6] Patel and Black, CameraHMR: Aligning People with Perspective, 3DV 2025.
- [7] Li et al., SKEL-CF: Coarse-to-Fine Biomechanical Skeleton and Surface Mesh Recovery, arXiv:2511.20157, 2025.
