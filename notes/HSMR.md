# Paper Notes: HSMR (Reconstructing Humans with a Biomechanically Accurate Skeleton)

**Reference:** Xia, Y., Zhou, X., Vouga, E., Huang, Q., Pavlakos, G. (2024).
*Reconstructing Humans with a Biomechanically Accurate Skeleton.* CVPR 2024.

**Project page / code:** https://isshikihugh.github.io/HSMR/
**Video overview:** https://www.youtube.com/watch?v=01051OhfwSE

## Focus questions

**1. What exactly does HSMR output?**

Given a single RGB image, a ViT backbone + transformer head regresses three
things: the camera **π**, the SKEL shape parameters **β** (same SMPL shape
space), and the SKEL pose parameters **q ∈ ℝ⁴⁶**. These parameters are the
model's actual output; feeding them into the SKEL function (from paper 1)
then produces the posed skin mesh and skeleton mesh, which can be rendered
for visualization (overlay on the image, side views, top views).

Internally, q is regressed via a "continuous rotation representation"
(converted to a rotation matrix for the loss, then to Euler angles to feed
SKEL) rather than regressing Euler angles directly — this was shown to
matter a lot in the ablation (Table 5): direct Euler-angle regression
performs clearly worse.

**2. On which datasets is it evaluated, and with which metrics?**

- **Training data** (reused from HMR2.0's setup, converted from SMPL to SKEL
  pseudo-GT): Human3.6M, MPI-INF-3DHP, COCO, MPII, AI Challenger, AVA,
  InstaVariety.
- **Evaluation datasets:**
  - 2D-only: COCO, LSP-Extended, PoseTrack → metric: PCK (Percentage of
    Correct Keypoints) @0.05 and @0.1.
  - 3D: 3DPW, Human3.6M, MOYO → metrics: MPJPE and PA-MPJPE (Procrustes-
    aligned MPJPE). On MOYO specifically, also MPVPE / PA-MPVPE (per-vertex
    surface error).
- **Biomechanical-validity metric** (separate from the above, measured only
  on MOYO, only for elbow and knee): frequency of joint-rotation "violations"
  exceeding 10°/20°/30° beyond the real anatomical limit.

**3. Why are SMPL rotations called biomechanically inaccurate?**

SMPL (and SMPL-X, GHUM) model every joint as a generic 3-DOF ball-and-socket
joint, with no concept of an anatomical rotation limit — so nothing stops a
regression network from predicting a knee or elbow angle that is physically
impossible for a real joint. The paper demonstrates this empirically
(Table 4): on MOYO, SMPL-regressing methods violate plausible elbow/knee
limits very frequently (e.g. HMR2.0: ~44–56% of frames exceed the limit by
\>10°, HybrIK even more). SKEL instead assigns each of its 46 pose parameters
to a single real anatomical DOF with an explicit rotation limit (e.g. knee:
0° extension to 135° flexion), and HSMR additionally enforces these limits
during training via a pose-prior penalty term (Eq. 3). As a result HSMR
violates the elbow limit (>10°) in 0.0% of frames and the knee limit in
well under 5%.

## Why this matters for the project

- HSMR is one of the three models being benchmarked, and it outputs SKEL
  parameters (q, β) directly — the most convenient format for mapping onto
  the ISB target-angle table, since SKEL's q is already anatomically
  structured.
- The joint-limit-violation analysis (Table 4) is a direct template for part
  of this project's own evaluation: measuring how often each model's
  predicted angles fall outside plausible anatomical ranges.
- HSMR roughly matches SMPL-based SOTA (HMR2.0) on standard benchmarks but
  is clearly better on extreme poses (MOYO) — relevant context if MOYO ends
  up being used as a supplementary/stress-test dataset later.

## Useful numbers (if needed for the report)

- SKEL pose vector: q ∈ ℝ⁴⁶, shape: β ∈ ℝ¹⁰.
- MOYO: HSMR outperforms HMR2.0 by >10mm MPJPE and >10mm PA-MPJPE; MPVPE 120.1mm (HSMR) vs 142.2mm (HMR2.0).
- Optimization-only baseline ("HMR2.0 + SKEL fit") is both less accurate and ~3 min/frame — far slower than HSMR's single feed-forward pass.