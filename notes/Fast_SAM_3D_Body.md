# Paper Notes: Fast SAM 3D Body

**Reference:** Yang, T., He, S., Jing, H., Yang, J., Liu, Z., Zou, C., Wang, Y. (2026).
*Fast SAM 3D Body: Accelerating SAM 3D Body for Real-Time Full-Body Human Mesh Recovery.*

**Code:** https://github.com/yangtiming/Fast-SAM-3D-Body
**Video overview:** https://www.youtube.com/watch?v=UvNVlp6IcNw

## Focus questions

**1. What is MHR?**

MHR (Momentum Human Rig) is a parametric human body model, similar in role
to SMPL/SKEL but with its own parameterization. Its distinguishing feature is
that it **decouples skeletal structure from soft-tissue deformation** — i.e.
it separates "where the bones are" from "how skin/fat deform on top of
them," rather than baking everything into one blend-shape system like SMPL.
SAM 3D Body's decoder natively predicts MHR parameters. The problem: most
downstream infrastructure (standard benchmarks, humanoid robot control
frameworks, teleoperation pipelines) is built around SMPL, not MHR
(N_mhr = 18,439 vertices vs N_smpl = 6,890), so MHR output must be
translated to SMPL to be usable in those contexts.

**2. Which conversion is "official" (iterative fitting) vs. the fast learned MLP?**

- **"Official"/iterative (original, slow, Eq. 1):** optimize SMPL pose/shape
  parameters Θ so the resulting SMPL mesh matches the MHR mesh as closely as
  possible (vertex-to-vertex distance), plus anatomical regularizers. Requires
  **hundreds of optimization steps per person** — this is the single
  slowest stage of the whole original pipeline (~0.2–0.8 FPS).
- **Fast learned MLP (this paper's contribution, Eq. 3–5):**
  1. Project MHR's predicted vertices onto the SMPL topology via precomputed
     barycentric coordinates (one matrix multiply, no optimization).
  2. Subsample 1,500 vertices from the result, center them, flatten into a
     **4,500-dimensional** input vector.
  3. Feed through a 3-layer MLP: **4,500 → 512 → 256 → 76** (~2.5M params),
     where the 76-dim output = global orientation (3) + body pose (63, for
     21 joints) + shape (10).
  4. The MLP is trained in advance on pairs of (MHR mesh → iteratively-fit
     "correct" SMPL target), using a vertex loss + parameter loss.
  5. A small extra denoising MLP (trained on clean AMASS poses) cleans up
     anatomically implausible outputs afterward, at negligible (~0.1ms) cost.
  - Result: near-identical accuracy to the iterative method, at **>10,000×
    the speed** (0.24→1992 FPS on 3DPW; 0.23→2398 FPS on EMDB).

**3. On what GPU were FPS measured?**

Main accuracy/speed benchmarks (Tables 1–8): a single **NVIDIA RTX 6000 Ada
Generation** GPU (16-core AMD Threadripper PRO 3955WX CPU, PyTorch 2.5.1,
CUDA 11.5, batch size 1). The real-time humanoid teleoperation demo
(65ms/frame end-to-end) specifically used an **NVIDIA RTX 5090**.

## Why this matters for the project

- This is an acceleration framework for an existing model (SAM 3D Body /
  MHR), not a new biomechanically-accurate model — its output, after
  conversion, is standard SMPL, which still has SMPL's ball-joint
  limitations (no anatomical joint limits) unless further converted toward
  SKEL/ISB-style angles.
- Directly relevant to this project's existing MHR↔SMPL/SMPL-X conversion
  tooling (`external/MHR/tools/mhr_smpl_conversion`) — the same MHR→SMPL
  conversion problem this paper speeds up.
- Confirms inference speed is not a practical bottleneck (65ms/frame) for
  running this model over the full OpenCap/Fit3D datasets.

## Useful numbers (if needed for the report)

- MHR mesh: 18,439 vertices. SMPL mesh: 6,890 vertices.
- End-to-end speedup: up to 10.9× (pipeline); up to ~10,000× (MHR→SMPL conversion alone).
- Accuracy on 3DPW/EMDB benchmarks: within a few mm of the original SAM 3D Body (sometimes better, e.g. LSPET PCK).