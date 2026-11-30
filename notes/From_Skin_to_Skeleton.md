# Paper Notes: From Skin to Skeleton (SKEL/BSM)

**Reference:** Keller, M., Werling, K., Shin, S., Delp, S., Pujades, S., Liu, C.K., Black, M.J. (2023).
*From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans.* ACM Trans. Graph. 42(6), Article 553.

**Model/code/data:** https://skel.is.tue.mpg.de/
**Video overview:** https://www.youtube.com/watch?v=RB_bNAHj0Kg

## Focus questions

**1. What are SKEL's pose parameters (q)?**

SKEL has two parameter sets: **β**, the same SMPL shape space (body shape), and
**q ∈ ℝ⁴⁶**, the biomechanical pose vector. q has length 46 because it counts
anatomical *degrees of freedom*, not joints — each joint only gets as many
angles as it can physically move through (e.g. 1 for a hinge, 3 for a
ball-and-socket-like joint), unlike SMPL where every joint is a generic 3-DOF
ball joint.

**2. Which degrees of freedom does the shoulder (scapula, humerus) and forearm have?**

- **Shoulder (6 DOF total per arm):**
  - *Scapula* — 3 DOF: abduction, elevation, upward rotation. The scapula
    slides along an ellipsoid around the ribcage (Fig. 9b).
  - *Humerus* — 3 DOF, applied on top of the scapula: plane of elevation,
    elevation, axial rotation (Y-X-Y Euler sequence) — the standard ISB
    glenohumeral convention.
  - This replaces SMPL's single generic ball-joint shoulder with a
    biomechanically structured one.
- **Elbow** — 1 DOF: flexion only (true hinge, ulna relative to humerus).
- **Forearm pronation/supination** — 1 DOF: the radius rotates about an axis
  defined by the ulna's parent joint and the radius's extremity, while the
  ulna stays fixed. ("the hand rotates while the ulna stays fixed", Sec 4.2.)
  This is distinct from, not part of, elbow flexion.

**3. How is SKEL related to SMPL and to the OpenSim model BSM?**

- **To SMPL:** SKEL combines SMPL's mesh topology and shape space (β) with a
  realistic skeleton (from BSM), so that one shared set of parameters (β, q)
  drives *both* the skin mesh and the skeleton mesh at once — "the first
  model where the body surface and anatomical skeleton are directly
  controlled by the same set of shape and pose parameters." Because it shares
  SMPL's mesh topology, SKEL can be fit directly to any existing SMPL mesh
  (e.g. 3DPW, BEDLAM, MOYO in the paper), effectively upgrading SMPL pose
  data into biomechanically meaningful joint angles.
- **To BSM/OpenSim:** BSM (Biomechanical Skeleton Model) is the actual OpenSim
  skeleton (`.osim` file, 24 rigid bone groups + markers) that SKEL's anatomy
  is derived from. BSM itself is fit inside posed SMPL meshes from AMASS
  (using synthetic mocap markers + AddBiomechanics) to create the paired
  **BioAMASS** dataset. SKEL then inherits BSM's anatomical degrees of
  freedom but re-rigs them into a differentiable, directly-posable,
  SMPL-style model (fast forward pass, linear blend skinning), rather than
  requiring an expensive marker-based optimization per pose.

## Why this matters for the project

SKEL's shoulder (scapula+humerus) and forearm (radius/ulna) joint
definitions are built to match ISB-style anatomical conventions — unlike
SMPL's ball joints or raw HSMR/SAM-3D-Body outputs. This makes SKEL (or the
ISB angle conventions it encodes) the natural reference frame to convert
model predictions into before comparing against ground-truth joint angles.

## Useful numbers (if needed for the report)

- BioAMASS built from 113 subjects, 2198 motion sequences, 9+ hours of motion data (AMASS subset).
- SKEL fit to SMPL meshes (DFAUST): mean vertex-to-vertex error ~0.9–1.1 cm, max ~1.9–2.5 cm.
- SKEL's regressed anatomical joints are shown to be closer to ground truth than SMPL's own joints (Fig. 10, Fig. 11, Table 1).