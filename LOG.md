# Progress log

- 2026-11-13 – Repository created.
- 2026-11-13 – SAM 3D Body access granted same day. Downloaded facebook/sam-3d-body-dinov3 checkpoint (~2.81GB) to checkpoints/sam-3d-body-dinov3/.
- 2026-11-14 – Task 2 (Model licences) complete: SKEL v1.1.1, SMPL, SMPL-X, SAM 3D Body checkpoint, and MHR submodule all in place. mhr_smpl_conversion dependencies installed (trimesh 4.12.2, scikit-learn, smplx, torch).
- 2026-11-27 – Fit3D (s05–s12, 8 subjects, 47 actions each): verified wrist/forearm/elbow/shoulder-rotation coverage via notebooks/check_fit3d_upperbody.ipynb. Verdict: wrist/forearm well covered (median ~52° pronation/supination, ~35° wrist bend, 44-45/47 actions >20°) — fills OpenCap's wrist gap. Elbow flexion fully covered (median ~54°). Shoulder rotation only modest (median ~16°, best 26-34°) — gap remains across both datasets, noted as limitation. Data quality: 133/376 files have single-frame flips >20° (filter via max_frame_jump at conversion stage, not filtered yet); ~10 file-sides show implausible twist (>180°), likely fitting errors, to be dropped in Week 4. Pose format: 3x3 rotation matrices, not axis-angle; wrist = body_pose indices 19/20.
- 2026-11-27 – Registered for MOYO (moyo.is.tue.mpg.de). No download yet — kept as a backup candidate if OpenCap + Fit3D together still leave gaps (e.g. extreme ranges of motion).
