# Data (draft)

<!-- Task 6a. First draft 14 Dec 2026. Numbers come from notebooks/check_opencap_upperbody.ipynb,
notebooks/check_fit3d_upperbody.ipynb, scripts/filtering.py and results/hsmr/. Check them before submission. -->

I evaluate on two public datasets that record people with marker-based motion capture and synchronised RGB video. OpenCap is the main dataset: its reference angles come from biomechanical inverse kinematics, but its model has no wrist. Fit3D is an additional dataset: it adds dedicated arm exercises and the wrist, but provides only 3D joint positions.

## OpenCap (main dataset)

The OpenCap validation dataset [8] contains 10 subjects, each with 16 trials of 2–8 s: drop jumps (symmetric and asymmetric), sit-to-stand, squats and walking, 160 trials in total. Each trial is filmed by 5 synchronised video cameras and recorded with marker-based motion capture. The reference joint angles are the OpenSim inverse-kinematics (IK) results shipped with the dataset (`.mot` files, 100 Hz, in degrees), computed from the marker data with a scaled musculoskeletal model. OpenCap is therefore the only one of my datasets whose reference angles are true biomechanical joint angles, and it is my main reference for joint-angle errors.

The OpenSim model defines shoulder flexion, adduction and rotation, elbow flexion, forearm pronation/supination and three lumbar angles, but no wrist joint. Although none of the tasks is an arm exercise, the arms move a lot: across trials without IK artifacts, the median range of motion is about 55° for shoulder flexion and 35° for elbow flexion, mostly from the arm swing before a jump. Forearm pronation/supination barely moves (median range 10–12°).

## Fit3D (additional dataset)

Fit3D [9] contains fitness exercises by 13 subjects, recorded with a Vicon motion-capture system of 12 cameras synchronised with 4 RGB cameras. I use the 8 subjects whose ground truth is available to me (s05–s12), each performing 47 exercises (376 sequences, 3D joint positions at 50 Hz). As reference I use the 3D positions of 25 skeleton joints (`joints3d_25`) and compute the ISB angles geometrically from them with the same functions I apply to the models' joints (`scripts/isb_angles.py`). I do not use the SMPL-X fits that Fit3D also provides, because they are the output of another body model rather than measurements, and comparing against them would mix in that model's joint conventions.

Fit3D adds what OpenCap lacks: deliberate arm movements and the wrist. The median robust range of motion (5th to 95th percentile) is about 79° for shoulder elevation, 52° for elbow flexion and 22° for wrist bending, with more than 20° of motion in 40, 42 and 27 of the 47 exercises respectively. Because its angles come from joint positions rather than IK, I treat Fit3D's joint angles as secondary evidence. Its main role is the evaluation of 3D joint positions (MPJPE, PA-MPJPE) and of the wrist, which OpenCap cannot provide.

## Preprocessing

- **Trial filtering (OpenCap).** I exclude a trial when any upper-body reference angle changes faster than 2000°/s between two consecutive frames (20° per frame at 100 Hz). Such jumps are faster than any real joint movement and indicate IK-solver artifacts, typically shoulder flips during the overhead arm swing. The rule depends only on the reference data, not on any model's output. It removes 31 of 160 trials, all of them drop jumps (13 of 30 symmetric and 18 of 30 asymmetric).
- **Joint order (Fit3D).** Fit3D's 25-joint skeleton does not follow the Human3.6M order: joints 1–3 are the left leg and 4–6 the right leg, and the hand points aligned with the forearm are joints 22 (left) and 24 (right). I verified this geometrically and use this mapping throughout.
- **Time alignment (OpenCap).** OpenCap's IK time stamps share the video's clock, so video frame k is compared with the IK sample at t = k / fps. For the drop jumps, IK is only available for part of each video, and frames outside it are skipped. A residual offset of up to ±0.5 s is estimated per video by matching knee and hip angles (median +0.02 s).
- **Subjects evaluated so far.** Because of server disk space, the current results use one test subject per dataset (OpenCap subject2, Fit3D s05). The ground truth for all subjects is prepared, and the remaining subjects will be added later.

## Joint-angle coverage

| ISB angle | OpenCap (IK) | Fit3D (from positions) |
| --- | --- | --- |
| Trunk flexion / lateral bending / axial rotation | yes (lumbar angles) | yes |
| Shoulder elevation and plane of elevation | yes | yes |
| Shoulder axial rotation | yes, small range | unreliable from positions |
| Elbow flexion | yes | yes |
| Forearm pronation/supination | yes, small range (~15°) | no (not measurable from positions) |
| Wrist flexion | no (no wrist in the model) | yes |

## Limitations

- Shoulder internal/external rotation has a small range in both datasets (about 16–30°), so errors in this angle are measured on little motion.
- Forearm pronation/supination can only be evaluated on OpenCap, where it hardly moves, and the wrist only on Fit3D, where the reference is not IK-based.
- OpenCap's tasks are lower-body movements, so its arm motion is incidental (balance and arm swing), not controlled.

## References (to merge into the report's reference list)

- [8] Uhlrich et al., OpenCap: Human movement dynamics from smartphone videos, PLoS Computational Biology, 2023.
- [9] Fieraru et al., AIFit: Automatic 3D Human-Interpretable Feedback Models for Fitness Training, CVPR 2021.
