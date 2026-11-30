# Paper Notes: ISB Recommendations on Joint Coordinate Systems (Parts I & II)

**Reference:**
Wu, G., Siegler, S., Allard, P., Kirtley, C., Leardini, A., Rosenbaum, D., Whittle, M.,
D'Lima, D., Cristofolini, L., Witte, H., Schmid, O., Stokes, I. (2002).
*ISB recommendation on definitions of joint coordinate system of various joints for
the reporting of human joint motion — Part I: ankle, hip, and spine.*
Journal of Biomechanics 35(4), 543-548.

Wu, G., van der Helm, F.C.T., Veeger, H.E.J., Makhsous, M., Van Roy, P., Anglin, C.,
Nagels, J., Karduna, A.R., McQuade, K., Wang, X., Werner, F.W., Buchholz, B. (2005).
*ISB recommendation on definitions of joint coordinate systems of various joints for
the reporting of human joint motion — Part II: shoulder, elbow, wrist and hand.*
Journal of Biomechanics 38(5), 981-992.

## Focus questions

**1. How is the thorax frame defined?**

Built from three landmarks: IJ (suprasternal notch), C7 (7th cervical vertebra
spinous process), and the midpoint of PX (xiphoid process) and T8 (8th thoracic
vertebra). Origin = IJ. Yt points upward from the midpoint of (PX, T8) to the
midpoint of (IJ, C7). Zt is perpendicular to the plane through IJ, C7, and the
PX/T8 midpoint, pointing right. Xt is perpendicular to both, pointing forward.
This frame is the proximal reference for the clavicle, scapula, and (for the
thoracohumeral angle) the humerus.

**2. Why does the thoracohumeral angle use the Y-X-Y sequence (plane of elevation, elevation, axial rotation)?**

The normal ISB method (Grood & Suntay floating-axis convention) needs the first
axis (e1, on the proximal segment) and third axis (e3, on the distal segment) to
be independent. For the GH/thoracohumeral joint they end up aligned the same
way, causing a degeneracy (gimbal-lock-like), so the paper explicitly switches
to a true Euler decomposition instead: "this is the one joint that is based on
an Euler rotation sequence... since e1 and e3 start in the same direction, the
standard Grood and Suntay equations cannot be used." The Y-X-Y order gives three
separable, meaningful quantities:
- Plane of elevation (1st Y, thorax-fixed): *direction* the arm is raised (0°=abduction, 90°=forward flexion).
- Elevation (X): *how far* the arm is raised.
- Axial rotation (2nd Y, aligned with the humerus's own long axis): internal/external rotation.
This avoids the ambiguity that "flexion followed by abduction" and "abduction
followed by flexion" give different 3D results, and only this ordering makes the
final axis coincide with the humerus's actual long axis.

**3. How are elbow flexion and pronation defined?**

Two separate joints at (approximately) the same location:
- **Flexion/extension** — from the humeroulnar joint (ulna relative to humerus),
  rotation α around a humerus-fixed axis approximating the real flexion axis.
  Flexion positive, hyperextension negative. Ulna's own axial rotation here is
  "negligible."
- **Pronation/supination** — from the separate radioulnar joint (radius relative
  to ulna), rotation γ around the radius's own long axis (Yr). Pronation
  positive, supination negative. The pro/supination axis is assumed (as a
  simplification) to intersect the flexion/extension axis, though in reality it
  doesn't exactly.

## Summary of the Joint Coordinate System (JCS) method

For any joint: build a local XYZ frame on each of the two adjacent bones, using
fixed bony landmarks. Then define three JCS axes: e1 (fixed to the proximal
segment), e3 (fixed to the distal segment), and e2 (the "floating axis" —
whatever line is perpendicular to both e1 and e3 at that instant, not fixed to
either bone). Report three rotations (α around e1, β around e2, γ around e3)
and, where relevant, three translations. This gives clinically intuitive terms
(flexion, abduction, internal rotation) rather than abstract math angles.

## Relevant joints for this project

| Joint | Proximal / distal segment | Rotations (sequence) |
| --- | --- | --- |
| Lumbar spine | proximal vertebra / distal vertebra | flexion-extension (α), lateral bending (β, floating), axial rotation (γ) |
| Thoracohumeral ("shoulder") | thorax / humerus | plane of elevation (γ1, Y), elevation (β, X), axial rotation (γ2, Y) — **Y-X-Y**, Euler (not floating-axis) |
| GH joint (true shoulder) | scapula / humerus | same Y-X-Y structure, scapula instead of thorax as proximal |
| Elbow (humeroulnar) | humerus / ulna | flexion-extension (α), carrying angle (β, floating, rarely reported), negligible axial rotation (γ) |
| Radioulnar (forearm) | ulna / radius | pro/supination (γ, around radius's long axis) |
| Wrist (global) | radius / 3rd metacarpal | flexion-extension (α), radial/ulnar deviation (β, floating) |

## Why this matters for the project

- This is the authoritative source for every row of `notes/isb_angle_table.md`:
  which two segments define each angle, which axis each rotation uses, and the
  required rotation order/sequence.
- The thoracohumeral angle (humerus directly vs. thorax, skipping the scapula
  and clavicle) is almost certainly the correct target convention for
  comparing against OpenCap/Fit3D/HSMR/Fast SAM 3D Body output, since none of
  those track the scapula or clavicle separately.
- Confirms what paper 1 (SKEL) already showed: elbow flexion and forearm
  pronation/supination are formally two distinct joints (humeroulnar vs.
  radioulnar), not one combined "elbow" DOF.
- Explains precisely *why* the shoulder needs a special Euler (Y-X-Y) treatment
  instead of the simpler floating-axis method used everywhere else — directly
  relevant background if your report needs to justify the rotation sequence
  choice in the angle table.