"""SMPL -> SKEL with the official SKEL alignment (external/SKEL/skel/alignment/aligner.py).

Used for both SMPL-based models (Fast SAM 3D Body after MHR -> SMPL, and CameraHMR), so
their SKEL angles come from the same conversion. Run in the `fast_sam_3d_body` env:

    python scripts/sam3d/smpl_to_skel.py --model sam3d      # all outputs/sam3d/**.npz
    python scripts/sam3d/smpl_to_skel.py --model camerahmr

For every model output .npz that has `smpl_global_orient`, `smpl_body_pose`,
`smpl_betas`, `smpl_transl` it writes `<same name>_skel.npz` next to it with
  skel_poses (N, 46), skel_betas (N, 10), skel_trans (N, 3)   SKEL parameters (radians)
  skel_joints (N, 24, 3)    SKEL joint centres (same order as HSMR's skel_joints)
  skel_smpl_joints (N, 24, 3)  SMPL-style joints regressed from the SKEL skin (as HSMR)
  frame_idx, pose_names

Changes to the official SkelFitter, all outside the optimisation itself:
  * the SMPL meshes come from the NEUTRAL SMPL model with per-frame shape (both models
    predict neutral SMPL with a shape per frame; SkelFitter assumes one gendered SMPL
    shape per sequence). They are computed up front and passed as `verts`, which
    `_fit_batch` already supports. SKEL's betas are initialised from each frame's
    SMPL betas, as in `_init_params`.
  * SKEL is the MALE model, the same one HSMR uses ("we don't have neutral model").
  * psbody.mesh (only used by the interactive viewer) is replaced by an empty module and
    the viewer is off (DISABLE_VIEWER).
  * the optimisation steps and weights are SKEL's default alignment/config.yaml.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
SKEL_DIR = REPO / "body_models" / "skel"
SMPL_PATH = REPO / "body_models" / "smpl" / "SMPL_NEUTRAL_nochumpy.pkl"
J_SMPL = REPO / "external" / "HSMR" / "data_inputs" / "body_models" / "J_regressor_SMPL_MALE.pkl"

sys.path.insert(0, str(REPO / "external" / "SKEL"))  # the SKEL package (not pip-installed)
os.environ["DISABLE_VIEWER"] = "1"
for _n in ("psbody", "psbody.mesh", "psbody.mesh.sphere"):
    _m = sys.modules.setdefault(_n, types.ModuleType(_n))
sys.modules["psbody.mesh"].Mesh = sys.modules["psbody.mesh"].MeshViewer = sys.modules["psbody.mesh"].MeshViewers = object
sys.modules["psbody.mesh.sphere"].Sphere = object

import smplx  # noqa: E402
from skel.alignment.aligner import SkelFitter  # noqa: E402
from skel.kin_skel import pose_param_names as SKEL_POSE_NAMES  # noqa: E402
from skel.skel_model import SKEL  # noqa: E402
import omegaconf  # noqa: E402


class NeutralSmplSkelFitter(SkelFitter):
    def __init__(self, device="cuda", skel_gender="male"):  # noqa: super().__init__ not called on purpose
        self.smpl = smplx.SMPL(model_path=str(SMPL_PATH)).to(device)
        self.skel = SKEL(skel_gender, model_path=str(SKEL_DIR)).to(device)
        self.gender, self.device, self.num_betas = skel_gender, device, 10
        import skel.config as cg
        fitting_indices = pickle.load(open(cg.fitting_mask_file, "rb"))
        fitting_mask = torch.zeros(6890, dtype=torch.bool, device=device)
        fitting_mask[fitting_indices] = 1
        self.fitting_mask = fitting_mask.reshape(1, -1, 1)
        verts_mask = (self.smpl.lbs_weights[:, [0, 3]] > 0.5).sum(dim=-1) > 0
        self.torso_verts_mask = verts_mask.unsqueeze(0).unsqueeze(-1)
        self.export_meshes = False
        self.cfg = omegaconf.OmegaConf.load(Path(cg.__file__).parent / "alignment" / "config.yaml")
        self.mv = None

    def _init_params(self, betas_smpl, poses_smpl, trans_smpl, skel_data_init=None):
        body = super()._init_params(betas_smpl, poses_smpl, trans_smpl, skel_data_init)
        with torch.no_grad():  # per-frame neutral SMPL meshes (the fitting targets)
            verts = []
            for s in range(0, len(poses_smpl), 512):
                sl = slice(s, s + 512)
                verts.append(self.smpl(betas=body["betas_smpl"][sl], body_pose=body["poses_smpl"][sl, 3:],
                                       global_orient=body["poses_smpl"][sl, :3], transl=body["trans_smpl"][sl]).vertices)
        body["verts"] = torch.cat(verts)
        body["betas_smpl"] = body["betas_smpl"][:1]  # only checked for shape once `verts` is given
        return body


def convert(fitter: NeutralSmplSkelFitter, J_smpl: torch.Tensor, go, bp, betas, transl, batch_size=1000):
    poses = np.concatenate([go, bp], axis=1).astype(np.float32)
    # One run_fit call per batch: inside one call, SkelFitter copies the last fitted frame
    # into the next batch's start values with gradient history attached, and the next
    # batch then fails ("can't optimize a non-leaf Tensor").
    res = {"poses": [], "betas": [], "trans": []}

    def fit(sl: slice):
        """Fit one batch. SKEL's pose losses take the matrix 2-norm of the (frames x DOF) pose
        matrix, i.e. an SVD, which can fail to converge on the GPU for some batches; such a
        batch is split into 6 pieces and retried (down to 50 frames, then left as NaN)."""
        n = sl.stop - sl.start
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # the fitter prints every loss evaluation
                r = fitter.run_fit(transl[sl].astype(np.float32), betas[sl].astype(np.float32), poses[sl],
                                   batch_size=n)
            for k in res:
                res[k].append(r[k])
        except torch.linalg.LinAlgError as e:
            if n <= 50:
                print(f"[skel]   {n} frames left as NaN: {e}", flush=True)
                res["poses"].append(np.full((n, 46), np.nan, np.float32))
                res["betas"].append(betas[sl].astype(np.float32))
                res["trans"].append(np.full((n, 3), np.nan, np.float32))
                return
            step = max(50, -(-n // 6))
            print(f"[skel]   SVD failed on {n} frames, retrying in pieces of {step}", flush=True)
            for a in range(sl.start, sl.stop, step):
                fit(slice(a, min(a + step, sl.stop)))

    for s in range(0, len(poses), batch_size):
        fit(slice(s, min(s + batch_size, len(poses))))
    res = {k: np.concatenate(v) for k, v in res.items()}
    out = {"skel_poses": res["poses"], "skel_betas": res["betas"], "skel_trans": res["trans"]}
    sj, smj = [], []
    bad = ~np.isfinite(res["poses"]).all(1)
    res["poses"][bad], res["trans"][bad] = 0.0, 0.0  # NaN rows: forward zeros, then set NaN below
    with torch.no_grad():
        for s in range(0, len(poses), 512):
            o = fitter.skel(poses=torch.from_numpy(res["poses"][s:s + 512]).to(fitter.device),
                            betas=torch.from_numpy(res["betas"][s:s + 512]).to(fitter.device),
                            trans=torch.from_numpy(res["trans"][s:s + 512]).to(fitter.device), skelmesh=False)
            sj.append(o.joints.cpu().numpy())
            smj.append(torch.einsum("jv,bvc->bjc", J_smpl, o.skin_verts).cpu().numpy())
    out["skel_joints"], out["skel_smpl_joints"] = np.concatenate(sj), np.concatenate(smj)
    for k in ("skel_poses", "skel_trans", "skel_joints", "skel_smpl_joints"):
        out[k][bad] = np.nan
    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["sam3d", "camerahmr"])
    ap.add_argument("--files", nargs="*", type=Path, help="default: every output .npz of the model")
    ap.add_argument("--batch_size", type=int, default=3000, help="frames per LBFGS batch (SKEL's default: 3000)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--wait", action="store_true",
                    help="keep polling for new model outputs until outputs/<model>/DONE exists")
    args = ap.parse_args()
    root = REPO / "outputs" / args.model
    import fcntl
    lock = open(root / "skel.lock", "w")
    try:  # only one alignment process per model
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[skel] another smpl_to_skel.py already works on {args.model}, exiting", flush=True)
        return
    fitter = NeutralSmplSkelFitter("cuda")
    J_smpl = torch.tensor(np.asarray(pickle.load(open(J_SMPL, "rb"))), dtype=torch.float32, device="cuda")
    failed: set[Path] = set()

    def todo():
        # OpenCap first: its evaluation needs the SKEL angles, Fit3D only partly
        fns = [f.resolve() for f in args.files] if args.files else sorted(
            (p for p in root.glob("*/**/*.npz") if not p.stem.endswith("_skel") and ".tmp" not in p.name),
            key=lambda p: (p.relative_to(root).parts[0] != "opencap", str(p)))
        return [f for f in fns if f not in failed
                and (args.overwrite or not f.with_name(f.stem + "_skel.npz").exists())]

    t0 = time.time()
    while True:
        done_flag = (root / "DONE").exists()  # read before listing, so no output is missed
        jobs = todo()
        # The alignment cost hardly depends on the batch size (LBFGS steps on the GPU), and
        # frames are fitted independently (time loss weight 0), so the frames of several
        # videos are fitted together in one batch of about --batch_size frames.
        while jobs:
            group, n = [], 0
            while jobs:
                fn = jobs[0]
                try:
                    p = np.load(fn)
                    if group and n + len(p["frame_idx"]) > args.batch_size:
                        break  # keep each group within one LBFGS batch
                    jobs.pop(0)
                    group.append((fn, {k: p[k] for k in ("smpl_global_orient", "smpl_body_pose", "smpl_betas",
                                                          "smpl_transl", "frame_idx")}))
                    n += len(p["frame_idx"])
                except Exception as e:
                    print(f"[skel] FAILED to read {fn}: {e}", flush=True)
                    failed.add(fn)
                    jobs.pop(0)
            if not group:
                continue
            if args.wait and not done_flag and not jobs and n < 0.9 * args.batch_size:
                break  # wait for more model outputs to fill a whole batch
            t = time.time()
            cat = {k: np.concatenate([d[k] for _, d in group]) for k in group[0][1]}
            try:
                out = convert(fitter, J_smpl, cat["smpl_global_orient"], cat["smpl_body_pose"], cat["smpl_betas"],
                              cat["smpl_transl"], args.batch_size)
            except torch.OutOfMemoryError:  # the 3090 is shared: wait and retry the same group
                print("[skel] CUDA out of memory, retrying in 5 min", flush=True)
                torch.cuda.empty_cache()
                time.sleep(300)
                jobs = [f for f, _ in group] + jobs
                continue
            except Exception as e:
                print(f"[skel] FAILED {[str(f) for f, _ in group]}: {type(e).__name__}: {e}", flush=True)
                failed.update(f for f, _ in group)
                continue
            s0 = 0
            for fn, d in group:
                m = len(d["frame_idx"])
                tmp = fn.with_name(fn.stem + "_skel.tmp.npz")
                np.savez_compressed(tmp, **{k: v[s0:s0 + m] for k, v in out.items()},
                                    frame_idx=d["frame_idx"], pose_names=np.array(SKEL_POSE_NAMES))
                tmp.rename(fn.with_name(fn.stem + "_skel.npz"))
                s0 += m
            print(f"[skel] {len(group)} files, {n} frames in {time.time() - t:.0f}s "
                  f"({(time.time() - t) / n * 1000:.0f} ms/frame), {(time.time() - t0) / 60:.1f} min elapsed; "
                  f"last: {group[-1][0].relative_to(REPO)}", flush=True)
        if not args.wait or done_flag:
            break
        time.sleep(120)
    print(f"[skel] finished, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
