"""MHR -> SMPL with Meta's official conversion tool (external/MHR/tools/mhr_smpl_conversion).

The tool's MHR -> SMPL path is a pure-PyTorch fit of SMPL to the MHR mesh (barycentric
mapping of the MHR vertices onto the SMPL topology, then Adam + Levenberg-Marquardt on
the vertex error). It only needs the MHR mesh topology (faces, vertex count), but the
modules import PyMomentum and `mhr.mhr.MHR` at the top for the other direction
(SMPL -> MHR). PyMomentum needs Python >= 3.12, while the `fast_sam_3d_body` env is
3.11, so this module registers empty stand-ins for those imports and hands the tool a
small object with the MHR LOD-1 faces from SAM 3D Body itself. The fitting code is
used unchanged.

    conv = MHR2SMPL(faces=estimator.faces, smpl_path=..., device="cuda")
    params, joints, err = conv(sam3d_outputs_list)   # one dict per frame (one person)
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "external" / "MHR" / "tools" / "mhr_smpl_conversion"
# chumpy-free copy of SMPL_NEUTRAL.pkl (chumpy does not import on Python 3.11), made by
# scripts/sam3d/make_smpl_nochumpy.py
SMPL_PATH = REPO / "body_models" / "smpl" / "SMPL_NEUTRAL_nochumpy.pkl"


class _Stub(types.ModuleType):
    """Module whose every attribute is a placeholder (only used in type hints at import)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub(f"{self.__name__}.{name}")


def _stub_imports():
    """Stand-ins for `pymomentum.*` and `mhr.mhr` (only the SMPL -> MHR direction uses them)."""
    for name in ("pymomentum", "pymomentum.solver", "pymomentum.geometry",
                 "pymomentum.torch", "pymomentum.torch.character"):
        sys.modules.setdefault(name, _Stub(name))
    for name in ("solver", "geometry", "torch"):
        setattr(sys.modules["pymomentum"], name, sys.modules[f"pymomentum.{name}"])
    sys.modules["pymomentum.torch"].character = sys.modules["pymomentum.torch.character"]
    if "mhr.mhr" not in sys.modules:
        mhr = sys.modules.setdefault("mhr", types.ModuleType("mhr"))
        mod = types.ModuleType("mhr.mhr")
        mod.MHR = object
        mhr.mhr = mod
        sys.modules["mhr.mhr"] = mod
    if str(TOOL) not in sys.path:
        sys.path.insert(0, str(TOOL))


class _MHRTopology:
    """What Conversion needs from the MHR model on the MHR -> SMPL path."""

    def __init__(self, faces: np.ndarray, n_verts: int = 18439):
        mesh = types.SimpleNamespace(faces=np.asarray(faces, dtype=np.int64),
                                     vertices=np.zeros((n_verts, 3), np.float32))
        self.character = types.SimpleNamespace(mesh=mesh)

    def to(self, _device):
        return self


class MHR2SMPL:
    def __init__(self, faces: np.ndarray, smpl_path: Path = SMPL_PATH, device: str = "cuda",
                 fast_fitting: bool = True, batch_size: int = 256):
        _stub_imports()
        import smplx
        from conversion import Conversion  # noqa: E402 (official tool)

        self.smpl = smplx.SMPL(model_path=str(smpl_path)).to(device)
        self.conv = Conversion(mhr_model=_MHRTopology(faces), smpl_model=self.smpl,
                               method="pytorch", batch_size=batch_size)
        self.fast, self.device = fast_fitting, device

    def __call__(self, outputs: list[dict]):
        """outputs: SAM 3D Body dicts (pred_vertices, pred_cam_t), one per frame.

        Returns SMPL params (global_orient 3, body_pose 69, betas 10, transl 3), the 24 SMPL
        joints (N, 24, 3) in SAM 3D Body's camera frame (metres, x right, y down, z forward),
        and the per-frame fitting error (as returned by the tool).
        """
        res = self.conv.convert_sam3d_output_to_smpl(
            outputs, return_smpl_parameters=True, return_fitting_errors=True,
            fast_fitting=self.fast)
        p = {k: v.detach().float().to(self.device) for k, v in res.result_parameters.items()}
        with torch.no_grad():
            o = self.smpl(**{k: p[k] for k in ("global_orient", "body_pose", "betas", "transl") if k in p})
        joints = o.joints[:, :24].cpu().numpy()
        params = {k: v.cpu().numpy() for k, v in p.items()}
        return params, joints, np.asarray(res.result_errors)
