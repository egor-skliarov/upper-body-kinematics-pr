"""Write body_models/smpl/SMPL_NEUTRAL_nochumpy.pkl: the SMPL model without chumpy objects.

chumpy does not import on Python >= 3.11 (inspect.getargspec is gone), so the
fast_sam_3d_body env cannot read the original pickle. Run once in the `camerahmr`
env (Python 3.10), from the repo root:

    python scripts/sam3d/make_smpl_nochumpy.py
"""
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp

SMPL = Path(__file__).resolve().parents[2] / "body_models" / "smpl"
d = pickle.load(open(SMPL / "SMPL_NEUTRAL.pkl", "rb"), encoding="latin1")
out = {k: v if sp.issparse(v) else (np.array(v.r) if hasattr(v, "r") else v) for k, v in d.items()}
pickle.dump(out, open(SMPL / "SMPL_NEUTRAL_nochumpy.pkl", "wb"))
print("saved", SMPL / "SMPL_NEUTRAL_nochumpy.pkl")
