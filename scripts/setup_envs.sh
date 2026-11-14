#!/usr/bin/env bash
# Create the model-specific conda envs (hsmr, sam3d) used to run the upstream models.
# The project env (ubk-pr) is created separately: conda env create -f environment.yml
#
# Usage (from the repo root):  bash scripts/setup_envs.sh [hsmr] [sam3d]
# Without arguments both envs are created. An existing env with the same name is left untouched.
#
# Rule for these envs: torch comes from PyPI (as the upstream install guides do) and NO conda
# numeric packages are added on top, so only one OpenMP runtime ends up in each env.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
CONDA_BASE="$(conda info --base)"
DETECTRON2="git+https://github.com/facebookresearch/detectron2.git@a1ce2f9"  # commit pinned by sam-3d-body
MOGE="git+https://github.com/microsoft/MoGe.git@925b8ed"  # MoGe 2.0.0; 3.x needs triton (no macOS build)
D2_DEPS=(fvcore "iopath>=0.1.7,<0.1.10" pycocotools cloudpickle black tensorboard)  # detectron2 runtime deps
targets=("$@"); [ ${#targets[@]} -eq 0 ] && targets=(hsmr sam3d)

# Run the envs one after another (not in parallel): concurrent submodule updates collide on git locks.
git -C "$REPO" submodule update --init --recursive

make_env() {  # name python_version
  if conda env list | awk '{print $1}' | grep -qx "$1"; then
    echo ">> env '$1' already exists, skipping creation"; return 1
  fi
  conda create -n "$1" -c conda-forge "python=$2" pip -y
}

pip_in() { "$CONDA_BASE/envs/$1/bin/python" -m pip "${@:2}"; }

install_detectron2() {  # CPU build from source; needs torch already installed
  CC=clang CXX=clang++ ARCHFLAGS="-arch $(uname -m)" \
    pip_in "$1" install "$DETECTRON2" --no-build-isolation --no-deps
}

setup_hsmr() {  # follows external/HSMR/docs/SETUP.md (tested upstream with Python 3.10)
  make_env hsmr 3.10 || return 0
  cd "$REPO/external/HSMR"
  pip_in hsmr install -r requirements.txt
  install_detectron2 hsmr
  pip_in hsmr install "${D2_DEPS[@]}"
  pip_in hsmr install "git+https://github.com/mattloper/chumpy" --no-build-isolation
  pip_in hsmr install -e .
  pip_in hsmr install -e thirdparty/SKEL
  # SKEL pins moderngl-window==2.4.6, which needs numpy<2; opencv>=4.11 needs numpy>=2
  pip_in hsmr install "numpy<2" "opencv-python<4.11"
  pip_in hsmr check
  pip_in hsmr list --format=freeze > "$REPO/envs/hsmr.freeze.txt"
}

setup_sam3d() {  # follows external/sam-3d-body/INSTALL.md (Python 3.11)
  make_env sam3d 3.11 || return 0
  pip_in sam3d install torch torchvision
  # Upstream list, minus "chump" (a typo in INSTALL.md; unrelated PyPI package, never imported)
  pip_in sam3d install pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill \
    pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils webdataset \
    networkx==3.2.1 roma joblib seaborn wandb appdirs appnope ffmpeg cython jsonlines pytest \
    xtcocotools loguru optree fvcore black pycocotools tensorboard huggingface_hub braceexpand
  install_detectron2 sam3d
  pip_in sam3d install "${D2_DEPS[@]}"
  pip_in sam3d install "$MOGE"  # FOV estimator used by demo.py (moge.model.v2)
  pip_in sam3d check
  pip_in sam3d list --format=freeze > "$REPO/envs/sam3d.freeze.txt"
}

mkdir -p "$REPO/envs"
for t in "${targets[@]}"; do
  case "$t" in
    hsmr)  setup_hsmr ;;
    sam3d) setup_sam3d ;;
    *) echo "unknown env: $t" >&2; exit 1 ;;
  esac
done
echo ">> done: ${targets[*]}"
