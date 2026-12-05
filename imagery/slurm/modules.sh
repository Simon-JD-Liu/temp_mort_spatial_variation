# temp_remote: one module set for every job (sourced, not executed).
# torch / torchvision / timm come from Sherlock modules; the venv only adds
# pure-Python / manylinux2014 packages on top (see requirements.lock.txt).
ml purge
ml math devel py-pytorch/2.4.1_py312 py-torchvision/0.19.1_py312 py-timm/1.0.12_py312 \
   py-numpy/1.26.3_py312 py-scikit-learn/1.5.1_py312 py-pandas/2.2.1_py312 py-pyarrow/18.1.0_py312
# Caches AFTER module loading: the modules reset these to $SCRATCH/.pip and
# $SCRATCH/.huggingface, which are outside the project directory.
export PIP_CACHE_DIR="$SCRATCH/temp_remote/cache/pip"
export XDG_CACHE_HOME="$SCRATCH/temp_remote/cache/xdg"
export HF_HOME="$SCRATCH/temp_remote/cache/hf"
export HF_HUB_CACHE="$SCRATCH/temp_remote/cache/hf/hub"
export TORCH_HOME="$SCRATCH/temp_remote/cache/torch"
# Project venv. env_v2 since 2026-12-03 15:45: node sh04-18n31 kept a stale file
# handle for the deleted-and-recreated "$SCRATCH/temp_remote/env" (left untouched).
export TR_ENV="$SCRATCH/temp_remote/env_v2"
