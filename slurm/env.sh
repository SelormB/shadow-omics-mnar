# Sourced by every job script. Finds the 'wildfire' conda env without relying on
# 'module load miniforge' (that module is sometimes missing on compute nodes).
ENV_NAME=${ENV_NAME:-wildfire}
ENV_DIR=""
for d in /projects/$USER/software/conda/envs/$ENV_NAME \
         $HOME/.conda/envs/$ENV_NAME /projects/$USER/.conda/envs/$ENV_NAME; do
  [ -x "$d/bin/python" ] && { ENV_DIR=$d; break; }
done
if [ -z "$ENV_DIR" ]; then
  module load miniforge 2>/dev/null || module --ignore_cache load miniforge 2>/dev/null
  if command -v conda >/dev/null; then
    eval "$(conda shell.bash hook)"; conda activate $ENV_NAME
    ENV_DIR=$CONDA_PREFIX
  fi
fi
if [ -z "$ENV_DIR" ] || [ ! -x "$ENV_DIR/bin/python" ]; then
  echo "ERROR: cannot find the $ENV_NAME conda env"; exit 1
fi
export PATH=$ENV_DIR/bin:$PATH
export CONDA_PREFIX=$ENV_DIR
echo "using python: $(command -v python)"
