#!/bin/bash
# 5-minute check that JAX sees an A100 on Alpine (do this before any GPU work)
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=gpu_check
#SBATCH --output=/projects/%u/shadow_omics/logs/gpu_check_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate shadow
nvidia-smi
python - <<'EOF'
import time, jax, jax.numpy as jnp
print("JAX devices:", jax.devices())
k = jax.random.PRNGKey(100)
x = jax.random.normal(k, (8000, 8000))
t = time.time(); y = (x @ x).block_until_ready(); print(f"8000x8000 matmul: {time.time()-t:.3f}s (incl. compile)")
t = time.time(); y = (x @ x).block_until_ready(); print(f"8000x8000 matmul: {time.time()-t:.3f}s")
EOF
echo "DONE gpu_check"
