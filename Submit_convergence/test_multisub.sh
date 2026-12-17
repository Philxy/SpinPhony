#!/bin/sh
#SBATCH -A naiss2026-1-49-gpu
#SBATCH -J test_multisub
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -o Outputs/bare_multisub/logs/test_%j.out
#SBATCH -e Outputs/bare_multisub/logs/test_%j.err

# GPU self-test of the multi-sublattice bare vertices (python/test_bare_multisublattice.py, CrI3 by default): umklapp phase of the magnon eigenvectors,
# band-resolved vertex and relativistic pair amplitude against numpy references, invariance under reciprocal-lattice shifts, one-band identity.
#     mkdir -p Outputs/bare_multisub/logs && sbatch Submit_convergence/test_multisub.sh [MATERIAL]

MAT=${1:-CrI3}
module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load CUDA/12.9.1
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
source venv/bin/activate
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
NUMBA_ENABLE_CUDASIM=0 python python/test_bare_multisublattice.py --config config.toml --material $MAT
