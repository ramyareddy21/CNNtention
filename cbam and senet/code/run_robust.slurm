#!/bin/bash
# Robustness test (noise + FGSM + PGD) on finished runs. Edit the --runs patterns below if needed.
# Submit: sbatch run_robust.slurm
#SBATCH --job-name=robust
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-01:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

cd /scratch/$USER/attention-project || exit 1
module load gnu10
module load python
source /scratch/$USER/pytorch-env/bin/activate

python robustness.py --data ./data --out robustness \
    --runs "runs/baseline_sgd_seed*" "runs/cbam_adam_seed*_auth" "runs/se_adam_seed*_auth"
