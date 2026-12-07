#!/bin/bash
# Slurm job for Hopper (GMU): trains one model on one GPU. SE-Net version: uses train_cifar10_se.py (MODEL=se).
#
# FINAL RECIPE (default): Adam lr 5e-4, weight decay 1e-3, 40k train / 10k val, 182 epochs max,
# lr drops at 91 and 115, batch 128, NO early stopping (all 182 epochs), no clipping.
# CIFAR-100: add DATASET=cifar100 to --export, e.g. --export=ALL,MODEL=cbam,SEED=0,DATASET=cifar100
# Submit (pick model and seed):
#   sbatch --export=ALL,MODEL=baseline,SEED=0 run_train_se.slurm
#   sbatch --export=ALL,MODEL=cbam,SEED=42 run_train_se.slurm
# Other options in --export: OPT, LR, WD, MILESTONES (use _ : 45_91_136), VALSIZE, PATIENCE, STOPON, CLIP, DATASET

#SBATCH --job-name=cifar_train
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1g.10gb:1        # small GPU slice. Override on the command line with --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0-06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

MODEL=${MODEL:-baseline}
EPOCHS=${EPOCHS:-182}
SEED=${SEED:-0}

cd /scratch/$USER/attention-project || exit 1

module load gnu10
module load python
source /scratch/$USER/pytorch-env/bin/activate

nvidia-smi
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

DATASET=${DATASET:-cifar10}   # cifar10 or cifar100
OPT=${OPT:-adam}
CLIP=${CLIP:-0}   # set CLIP=1.0 to cap gradient norm (use it only if a run gives NaN)
LR=${LR:-0.0005}
WD=${WD:-0.001}
MILESTONES=${MILESTONES:-91_115}   # use _ instead of commas, e.g. 45_91_136 (sbatch --export splits on commas)
MILESTONES=${MILESTONES//_/,}
VALSIZE=${VALSIZE:-10000}   # 10000 = 40k/10k split; 0 = train on all 50k
STOPON=${STOPON:-val}       # val or test
PATIENCE=${PATIENCE:-0}   # 0 = no early stopping (train all 182 epochs)
TAG=${TAG:-}      # optional suffix for the results folder

python train_cifar10_se.py --model $MODEL --epochs $EPOCHS --seed $SEED --dataset $DATASET --optimizer $OPT --lr $LR --wd $WD \
    --milestones $MILESTONES --patience $PATIENCE --stop-on $STOPON --val-size $VALSIZE --clip-grad $CLIP \
    --workers 4 --data ./data --out runs/${MODEL}_${OPT}$([ "$DATASET" = cifar10 ] || echo _$DATASET)_seed${SEED}${TAG}
