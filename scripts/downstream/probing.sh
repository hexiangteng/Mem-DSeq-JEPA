#!/bin/bash
#SBATCH --job-name=mem-dseq-probing
#SBATCH --account=aip-lsigal
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00
#SBATCH --mem=40G
#SBATCH --open-mode=append 
#SBATCH --output=mem-dseq-probing-slurm-%j.out
#SBATCH --error=mem-dseq-probing-slurm-%j.err

module load python/3.10.13
# module load gcc arrow/16.1.0
source ~/JEPA/bin/activate


CONFIG_FILE=./configs/classification/probing.yaml  # REPLACE with your config file path

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

srun python -u main.py --config_file "$CONFIG_FILE" --task classification

# torchrun \
#     --nnodes=1 \
#     --nproc-per-node=$GPU_NUM \
#     --node_rank=0 \
#     --master_addr=$ADDR \
#     --master_port=$PORT \
#     main.py --config_file $CONFIG_FILE --task classification