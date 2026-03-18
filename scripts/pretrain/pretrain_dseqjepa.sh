#!/bin/bash
#SBATCH --job-name=mem-dseq-pretrain
#SBATCH --account=aip-lsigal
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00
#SBATCH --mem=80G
#SBATCH --open-mode=append 
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# --- Environment / modules ---
# module purge
module load python/3.10.13
# module load gcc arrow/16.1.0
source ~/JEPA/bin/activate

CONFIG_FILE=./configs/dseqjepa/vitb16_in1k.yaml  # REPLACE with your config file path

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500

echo "MASTER_ADDR=$MASTER_ADDR"
echo "MASTER_PORT=$MASTER_PORT"
echo "SLURM_NODEID=$SLURM_NODEID"
echo "SLURM_NNODES=$SLURM_NNODES"

srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc-per-node=1 \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    main.py --config_file $CONFIG_FILE --task pretrain