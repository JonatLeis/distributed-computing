#!/bin/bash
#SBATCH --job-name=nccl_bench
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:4
#SBATCH -t 0-0:20
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Build first on the login node: cd 04_nccl_collectives && make build
WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR}/04_nccl_collectives}"

mkdir -p "$WORKDIR/results"

NRANKS=$SLURM_NTASKS
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
echo "# nccl_bench  ranks=$NRANKS  GPUs=$GPU_COUNT  node=$(hostname)  $(date)" \
    > "$WORKDIR/results/nccl_p${NRANKS}.csv"

# Consumer GPUs (GTX/Titan) do not support CUDA P2P — disable it so NCCL falls
# back to the copy-engine path instead of hanging waiting for P2P to time out.
# NCCL_SOCKET_IFNAME=lo pins the bootstrap to loopback for single-node jobs.
export NCCL_P2P_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
# Uncomment the next line to see NCCL transport decisions if the job hangs:
# export NCCL_DEBUG=INFO

# No MPI — rank/nranks come from SLURM_PROCID/SLURM_NTASKS;
# ncclUniqueId is shared via /tmp file (see src/nccl_bench.c).
srun --ntasks="$NRANKS" --gpus-per-task=1 \
    "$WORKDIR/bin/nccl_bench" >> "$WORKDIR/results/nccl_p${NRANKS}.csv"

echo "Done. Results in $WORKDIR/results/"
