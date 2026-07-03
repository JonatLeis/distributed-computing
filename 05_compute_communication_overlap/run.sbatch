#!/bin/bash
#SBATCH --job-name=overlap_bench
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:4
#SBATCH -t 0-0:06
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Build first on the login node:
#   cd 05_compute_communication_overlap && make build
#   # if cuBLAS is available: make USE_CUBLAS=1 build
WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR}/05_compute_communication_overlap}"

mkdir -p "$WORKDIR/results"

NRANKS=$SLURM_NTASKS
echo "# overlap_bench  ranks=$NRANKS  node=$(hostname)  $(date)" \
    > "$WORKDIR/results/overlap.csv"

# NCCL_SOCKET_IFNAME=lo pins the bootstrap to loopback for single-node jobs.
# A30 GPUs support NVLink P2P — leave P2P enabled; all GPUs visible to every
# task so cudaSetDevice(rank) in the binary selects the right device.
export NCCL_SOCKET_IFNAME=lo
# Uncomment the next line to see NCCL transport decisions if the job hangs:
# export NCCL_DEBUG=INFO

# No MPI — rank/nranks come from SLURM_PROCID/SLURM_NTASKS;
# ncclUniqueId is shared via /tmp file (see src/overlap_bench.c).
srun --ntasks="$NRANKS" \
    "$WORKDIR/bin/overlap_bench" >> "$WORKDIR/results/overlap.csv"

echo "Done. Results in $WORKDIR/results/"
