#!/bin/bash
#SBATCH --job-name=p2p_inter
#SBATCH --partition=octane
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH -t 0-0:15
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Build first on the login node: cd 01_mpi_point_to_point && make
WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR}/01_mpi_point_to_point}"

load_mpi() {
    command -v mpirun &>/dev/null && return 0
    for mod in mpi/open-mpi-4.0.5 mpi/open-mpi-4.1.6 mpi/openmpi \
               openmpi/4.1 openmpi/4.0 openmpi mpi; do
        module load "$mod" 2>/dev/null
        command -v mpirun &>/dev/null && { echo "Loaded MPI module: $mod"; return 0; }
    done
    local found
    found=$(module avail 2>&1 | grep -io '\S*mpi\S*' | grep -iv '^\-\-\|^$' | head -1)
    [ -n "$found" ] && module load "$found" 2>/dev/null && \
        command -v mpirun &>/dev/null && { echo "Loaded MPI module: $found"; return 0; }
    echo "ERROR: no MPI module found." >&2; exit 1
}

load_mpi

mkdir -p "$WORKDIR/results"

NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ',')

echo "# inter-node ping-pong  nodes=$NODES  $(date)" > "$WORKDIR/results/pingpong_inter.csv"
mpirun -np 2 "$WORKDIR/bin/ping_pong" >> "$WORKDIR/results/pingpong_inter.csv"

echo "# inter-node bandwidth  nodes=$NODES  $(date)" > "$WORKDIR/results/bandwidth_inter.csv"
mpirun -np 2 "$WORKDIR/bin/bandwidth" >> "$WORKDIR/results/bandwidth_inter.csv"

echo "Done. Results in $WORKDIR/results/"
