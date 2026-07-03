#!/bin/bash
#SBATCH --job-name=collectives
#SBATCH --partition=octane
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH -t 0-0:20
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Build first on the login node: cd 02_mpi_collectives && make
WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR}/02_mpi_collectives}"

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

echo "# collectives P=4  $(date)" > "$WORKDIR/results/collectives_p4.csv"
mpirun -np 4 --map-by node "$WORKDIR/bin/collectives_bench" >> "$WORKDIR/results/collectives_p4.csv"

echo "# collectives P=8  $(date)" > "$WORKDIR/results/collectives_p8.csv"
mpirun -np 8 --map-by node "$WORKDIR/bin/collectives_bench" >> "$WORKDIR/results/collectives_p8.csv"

echo "Done. Results in $WORKDIR/results/"
