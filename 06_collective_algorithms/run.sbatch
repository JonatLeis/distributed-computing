#!/bin/bash
#SBATCH --job-name=coll_algo
#SBATCH --partition=octane
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=2
#SBATCH -t 0-0:30
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Build first on the login node: cd 06_collective_algorithms && make
WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR}/06_collective_algorithms}"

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

echo "# coll_algo P=4  $(date)" > "$WORKDIR/results/crossover_p4.csv"
mpirun -np 4  --map-by node "$WORKDIR/bin/ring_broadcast" >> "$WORKDIR/results/crossover_p4.csv"

echo "# coll_algo P=8  $(date)" > "$WORKDIR/results/crossover_p8.csv"
mpirun -np 8  --map-by node "$WORKDIR/bin/ring_broadcast" >> "$WORKDIR/results/crossover_p8.csv"

echo "# coll_algo P=16  $(date)" > "$WORKDIR/results/crossover_p16.csv"
mpirun -np 16 --map-by node "$WORKDIR/bin/ring_broadcast" >> "$WORKDIR/results/crossover_p16.csv"

echo "Done. Results in $WORKDIR/results/"
echo "α-β model estimates are in the .err file"
