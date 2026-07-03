#!/bin/bash
#SBATCH --job-name=check_env
#SBATCH --partition=octane
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH -t 0-0:05
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Diagnostic script — checks MPI, CUDA runtime, CUDA headers, and NCCL.
# Does NOT build or run any benchmark.
#
# Submit from the Distributed_Computing/ directory:
#   sbatch check_env.sbatch
# Then inspect:
#   cat check_env.out

SEP="------------------------------------------------------------"
pass() { echo "[OK]  $*"; }
warn() { echo "[!!]  $*"; }
fail() { echo "[ERR] $*"; }

echo "$SEP"
echo "Environment diagnostic — $(date)"
echo "Node: $(hostname)   SLURM job: $SLURM_JOB_ID"
echo "$SEP"

# ── 1. MPI ──────────────────────────────────────────────────────────────────
echo ""
echo "=== MPI ==="

MPI_MOD_LOADED=""

if command -v mpirun &>/dev/null; then
    pass "mpirun already in PATH (no module load needed)"
else
    for mod in mpi/open-mpi-4.0.5 mpi/open-mpi-4.1.6 mpi/open-mpi-4.0.3 \
               mpi/openmpi openmpi/4.1 openmpi/4.0 openmpi mpi; do
        module load "$mod" 2>/dev/null
        if command -v mpirun &>/dev/null; then
            MPI_MOD_LOADED="$mod"
            pass "MPI module loaded: $mod"
            break
        fi
    done

    if [ -z "$MPI_MOD_LOADED" ]; then
        # Last resort: grep module avail for anything with mpi in the name
        found=$(module avail 2>&1 | grep -io '\S*mpi\S*' | grep -iv '^\-\-\|^$' | head -1)
        if [ -n "$found" ]; then
            module load "$found" 2>/dev/null
            if command -v mpirun &>/dev/null; then
                MPI_MOD_LOADED="$found"
                pass "MPI module loaded (auto-detected): $found"
            fi
        fi
    fi

    if [ -z "$MPI_MOD_LOADED" ]; then
        fail "No MPI module found. Available modules containing 'mpi':"
        module avail 2>&1 | grep -i mpi | sed 's/^/      /' || echo "      (none)"
    fi
fi

if command -v mpicc &>/dev/null; then
    pass "mpicc: $(which mpicc)"
    mpicc --version 2>&1 | head -1 | sed 's/^/      /'
else
    fail "mpicc not in PATH"
fi

if command -v mpirun &>/dev/null; then
    pass "mpirun: $(which mpirun)"
else
    fail "mpirun not in PATH"
fi

# Quick MPI sanity: compile and run
TMP=$(mktemp -d)
cat > "$TMP/hello.c" << 'EOF'
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank == 0) printf("MPI OK: %d ranks\n", size);
    MPI_Finalize();
    return 0;
}
EOF
if mpicc -O0 -o "$TMP/hello" "$TMP/hello.c" 2>/dev/null; then
    OUT=$(mpirun -np 2 "$TMP/hello" 2>/dev/null)
    [ $? -eq 0 ] && pass "MPI compile + mpirun -np 2: $OUT" || fail "mpirun -np 2 failed"
else
    fail "mpicc compilation failed"
fi
rm -rf "$TMP"

# ── 2. CUDA toolkit (nvcc + headers) ────────────────────────────────────────
echo ""
echo "=== CUDA Toolkit (compiler + headers) ==="

if command -v nvcc &>/dev/null; then
    pass "nvcc: $(which nvcc)"
    nvcc --version 2>&1 | grep "release" | sed 's/^/      /'
    HAVE_NVCC=1
else
    warn "nvcc not in PATH (toolkit not installed — this is OK, see fix below)"
    HAVE_NVCC=0
fi

# Search for cuda_runtime.h — needed to compile C files that call CUDA API
CUDA_H=$(find /usr /opt /sw /software /cluster /usr/local 2>/dev/null \
         -name "cuda_runtime.h" -not -path "*/proc/*" 2>/dev/null | head -3)
if [ -n "$CUDA_H" ]; then
    pass "cuda_runtime.h found:"
    echo "$CUDA_H" | while read p; do echo "      $p"; done
    CUDA_INCLUDE_DIR=$(dirname "$(echo "$CUDA_H" | head -1)")
else
    warn "cuda_runtime.h not found by filesystem search"
    # It might be reachable via the CUDA_HOME env var set by another module
    for var in CUDA_HOME CUDA_ROOT CUDA_PATH; do
        if [ -n "${!var}" ] && [ -f "${!var}/include/cuda_runtime.h" ]; then
            pass "cuda_runtime.h via \$$var: ${!var}/include/cuda_runtime.h"
            CUDA_INCLUDE_DIR="${!var}/include"
        fi
    done
fi

# Check cublas_v2.h (needed only for overlap_bench, optional)
CUBLAS_H=$(find /usr /opt /sw /software /cluster /usr/local 2>/dev/null \
           -name "cublas_v2.h" -not -path "*/proc/*" 2>/dev/null | head -1)
if [ -n "$CUBLAS_H" ]; then
    pass "cublas_v2.h found: $CUBLAS_H"
    HAVE_CUBLAS_H=1
else
    warn "cublas_v2.h not found — overlap_bench will use cudaMemcpy as compute proxy"
    HAVE_CUBLAS_H=0
fi

# ── 3. CUDA runtime libraries (needed even without nvcc) ────────────────────
echo ""
echo "=== CUDA Runtime Libraries ==="

if command -v nvidia-smi &>/dev/null; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    pass "nvidia-smi: $GPU_COUNT GPU(s) visible"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null \
        | sed 's/^/      GPU /'
else
    fail "nvidia-smi not found — no GPUs or driver not loaded"
fi

CUDART_SO=$(find /usr /opt /sw /software /cluster /usr/local 2>/dev/null \
            -name "libcudart.so*" -not -path "*/proc/*" 2>/dev/null | head -3)
if [ -n "$CUDART_SO" ]; then
    pass "libcudart.so found:"
    echo "$CUDART_SO" | head -3 | sed 's/^/      /'
    CUDA_LIB_DIR=$(dirname "$(echo "$CUDART_SO" | head -1)")
else
    fail "libcudart.so not found — CUDA runtime libraries missing"
fi

CUBLAS_SO=$(find /usr /opt /sw /software /cluster /usr/local 2>/dev/null \
            -name "libcublas.so*" -not -path "*/proc/*" 2>/dev/null | head -1)
if [ -n "$CUBLAS_SO" ]; then
    pass "libcublas.so found: $CUBLAS_SO"
else
    warn "libcublas.so not found — overlap_bench will use cudaMemcpy compute proxy"
fi

# ── 4. NCCL ─────────────────────────────────────────────────────────────────
echo ""
echo "=== NCCL ==="

for var in NCCL_HOME NCCL_ROOT NCCL_DIR; do
    [ -n "${!var}" ] && pass "\$$var = ${!var}"
done

NCCL_H=$(find /usr /opt /sw /software /cluster /usr/local 2>/dev/null \
         -name "nccl.h" -not -path "*/proc/*" 2>/dev/null | head -3)
if [ -n "$NCCL_H" ]; then
    pass "nccl.h found:"
    echo "$NCCL_H" | while read p; do
        echo "      $p"
        grep -m1 "NCCL_MAJOR\|NCCL_VERSION_CODE" "$p" 2>/dev/null | sed 's/^/        /'
    done
    NCCL_INCLUDE_DIR=$(dirname "$(echo "$NCCL_H" | head -1)")
else
    fail "nccl.h not found"
fi

NCCL_SO=$(find /usr /opt /sw /software /cluster /usr/local 2>/dev/null \
          -name "libnccl.so*" -not -path "*/proc/*" 2>/dev/null | head -3)
if [ -n "$NCCL_SO" ]; then
    pass "libnccl.so found:"
    echo "$NCCL_SO" | head -3 | sed 's/^/      /'
    NCCL_LIB_DIR=$(dirname "$(echo "$NCCL_SO" | head -1)")
else
    fail "libnccl.so not found"
fi

# Module list check
echo ""
echo "  Modules containing 'nccl' or 'cuda':"
module avail 2>&1 | grep -i -E "nccl|cuda" | head -20 | sed 's/^/    /' || echo "    (none)"

# ── 5. Compile test: mpicc + CUDA headers + NCCL ────────────────────────────
echo ""
echo "=== Compile test: mpicc + CUDA + NCCL ==="

if [ -n "$CUDA_INCLUDE_DIR" ] && [ -n "$NCCL_H" ]; then
    TMP2=$(mktemp -d)
    cat > "$TMP2/test_nccl.c" << 'EOF'
#include <mpi.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (rank == 0) printf("Compile test OK — GPU 0: %s\n", prop.name);
    MPI_Finalize();
    return 0;
}
EOF
    NCCL_LIBDIR=$(dirname "$NCCL_SO")
    CUDA_LIBDIR="$CUDA_LIB_DIR"
    COMPILE_CMD="mpicc -O0 -I$CUDA_INCLUDE_DIR -I$NCCL_INCLUDE_DIR \
        -L$CUDA_LIBDIR -lcudart -L$NCCL_LIBDIR -lnccl \
        -Wl,-rpath,$CUDA_LIBDIR -Wl,-rpath,$NCCL_LIBDIR \
        -o $TMP2/test_nccl $TMP2/test_nccl.c"
    if eval "$COMPILE_CMD" 2>/dev/null; then
        RUN_OUT=$(mpirun -np 1 "$TMP2/test_nccl" 2>/dev/null)
        [ $? -eq 0 ] && pass "mpicc + CUDA + NCCL compile and run: $RUN_OUT" \
                      || warn "compile OK but runtime failed (rpath issue?)"
    else
        warn "compile test failed — check header paths manually"
        echo "  Tried: mpicc -I$CUDA_INCLUDE_DIR -I$NCCL_INCLUDE_DIR ..."
    fi
    rm -rf "$TMP2"
else
    warn "skipping compile test (missing CUDA headers or NCCL headers)"
fi

# ── 6. Summary + build commands ─────────────────────────────────────────────
echo ""
echo "$SEP"
echo "Summary"
echo "$SEP"

[ $HAVE_NVCC -eq 1 ] && pass "nvcc available" || warn "nvcc NOT available — use mpicc path (see below)"
[ -n "$CUDA_H"   ] && pass "CUDA headers found: $CUDA_INCLUDE_DIR" \
                     || fail "CUDA headers NOT found — check if there is a cuda-devel module"
[ -n "$CUDART_SO" ] && pass "libcudart.so found: $CUDA_LIB_DIR" \
                      || fail "libcudart.so NOT found"
[ -n "$NCCL_H"   ] && pass "NCCL headers found: $NCCL_INCLUDE_DIR" || fail "NCCL headers NOT found"
[ -n "$NCCL_SO"  ] && pass "libnccl.so  found: $NCCL_LIB_DIR"     || fail "libnccl.so  NOT found"

echo ""
echo "Build commands for modules 04 and 05 (no nvcc required):"
if [ -n "$CUDA_INCLUDE_DIR" ] && [ -n "$CUDA_LIB_DIR" ] && [ -n "$NCCL_INCLUDE_DIR" ]; then
    NCCL_PREFIX=$(dirname "$NCCL_INCLUDE_DIR")
    CUDA_PREFIX=$(dirname "$CUDA_INCLUDE_DIR")
    echo ""
    echo "  cd 04_nccl_collectives"
    echo "  make NCCL_DIR=$NCCL_PREFIX CUDA_DIR=$CUDA_PREFIX"
    echo ""
    echo "  cd 05_compute_communication_overlap"
    if [ $HAVE_CUBLAS_H -eq 1 ]; then
        echo "  make NCCL_DIR=$NCCL_PREFIX CUDA_DIR=$CUDA_PREFIX USE_CUBLAS=1"
    else
        echo "  make NCCL_DIR=$NCCL_PREFIX CUDA_DIR=$CUDA_PREFIX"
        echo "  (cuBLAS not found — overlap_bench uses cudaMemcpy as compute proxy)"
    fi
fi
echo "$SEP"
