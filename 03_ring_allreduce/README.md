# Ring-AllReduce from Scratch

Manual implementation of the bandwidth-optimal ring-AllReduce algorithm using raw MPI point-to-point calls, benchmarked against `MPI_Allreduce`. This is the same algorithm NCCL uses internally for large gradient tensors in data-parallel training.

---

## Implementation

| Function | Source | What it does |
|----------|--------|--------------|
| `ring_allreduce()` | [`src/ring_allreduce.c`](src/ring_allreduce.c) | ReduceScatter + AllGather over a logical ring |
| Phase 1: ReduceScatter | same, `step < size - 1` | Each rank sends `chunk[rank-step]` rightward and accumulates incoming chunk |
| Phase 2: AllGather | same, second loop | Each rank forwards its fully-reduced chunk around the ring |
| Verification | `verify()` | Element-wise float comparison against `MPI_Allreduce` reference |

---

## Algorithm

**ReduceScatter phase** (N-1 steps):

Each rank maintains a buffer split into N chunks. In step `s`, rank `r` sends `chunk[(r-s) mod N]` to rank `(r+1) mod N` and receives from `(r-1) mod N`, adding the received values into the appropriate slot. After N-1 steps, rank `r` holds the fully reduced `chunk[r]`.

**AllGather phase** (N-1 steps):

Each rank now forwards its reduced chunk rightward. After N-1 steps every rank holds all N reduced chunks.

**Total data sent per rank:** 2 × (N-1)/N × S ≈ 2S for large N.

**Bus bandwidth** = algbw × 2(N-1)/N — the factor accounts for each byte crossing the link twice (once reduced, once gathered).

---

## Measured Results — HAWAII cluster (csg-octane01/02, GbE inter-node)

### P=4 (2 nodes × 2 ranks, GbE inter-node)

| Tensor size | Ring busbw (GB/s) | MPI busbw (GB/s) | Ring / MPI |
|------------|------------------|-----------------|------------|
| 4 KB       | 0.011            | 0.017           | 65.7%      |
| 1 MB       | 0.055            | 0.084           | 65.6%      |
| 4 MB       | 0.057            | 0.091           | 62.7%      |
| 256 MB     | 0.058            | 0.106           | 54.6%      |

At P=4, the manual ring runs at 55–66% of MPI_Allreduce busbw. OpenMPI's optimised collective can take advantage of topology-aware routing; the naive ring uses only sequential MPI_Sendrecv calls with a fixed ring order.

### P=8 (2 nodes × 4 ranks, GbE inter-node)

| Tensor size | Ring busbw (GB/s) | MPI busbw (GB/s) | Ring / MPI |
|------------|------------------|-----------------|------------|
| 64 KB      | 0.008            | 0.014           | 59%        |
| 256 KB     | 0.028            | 0.008           | **348%**   |
| 4 MB       | 0.029            | 0.010           | 276%       |
| 64 MB      | 0.029            | 0.012           | 237%       |

At P=8, the ring outperforms MPI_Allreduce by 2–3× for large tensors (≥ 256 KB). OpenMPI's MPI_Allreduce at P=8 cross-node likely falls back to a tree-based algorithm that serialises through a bottleneck; the ring spreads traffic uniformly around the ring. Note the absolute busbw is still low (~0.029 GB/s, well under the ~0.12 GB/s GbE line rate) — the win is *relative* to MPI_Allreduce's even poorer cross-node behaviour at P=8, not an approach to peak bandwidth.

---

## Plot

![Ring-AllReduce busbw vs tensor size](plots/busbw_vs_size.png)

---

## Connection to LLM training

In data-parallel training (DDP, FSDP), gradients are all-reduced across GPUs after each backward pass. For a model with billions of parameters the gradient buffer is hundreds of MB — squarely in the bandwidth-dominated regime where ring-AllReduce achieves near-100% link utilisation. Understanding the algorithm at this level explains why NCCL gradient synchronisation does not bottleneck more than it does, and where it will bottleneck when scaling to thousands of GPUs (each extra ring hop adds one latency term α per step).

---

## Build & run

```bash
make
mpirun -np 4  ./ring_allreduce | tee results_p4.csv
mpirun -np 8  ./ring_allreduce | tee results_p8.csv
mpirun -np 16 ./ring_allreduce | tee results_p16.csv
```

Verification output goes to stderr; CSV benchmark to stdout.

## Cluster execution (SLURM)

```bash
module load mpi/open-mpi-4.0.5
make

sbatch run.sbatch
# Produces: results/ring_p4.csv   (4 ranks across 2 nodes)
#           results/ring_p8.csv   (8 ranks across 2 nodes)
# Verification pass/fail lines appear in the .err log
```

The script runs P=4 and P=8 in sequence. To also run P=16, request `--nodes=2 --ntasks-per-node=8` and add a third `mpirun -np 16` invocation.
