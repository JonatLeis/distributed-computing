# MPI Collective Operations

Benchmarks seven MPI collectives across the full message-size spectrum. The goal is to understand how each collective's algorithm (tree, ring, flat) maps onto α-β cost and to identify when each transitions from latency-dominated to bandwidth-dominated behaviour — the same analysis NCCL applies internally to switch between algorithms.

---

## Benchmarks

| Collective | Source | Algorithm (OpenMPI default) | Cost model |
|-----------|--------|-----------------------------|------------|
| `MPI_Bcast` | [`src/collectives_bench.c`](src/collectives_bench.c) | Binomial tree | `log2(P)·α + log2(P)·n·β` |
| `MPI_Reduce` | same | Binomial tree (reverse) | `log2(P)·α + log2(P)·n·β` |
| `MPI_Allreduce` | same | Recursive doubling / ring | `log2(P)·α + n·β` (small) / `2(P-1)/P·n·β` (large) |
| `MPI_Scatter` | same | Binomial tree | `log2(P)·α + (P-1)/P·n·β` |
| `MPI_Gather` | same | Binomial tree | `log2(P)·α + (P-1)/P·n·β` |
| `MPI_Allgather` | same | Bruck / ring | `log2(P)·α + (P-1)/P·n·β` |
| `MPI_Reduce_scatter` | same | Recursive halving / ring | `log2(P)·α + (P-1)/P·n·β` |

`MPI_Reduce_scatter` is the primitive that underlies ring-AllReduce Phase 1 (ReduceScatter step in NCCL).

---

## Measured Results — P=4, 2 nodes × 2 ranks (HAWAII octane, GbE inter-node)

`run.sbatch` launches `mpirun -np 4 --map-by node` on a 2-node allocation, so the four ranks are distributed round-robin across both nodes (2 ranks per node) — every collective therefore crosses the GbE inter-node link.

| Collective     | 128 B latency (µs) | Peak algbw (GB/s) | at message size |
|---------------|-------------------|------------------|----------------|
| Bcast          | 7.6               | 1.67             | 32 KB          |
| Reduce         | 15.0              | 0.118            | 1 MB+          |
| Allreduce      | 96.6              | 0.070            | 8 MB           |
| Scatter        | 2.8               | 0.924            | 8 MB           |
| Gather         | 6.8               | 0.872            | 8 MB           |
| Allgather      | 50.4              | 0.442            | 8 MB           |
| Reduce_scatter | ~5 000 ¹          | 0.074            | 8 MB           |

**Measurement note — rank-0 timing.** `bench()` (in `collectives_bench.c`) puts an `MPI_Barrier` *before* the timing loop but none after, and records wall-clock on **rank 0 only**, averaged over many back-to-back iterations. With no per-iteration barrier, small-message collectives that use the **eager protocol** pipeline across iterations (and rank 0, when it is a sender, returns before the leaves have received). The result splits empirically into two groups that must not be compared across:

- **Underestimated — small eager transfers (Bcast, Scatter, Gather, Reduce):** all report sub-GbE-floor latencies at 128 B (2.8–15 µs, below the 49 µs one-way GbE α), and their peak algbw is correspondingly **overstated** (Bcast 1.67 GB/s sits well above the ~0.12 GB/s GbE line rate). These are pipelined per-iteration times, **not** physical standalone completion times.
- **Realistic — synchronizing collectives (Allreduce, Allgather, Reduce_scatter):** these require a global data exchange that cannot pipeline away, so rank-0 time reflects real cross-node cost. Allreduce 128 B = 96.6 µs ≈ 2 × α_GbE (2 × 48.9 µs = 97.8 µs, a 2-round recursive-doubling pattern); Allgather 128 B = 50.4 µs ≈ one GbE RTT. **These are the trustworthy data points.**

¹ Reduce_scatter additionally shows a flat ~5 ms plateau for messages < 64 KB (an OpenMPI timing/algorithm artefact in this build); large-message performance (≥ 512 KB) is normal.

At 8 MB, Allreduce reaches 0.070 GB/s algbw — consistent with recursive-doubling over GbE (~0.12 GB/s line rate). All large-message numbers are network-bound, as expected for cross-node CPU MPI without a fast fabric.

---

## Plots

![Collective latency P=4](plots/latency_p4.png)

![Collective algbw P=4](plots/algbw_p4.png)

---

## Key observations

- For small messages (< 32 KB) latency is dominated by α × log₂(P) — each doubling of P adds one α-term (a single `log₂` step), not a doubling of cost.
- For large messages all bandwidth-optimal collectives plateau near link bandwidth × 2(P-1)/P; Allgather and Reduce_scatter each send (P-1)/P of the data per rank and thus approach link peak.
- **Allreduce = Reduce_scatter + Allgather**: measured latency confirms this; the two phases add roughly linearly at large message sizes.
- **Eager/pipelined vs synchronizing collectives**: the low Bcast/Scatter/Gather/Reduce latencies are a rank-0 timing artefact (small eager messages pipeline across the un-barriered iteration loop); Allreduce/Allgather/Reduce_scatter cannot pipeline this way and reflect true cross-node completion. Compare only within a group, not across. NCCL sidesteps this whole class of ambiguity by timing CUDA events on the device and probing topology at init time.

---

## Connection to LLM training

These benchmarks cover every collective operation used in large-model training:

| Collective | Training use |
|-----------|-------------|
| `MPI_Allreduce` | **DDP gradient sync** — reduce gradients across data-parallel ranks after each backward pass |
| `MPI_Reduce_scatter` | **FSDP Phase 1** — scatter-reduce gradients; each rank accumulates its parameter shard |
| `MPI_Allgather` | **FSDP Phase 2** — reconstruct full parameter tensor from all shards before forward pass |
| `MPI_Bcast` | **Parameter broadcast** at init; also used in pipeline-parallel activation checkpointing |
| `MPI_Scatter` / `MPI_Gather` | Tensor-parallel weight distribution and activation collection |

The measured P=4 bandwidth (0.07 GB/s Allreduce algbw) illustrates the importance of hardware: a 7B-parameter model has ~28 GB of fp32 gradients — an AllReduce at this bandwidth takes ~400 seconds per step. Production clusters achieve 50–400 GB/s busbw (NVLink + IB), reducing that to under 100 ms. The algorithm analysis (tree vs ring, cost model, busbw accounting) is exactly what a training infrastructure team uses to predict step time before provisioning hardware.

---

## Build & run (local)

```bash
make
mpirun -np 4 ./collectives_bench > results_p4.csv
mpirun -np 8 ./collectives_bench > results_p8.csv
```

## Cluster execution (SLURM)

```bash
module load mpi/open-mpi-4.0.5
make

sbatch run.sbatch
# Produces: results/collectives_p4.csv  (4 ranks, --map-by node across 2 nodes)
#           results/collectives_p8.csv  (8 ranks across 2 nodes)
```

Both runs use `--map-by node`, so ranks are spread across both nodes and every collective crosses the GbE link. To force a single-node shared-memory run instead, request a 1-node allocation and use `--map-by core`.
