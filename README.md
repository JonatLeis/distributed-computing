# MPI, NCCL & Distributed Collective Computing — Reference Implementations

**A note on authorship and tooling.** The core functionality in this repository is written by me. The ideas and techniques come from my university coursework and from my own curiosity and independent research. I used AI only for the final step before publishing: the README and the code comments were written with AI assistance, and the repository was cleaned up and prepared for release under my review and correction. The substance is mine, and AI helped me present it clearly.

This repository covers my experiments on the inter-GPU and inter-node communication stack: point-to-point latency characterisation, collective algorithm analysis, ring-AllReduce from scratch, NCCL collective benchmarks, and compute/communication overlap. For each topic I include C sourcecode (CUDA runtime + NCCL where applicable), measured bandwidth and latency results from the HAWAII HPC cluster @ Heidelberg University, and verification against MPI/NCCL reference implementations. Since my goal is to experiment with communication techniques relevant to AI training, each module contains a "Connection to LLM training" section that ties the low-level measurements to possible training system decisions (DDP gradient bucketing, FSDP sharding, pipeline-parallel activation latency, NCCL algorithm selection).

---

## Connection to the GPU Computing repo

Current AI training is infeasible without the help of GPUs, thus I worked in parallel on a companion repo that covers GPU programming and performance analysis. The two repos are complementary:

- **Module 06 (parallel reduction)** in the companion [CUDA repo](https://github.com/JonatLeis/gpu-performance-engineering) implements the intra-block reduce that feeds into an AllReduce — the `reduction_volta_Kernel` using `atomicAdd` is the on-GPU analogue of the accumulation step in ReduceScatter.
- **Module 07 (N-body + CUDA streams)** demonstrates the dual-stream async pattern reused here in `05_compute_communication_overlap` for NCCL/GEMM overlap.

---

## Why these six modules — the motivation behind this repo

Split a model across GPUs and **communication becomes the hidden tax on every training step**. A 7B-parameter model emits tens of gigabytes of gradients that must be summed across all data-parallel ranks after *every* backward pass; tensor- and pipeline-parallel shards trade activations *inside* every layer. Understood and overlapped, that traffic is nearly free — ignored, it leaves million-euro accelerators idling on the network, the single most expensive failure mode in pretraining. These modules walk the communication stack bottom-up, each answering one question relevant to the design of a distributed training system:

- **01 · Point-to-point** — *What does one message cost?* Here are two values very telling: latency α and inverse-bandwidth β. The measured gap is exactly what decides where tensor-parallelism may live. α ≈ 0.3 µs intra-node vs ≈ 49 µs inter-node (this cluster's GbE).
- **02 · MPI collectives** — *How do collectives impact training performance?* For example AllReduce is used for DDP gradient sync, ReduceScatter + AllGather for the two halves of FSDP. All seven collectives benchmarked across message size and rank count.
- **03 · Ring-AllReduce from scratch** — *How does a bandwidth-optimal algorithm actually work?* Manually implemented ReduceScatter + AllGather, verified element-wise against `MPI_Allreduce` — the core primitive of data parallelism.
- **04 · NCCL collectives** — *What does the real library deliver, and what caps it?* The measured 1.1 GB/s busbw on 4× A30 sits ~400× below a typical H100 NVSwitch node — and the module traces *why*: two of four ring hops fall back to PCIe on a 2×2 NVLink topology.
- **05 · Compute/communication overlap** — *How to hide communication behind compute* The most interesting part of this project: a measured 1.00–1.15× (vs a theoretical 2×) is explained by NCCL's reduction kernels fighting SGEMM for the same SMs — and the analysis names the exact hardware feature that unlocks the real 1.5–1.9× in production. This is the mechanism behind DDP gradient bucketing and FSDP prefetch.
- **06 · Algorithm analysis** — *Why does NCCL switch algorithms at all?* An α-β fit to a hand-rolled tree vs ring broadcast — candidly flagging that the measured crossover is a rank-0 timing artefact and stating the corrected expectation. The point is *why* NCCL keeps a topology-probed algorithm table.

The motivation behind this project is to gain additional insight and hands on experience into the communication stack. It's not just about *measuring* numbers but equally important to *explain* them. Sometimes a theory fails and it was a interesting journey to figure out the hardware detail that breaks the theory. 

---

## Still to do:
- [ ] Profile NCCL kernels for module 04 and 05 to prove and visualize the SM contention hypothesis (Has to be done as soon as i have access to the HAWAII cluster again since my current access is very limited since im not a student anymore)

---

## Nice to have:
- [ ] Add a module on NCCL's topology probing and algorithm selection
---

## Navigate by Topic

### Point-to-point communication

| Technique | Source | What to look at |
|-----------|--------|-----------------|
| Ping-pong latency (α) | [`01_mpi_point_to_point/src/ping_pong.c`](01_mpi_point_to_point/src/ping_pong.c) | `pingpong()` — half-RTT averaged over 100 iterations; α ≈ 0.3 µs intra-node (shared mem), ≈ 49 µs inter-node (GbE) |
| Unidirectional bandwidth | [`01_mpi_point_to_point/src/bandwidth.c`](01_mpi_point_to_point/src/bandwidth.c) | `measure_unidirectional()` — intra-node peaks at 13.5 GB/s; inter-node saturates at ~0.12 GB/s (GbE) |
| Bidirectional bandwidth | same | `measure_bidirectional()` — `MPI_Isend`+`MPI_Irecv` in flight simultaneously; confirms full-duplex link |

### MPI collectives

| Technique | Source | What to look at |
|-----------|--------|-----------------|
| Bcast, Reduce, Allreduce | [`02_mpi_collectives/src/collectives_bench.c`](02_mpi_collectives/src/collectives_bench.c) | `run_bench()` — latency (µs) and algbw (GB/s) per collective and message size |
| Scatter, Gather, Allgather | same | same harness; note Allgather approaches link peak at large messages |
| Reduce_scatter | same | `bench_reduce_scatter()` — the Phase 1 primitive of ring-AllReduce |

### Ring-AllReduce (manual implementation)

| Technique | Source | What to look at |
|-----------|--------|-----------------|
| ReduceScatter phase | [`03_ring_allreduce/src/ring_allreduce.c`](03_ring_allreduce/src/ring_allreduce.c) | First loop (`step < size - 1`): send/recv via `MPI_Sendrecv`, accumulate in place |
| AllGather phase | same | Second loop: forward reduced chunk around the ring |
| Bus bandwidth vs MPI_Allreduce | same | `busbw_GBs()` — measures ring busbw and compares against MPI library |

### NCCL collective benchmarks

| Technique | Source | What to look at |
|-----------|--------|-----------------|
| AllReduce busbw | [`04_nccl_collectives/src/nccl_bench.c`](04_nccl_collectives/src/nccl_bench.c) | `bench_allreduce()` — busbw factor = 2(N-1)/N; approaches NVLink peak for large messages |
| AllGather, ReduceScatter | same | `bench_allgather()`, `bench_reduce_scatter()` — factor = (N-1)/N |
| Broadcast | same | `bench_broadcast()` — root-only sender; BW scales as 1/N |
| algbw vs busbw | same | `printf(...)` output — always compare busbw to hardware peak, not algbw |

### Compute / communication overlap

| Technique | Source | What to look at |
|-----------|--------|-----------------|
| CUDA stream separation | [`05_compute_communication_overlap/src/overlap_bench.c`](05_compute_communication_overlap/src/overlap_bench.c) | `compute_stream` vs `nccl_stream` — both launched before first `cudaStreamSynchronize` |
| Serial vs overlap timing | same | `serial_ms`, `overlap_ms`, `speedup` columns — measured 1.00–1.15× on A30 (2×2 NVLink); ~1.5–1.9× on full-mesh NVLink |

### Collective algorithm analysis

| Technique | Source | What to look at |
|-----------|--------|-----------------|
| Binomial-tree broadcast | [`06_collective_algorithms/src/tree_broadcast.c`](06_collective_algorithms/src/tree_broadcast.c) | `binom_bcast()` — log₂(P) serial steps; fastest for small messages |
| Ring broadcast | [`06_collective_algorithms/src/ring_broadcast.c`](06_collective_algorithms/src/ring_broadcast.c) | `ring_bcast()` — (P-1) serial steps; bandwidth-equivalent to tree |
| α-β model fit | same → `print_alphabeta_model()` | Estimates α from zero-byte latency, β from large-message slope; prints model vs measured |
| Crossover analysis | same → `main()` | Outputs `bytes, ring_lat_us, tree_lat_us, faster` — shows tree wins at all sizes for naive ring |

---

## Skills at a Glance

| Area | Techniques |
|------|-----------|
| **Point-to-point** | Latency characterisation, bandwidth sweep, non-blocking Isend/Irecv |
| **MPI collectives** | Bcast, Reduce, Allreduce, Scatter, Gather, Allgather, Reduce_scatter |
| **Ring-AllReduce** | Two-phase (ReduceScatter + AllGather), busbw accounting, correctness verification |
| **NCCL** | AllReduce, AllGather, ReduceScatter, Broadcast; algbw vs busbw; communicator design |
| **Overlap** | CUDA dual-stream, cuBLAS + NCCL concurrency, DDP gradient bucketing mechanism |
| **Algorithm analysis** | α-β model, binomial-tree vs ring, NCCL algorithm selection |
| **Measurement** | `MPI_Wtime()` (MPI), `cudaEventRecord` (CUDA/NCCL), warmup, CSV output |

---

## Module Index

| # | Topic | Key Result |
|---|-------|-----------|
| [01](01_mpi_point_to_point/README.md) | MPI point-to-point latency & bandwidth | α ≈ 0.3 µs intra-node (shared mem) / 49 µs inter-node (GbE); intra-node BW peak ≈ 13.5 GB/s uni |
| [02](02_mpi_collectives/README.md) | MPI collective benchmarks | P=4 across 2 nodes (GbE): Allreduce 8 MB → 0.07 GB/s, network-bound; symmetric vs root-centric collectives split by rank-0 timing (see note) |
| [03](03_ring_allreduce/README.md) | Ring-AllReduce from scratch | P=4: ring ≈ 55–66% of MPI busbw; P=8 large tensors: ring 2–3× faster than MPI_Allreduce |
| [04](04_nccl_collectives/README.md) | NCCL collective benchmarks | 4× A30 (2×2 NVLink): AllReduce busbw ≈ 1.1 GB/s — bottleneck is the 2 PCIe hops in the 4-GPU ring, not NCCL_P2P_DISABLE (verified vs module 05) |
| [05](05_compute_communication_overlap/README.md) | Compute/communication overlap | 1.00–1.15× measured on A30 (2×2 NVLink, ReduceScatter competes with SGEMM for SMs); ~1.5–1.9× expected on full-mesh NVLink — DDP gradient bucketing mechanism |
| [06](06_collective_algorithms/README.md) | Tree vs ring algorithm analysis | Naive ring vs binomial tree; α-β model predicts tree wins for P>2 — the measured "ring wins" is a rank-0 single-hop timing artefact (documented in-module) |

---

## Repository Structure

```
.
├── 01_mpi_point_to_point/
│   └── src/   ping_pong.c   bandwidth.c
├── 02_mpi_collectives/
│   └── src/   collectives_bench.c
├── 03_ring_allreduce/
│   └── src/   ring_allreduce.c          (ReduceScatter + AllGather + verification)
├── 04_nccl_collectives/
│   └── src/   nccl_bench.c              (AllReduce, AllGather, ReduceScatter, Broadcast — SLURM-bootstrapped, no MPI)
├── 05_compute_communication_overlap/
│   └── src/   overlap_bench.c           (cuBLAS GEMM + NCCL on separate CUDA streams — SLURM-bootstrapped, no MPI)
└── 06_collective_algorithms/
    └── src/   tree_broadcast.c           (binomial tree)
               ring_broadcast.c           (ring + crossover + α-β model)
```

Each module contains a `Makefile` and `README.md` with algorithm description, kernel/function table, and measured results.

---

## Hardware & Build

- **Cluster**: HPC Cluster at the Hardware and Artificial Intelligence (HAWAII) Lab @ Heidelberg University. CPU partition `octane` for modules 01–03, 06; GPU partition `rivulet` (4× A30) for modules 04, 05.
- **MPI** (modules 01–03, 06): OpenMPI ≥ 4.0 — `mpicc -O2`
- **CUDA / NCCL** (modules 04, 05): CUDA ≥ 11.0, NCCL ≥ 2.x — `gcc -O2` linking against `libcudart` and `libnccl`; no `nvcc` and no MPI required (rank/nranks come from `SLURM_PROCID`/`SLURM_NTASKS`, `ncclUniqueId` is shared via a `/tmp` file)
- **Timing**: `MPI_Wtime()` for MPI benchmarks; `cudaEventRecord` for CUDA/NCCL
- **Warmup**: 5 iterations discarded before every timing loop; ≥ 20–50 timed iterations averaged
- **Output**: CSV, one data point per line, suitable for direct plotting

### Measurement & topology notes

Read these before interpreting the numbers — they explain apparent inconsistencies between modules:

- **Inter-node fabric is GbE** (~0.12 GB/s, α ≈ 49 µs), not InfiniBand — established in module 01. All inter-node MPI results (modules 02, 03, 06) are GbE-bound; any "IB" framing would be aspirational, not what this cluster delivers.
- **Multi-rank MPI runs use `mpirun --map-by node` across a 2-node allocation**, so even small process counts (P=4) span both nodes — every collective crosses GbE. (Module 03 already states this; modules 02 and 06 now match.)
- **The MPI collective/broadcast micro-benchmarks (modules 02, 06) time rank 0 only**, with a barrier *before* but not *after* the timing loop. For root-centric collectives (Bcast/Scatter/Gather) and the hand-rolled ring broadcast, rank 0 can return before the operation completes — so those latencies **underreport** true completion time and the corresponding algbw is **overstated**. Symmetric collectives (Allreduce/Allgather/Reduce_scatter) and the module-03 ring-AllReduce (which verifies its result against `MPI_Allreduce`) are accurate. Per-run rank-to-node placement was not captured in committed logs.
- **GPU results (modules 04, 05)** use `cudaEventRecord` on the device and are not subject to the rank-0 caveat.

### Quick start (local / interactive node)

```bash
module load mpi/open-mpi-4.0.5

# Module 01 — point-to-point:
cd 01_mpi_point_to_point && make && mpirun -np 2 ./ping_pong

# Module 03 — ring-AllReduce:
cd ../03_ring_allreduce && make && mpirun -np 8 ./ring_allreduce

# Modules 04/05 — NCCL (set NCCL_DIR/CUDA_DIR from check_env.sbatch output):
cd ../04_nccl_collectives && make build NCCL_DIR=$NCCL_HOME CUDA_DIR=$CUDA_HOME
srun --ntasks=4 --gpus-per-task=1 ./bin/nccl_bench
```

### Cluster execution (SLURM)

Every module ships a `run.sbatch` (or two scripts for module 01). The recommended workflow:

```bash
# Step 1 — verify MPI, CUDA, and NCCL availability on a compute node:
sbatch check_env.sbatch && watch -n5 squeue -u $USER
cat check_env.out        # read summary and note suggested NCCL_DIR

# Step 2 — build each module on the login node (uses the same OpenMPI module):
module load mpi/open-mpi-4.0.5
for d in 0{1,2,3,6}_*/; do (cd "$d" && make -s); done

# For NCCL modules (04, 05) supply the path from check_env.out:
(cd 04_nccl_collectives && make NCCL_DIR=/path/from/check_env)
(cd 05_compute_communication_overlap && make NCCL_DIR=/path/from/check_env)

# Step 3 — submit each experiment:
sbatch 01_mpi_point_to_point/run_intranode.sbatch
sbatch 01_mpi_point_to_point/run_internode.sbatch
sbatch 02_mpi_collectives/run.sbatch
sbatch 03_ring_allreduce/run.sbatch
sbatch 04_nccl_collectives/run.sbatch        # requires GPUs
sbatch 05_compute_communication_overlap/run.sbatch  # requires GPUs
sbatch 06_collective_algorithms/run.sbatch
```

| Script | Nodes | Tasks/GPUs | Partition | Walltime |
|--------|-------|-----------|-----------|---------|
| `check_env.sbatch` | 1 | 2 tasks + 2 GPUs | octane | 5 min |
| `01/run_intranode.sbatch` | 1 | 2 tasks | octane | 15 min |
| `01/run_internode.sbatch` | 2 | 1 task/node | octane | 15 min |
| `02/run.sbatch` | 2 | 4 tasks/node | octane | 20 min |
| `03/run.sbatch` | 2 | 4 tasks/node | octane | 30 min |
| `04/run.sbatch` | 1 | 4 tasks, 4 GPUs | rivulet | 20 min |
| `05/run.sbatch` | 1 | 4 tasks, 4 GPUs | rivulet | 6 min |
| `06/run.sbatch` | 2 | 8 tasks/node | octane | 30 min |

All results land in `<module>/results/` as CSV files.

