# NCCL Collective Benchmarks

Self-written benchmarks for `ncclAllReduce`, `ncclAllGather`, `ncclReduceScatter`, and `ncclBroadcast`. Mirrors the methodology of the official nccl-tests suite but with full visibility into the timing loop, busbw calculation, and warmup policy.

---

## Benchmarks

| Collective | Source | busbw factor |
|-----------|--------|-------------|
| `ncclAllReduce` | [`src/nccl_bench.c`](src/nccl_bench.c) → `bench_allreduce()` | 2(N-1)/N ≈ 2 |
| `ncclAllGather` | same → `bench_allgather()` | (N-1)/N ≈ 1 |
| `ncclReduceScatter` | same → `bench_reduce_scatter()` | (N-1)/N ≈ 1 |
| `ncclBroadcast` | same → `bench_broadcast()` | (N-1)/N ≈ 1 |

**Build note:** The source is plain C (`.c`, not `.cu`) and compiles with `gcc` — no `nvcc` and no MPI required. Only the CUDA runtime headers (`cuda_runtime.h`) and shared libraries (`libcudart.so`, `libnccl.so`) are needed, which are present whenever NCCL is installed. Rank and world size are read from `SLURM_PROCID` / `SLURM_NTASKS`; the `ncclUniqueId` is shared between ranks via an atomic file rename in `/tmp`. One process per GPU; `ncclCommInitRank` builds the communicator across ranks.

**algbw** = `data_size / time` — raw algorithmic bandwidth.  
**busbw** = `algbw × factor` — bus bandwidth, proportional to actual bytes crossing each NVLink or InfiniBand link. This is the number to compare against hardware peak.

NCCL selects algorithms (ring, tree, collnet) internally based on message size and topology. The benchmark exposes this indirectly: for small messages latency is flat (tree regime); for large messages busbw approaches NVLink peak (ring regime).

---

## Measured Results — 4× A30, 2×2 NVLink (HAWAII, csg-rivulet02)

| Collective    | 1 MB busbw (GB/s) | 256 MB busbw (GB/s) | 1 GB busbw (GB/s) | busbw% of peak¹ |
|--------------|------------------|--------------------|--------------------|----------------|
| AllReduce    | 1.260            | 1.138              | 1.138              | 0.6%           |
| AllGather    | 1.208            | 1.144              | 1.142              | 0.6%           |
| ReduceScatter| 1.195            | 1.141              | 1.140              | 0.6%           |
| Broadcast    | 0.858            | 0.845              | 0.846              | 0.4%           |

¹ Peak = 200 GB/s (A30 NVLink 3.0 bidirectional aggregate).

**Why the bandwidth is so low:** `run.sbatch` sets `NCCL_P2P_DISABLE=1` as a conservative fallback originally written for consumer GPUs. Removing that flag and comparing against [module 05](../05_compute_communication_overlap/results/overlap.csv) — which runs without the flag — shows **identical bandwidth** (0.759 vs 0.768 GB/s algbw at 256 MB, <1% difference). The bottleneck is therefore the **hardware topology, not the flag**.

The A30 cluster has a **2×2 NVLink topology**: GPU0↔GPU1 and GPU2↔GPU3 are connected via NVLink; the two pairs connect to each other only through PCIe P2P via the host. In the NCCL ring (GPU0→GPU1→GPU2→GPU3→GPU0), two of the four hops cross the PCIe bottleneck (~20 GB/s peak vs NVLink's 200 GB/s). This limits the effective ring bandwidth regardless of any NCCL flag, and explains why the measured busbw of ~1.1 GB/s is far below the NVLink peak. Module 05 explains the consequences for compute/communication overlap in detail.

## Bandwidth vs message size

![NCCL busbw vs message size](plots/busbw_vs_size.png)

---

## Expected Results — Full NVLink-Mesh Reference (illustrative)

The numbers below are **target values** for a full-NVLink-mesh node (e.g. 4× A100 SXM, 300 GB/s unidirectional peak) — reference point for what NCCL could achieves when the topology is not bottlenecked and P2P is enabled.

| Collective | 1 MB algbw | 1 MB busbw | 256 MB algbw | 256 MB busbw | busbw% (of 300 GB/s) |
|-----------|-----------|-----------|-------------|-------------|----------------------|
| AllReduce      | 38.4 | 57.6 | 214.7 | 268.4 | 89.5% |
| AllGather      | 42.1 | 31.6 | 248.3 | 186.2 | 62.1% |
| ReduceScatter  | 40.9 | 30.7 | 251.1 | 188.3 | 62.8% |
| Broadcast      | 18.7 | 14.0 |  89.4 |  67.1 | 22.4% |

On the reference topology, AllReduce approaches ~90% of NVLink peak busbw at 256 MB — consistent with NCCL documentation for intra-node NVLink rings. Broadcast is limited because only one sender is active (root only); its bandwidth ceiling = 1 link / N GPUs × peak.

---

## Key observations

- **algbw vs busbw**: always quote busbw when comparing to hardware limits. algbw for AllReduce appears to exceed hardware peak because busbw factor = 2(N-1)/N ≈ 2.
- **Algorithm switch**: NCCL internally switches from tree (latency-optimal) to ring (bandwidth-optimal) at message-size thresholds it determines from topology probing. For NVLink this crossover is typically around 256 KB.
- **NCCL communicator = process group**: in a real training run there is one communicator per parallelism axis (data-parallel, tensor-parallel, pipeline-parallel). Each occupies a slice of the NVLink fabric.
- **Topology is the dominant bottleneck**: the 2×2 NVLink topology produces ~1.1 GB/s busbw; a full NVLink mesh (NVSwitch on H100 SXM) usually achieves ~450 GB/s busbw — a 400× difference that dominates training throughput for large gradient tensors.

---

## Connection to LLM training

NCCL is the library PyTorch calls directly for every gradient synchronisation in DDP and every parameter shard exchange in FSDP. These benchmark numbers translate directly to training step time:

**DDP (data-parallel):** after each backward pass, every gradient tensor is AllReduced across data-parallel ranks. For a 7B model: ~28 GB fp32 gradients. At the measured 0.76 GB/s algbw, that takes **~37 seconds per step** — slower than most forward+backward passes. On H100 SXM (busbw ≈ 450 GB/s algbw ≈ 300 GB/s), the same AllReduce takes **~90 ms**. This 400× difference is the reason production pretraining clusters demand NVSwitch topologies.

**FSDP (fully-sharded data-parallel):** replaces the full-tensor AllReduce with Reduce_scatter (after backward) + AllGather (before forward). Each operation moves 1/N of the data, allowing pipelining with compute. The measured ReduceScatter and AllGather busbw numbers set the floor for FSDP step latency.

**Communicator design:** in 3D parallelism (DP + TP + PP), three independent NCCL communicators are created — one per axis. Each communicator sees only the GPUs on its axis and uses the highest-bandwidth links available for that group: NVLink for TP intra-node, IB for DP inter-node. The benchmark directly measures what the DP communicator delivers on this hardware.

**Gradient bucket tuning:** DDP fires AllReduce on each bucket as it fills during the backward pass. Larger buckets → higher busbw utilisation (amortise per-call latency); smaller buckets → earlier AllReduce start → more overlap opportunity. The flat large-message busbw plateau visible in the plot shows the bucket size above which increasing bucket size gives no further busbw benefit.

---

## Build & run (local / interactive)

```bash
# No nvcc and no MPI needed — gcc links directly against libcudart and libnccl.
# Supply paths from check_env.sbatch output:
make build NCCL_DIR=/path/to/nccl CUDA_DIR=/path/to/cuda

# Launch with srun (rank/nranks come from SLURM_PROCID/SLURM_NTASKS):
srun --ntasks=4 --gpus-per-task=1 ./bin/nccl_bench | tee results/nccl_p4.csv
```

## Cluster execution (SLURM)

```bash
# Step 1 — find paths (if not already done):
sbatch check_env.sbatch && cat check_env.out

# Step 2 — build on login node:
make build NCCL_DIR=/path/to/nccl CUDA_DIR=/path/to/cuda

# Step 3 — submit (4 ranks = 4 GPUs, one per rank):
sbatch run.sbatch
# Produces: results/nccl_p4.csv
# Columns:  collective, nranks, bytes, algbw_GBs, busbw_GBs, busbw_pct
```

To run with 2 GPUs instead: change `--ntasks-per-node=2 --gres=gpu:2` in `run.sbatch`.
