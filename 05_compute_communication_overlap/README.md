# Compute / Communication Overlap

Quantifies the speedup from overlapping NCCL AllReduce with cuBLAS SGEMM on separate CUDA streams — the exact mechanism behind gradient bucketing in PyTorch DDP and FSDP.

---

## Experiment

Two timing modes are measured for each `(GEMM size, AllReduce size, compute_reps)` combination:

| Mode | Description |
|------|-------------|
| Serial | AllReduce then SGEMM, both enqueued on (the same) `compute_stream`, i.e. GPU executes them back-to-back |
| Overlap | AllReduce on `nccl_stream`, SGEMM on `compute_stream`, both executed potentially asynchonously thus potentially overlapped |

`compute_reps` is the number of back-to-back SGEMM calls per AllReduce, simulating DDP gradient bucketing: while one gradient bucket is being communicated, multiple layers of the backward pass continue computing.

---

## Expectation

The naive expectation is that AllReduce and SGEMM use **independent hardware units** and so run concurrently: SGEMM on the streaming multiprocessors (SMs), AllReduce as pure data movement over NVLink/DMA. *If* that held, neither would need what the other uses, and the ideal per-iteration time would collapse from serial to:

```
T_overlap = max(T_compute, T_AllReduce)
speedup   = (T_compute + T_AllReduce) / max(T_compute, T_AllReduce)
```

Speedup is maximised when `T_compute ≈ T_AllReduce`. `compute_reps` is used to sweep/explore the compute-to-communication ratio and potentially show this behavior in speedup.

---

## Results — 4× A30, 2×2 NVLink (HAWAII, csg-rivulet02)

Selected rows from [`results/overlap.csv`](results/overlap.csv):

| GEMM N | AllReduce | compute_reps | serial (ms) | overlap (ms) | speedup |
|--------|-----------|-------------|-------------|-------------|---------|
| 1024   | 4 MB      | 1           | 5.27        | 5.12        | **1.03×** |
| 2048   | 4 MB      | 1           | 7.00        | 6.48        | **1.08×** |
| 4096   | 4 MB      | 1           | 19.18       | 18.59       | **1.03×** |
| 1024   | 4 MB      | 4           | 6.24        | 5.43        | **1.15×** |
| 2048   | 16 MB     | 2           | 24.16       | 22.70       | **1.06×** |
| 4096   | 256 MB    | 4           | 382.05      | 364.44      | **1.05×** |

Observed speedup: **1.00–1.15×** — well below the theoretical ceiling of **2×**.

## Plot

![Overlap speedup by AllReduce size and compute_reps](plots/speedup.png)

---

## Why the Speedup Is So Much Lower Than Expected

The assumption that "AllReduce uses a different hardware unit than SGEMM" breaks down on this hardware.

**NCCL's ring AllReduce is not pure DMA.** The algorithm has two phases: a ReduceScatter (each rank accumulates a shard from its neighbours, requiring a reduction kernel on the SMs) and an AllGather (a copy — but still an SM kernel in NCCL's ring, not a separate copy engine). Both phases occupy SMs and compete with SGEMM for SM resources. On the A30 with a 2×2 NVLink topology only two of the four ring hops use NVLink, the other two have to fall back to PCIe P2P. Thus there is no pure off-SM path for the full AllReduce.

The consequence is visible in two ways:

1. **Compute-dominated case** (`N=4096, AR=4 MB, reps=4`): serial = 61 ms, theoretical overlap = 56 ms (SGEMM dominates), actual overlap time = 60.4 ms. SGEMM saturates the streaming multiprocessors. NCCL's kernel cannot interleave, so nearly zero benefit is gained.

2. **Comms-dominated case** (`N=4096, AR=268 MB, reps=4`): serial = 382 ms, theoretical overlap = 326 ms, actual overlap time = 364 ms. NCCL might normally take 326 ms, but with SGEMM also occupying needed hardware it extends to 364 ms (+38 ms). The overlap still beats serial by 18 ms. Some compute did run concurrently but both operations slowed each other down.

**Hardware where true overlap is achievable:** A100/H100 SXM with a full NVLink mesh and NVSwitch, or nodes with InfiniBand GPUDirect RDMA. NCCL's ring/tree kernels still run on the SMs there too — the difference is that (a) the much higher NVLink bandwidth (≈900 GB/s on H100 vs ≈200 on the A30) lets AllReduce finish in a fraction of the SGEMM time, (b) NVSwitch removes the PCIe-fallback hops, and (c) NCCL can be pinned to a few SM channels (`NCCL_MAX_NCHANNELS`), leaving most of the SM array free for SGEMM. On IB, NVLS/SHARP can additionally offload the reduction into the switch fabric. With these, contention drops far enough that speedups of 1.5–1.9× are realistic for well-matched workloads — not because AllReduce vacates the SMs, but because it needs far fewer of them for far less time.

---

## Connection to LLM training

This experiment directly measures the mechanism behind **gradient bucketing in PyTorch DDP and FSDP**. During the backward pass, gradients for earlier layers are ready before later layers have finished computing. DDP fires the AllReduce on each gradient bucket as soon as it fills, overlapping communication for bucket _k_ with the backward pass through the layers that contribute to bucket _k+1_.

The experiment replaces "layers of the backward pass" with SGEMM (`compute_reps` back-to-back GEMMs per AllReduce), but the principle is identical:

```
Serial:   [AllReduce₁][GEMM₁][GEMM₂]...[AllReduce₂][GEMM₁][GEMM₂]...
Overlap:  [AllReduce₁]
               [GEMM₁][GEMM₂]...
                                  [AllReduce₂]
                                      [GEMM₁][GEMM₂]...
```

**Why the A30 result (1.00–1.15×) matters for system design:**

- On the A30 with a PCIe-bottlenecked ring, NCCL's ReduceScatter kernel runs on the same SMs as SGEMM — they compete rather than overlap. The measured speedup is almost entirely noise.
- On H100 SXM the same NCCL kernels still run on the SMs, but the ≈900 GB/s NVLink + NVSwitch full mesh let AllReduce complete using only a handful of SM channels for a fraction of the step time. Limiting NCCL to a few channels leaves the bulk of the SM array for SGEMM, so the two effectively overlap and the `(T_compute + T_AR) / max(T_compute, T_AR)` speedup becomes attainable. Sustained high MFU in production DDP/FSDP depends on exactly this compute/communication overlap (among other factors).
- **`bucket_cap_mb` in DDP** controls bucket size — larger buckets increase busbw utilisation (amortise per-call overhead) but delay the AllReduce start; smaller buckets start AllReduce sooner but at lower bandwidth. The measured busbw curve in [module 04](../04_nccl_collectives/README.md) defines the knee: busbw is already flat from ~4 MB upward (it actually peaks near 1 MB), so buckets beyond a few MB give no additional busbw gain on this hardware.
- **FSDP** extends the idea: the AllGather for the next layer's parameters is prefetched onto a separate stream while the current layer's forward pass is computing, achieving similar overlap for the parameter communication axis.

