# MPI Point-to-Point: Latency & Bandwidth

Measures raw communication performance between two MPI processes across the full message-size spectrum (1 B – 1 GB). These numbers establish the baseline that every collective algorithm operates against and directly determine where the latency-dominated and bandwidth-dominated regimes begin.

---

## Benchmarks

| Program | Source | What to look at |
|---------|--------|-----------------|
| Ping-pong latency | [`src/ping_pong.c`](src/ping_pong.c) | `pingpong()` — half round-trip time; measures α (latency floor) |
| Unidirectional bandwidth | [`src/bandwidth.c`](src/bandwidth.c) | `measure_unidirectional()` — approaches link peak for large messages |
| Bidirectional bandwidth | [`src/bandwidth.c`](src/bandwidth.c) | `measure_bidirectional()` — `MPI_Isend`/`MPI_Irecv` in parallel; saturates full-duplex link |

---

## Measured Results 

**Hardware:** intra-node = shared-memory MPI transport (no network); inter-node = GbE (~1 Gb/s).

### Latency (ping_pong)

| Message size | Intra-node latency | Inter-node latency (GbE) |
|-------------|-------------------|--------------------------|
| 1 B         | 0.46 µs           | 48.9 µs                  |
| 64 B        | 0.33 µs           | 49.1 µs                  |
| 1 KB        | 0.63 µs           | 92.8 µs                  |
| 64 KB       | 9.9 µs            | 958 µs                   |
| 1 MB        | 123 µs            | 9 286 µs                 |
| 64 MB       | 17 056 µs         | 565 980 µs               |

α floor: intra-node ≈ **0.3 µs** (shared memory); inter-node ≈ **49 µs** (GbE).

### Bandwidth (bandwidth)

| Message size | Intra uni (GB/s) | Intra bi (GB/s) | Inter uni (GB/s) | Inter bi (GB/s) |
|-------------|-----------------|-----------------|-----------------|-----------------|
| 64 KB       | 9.6             | 20.9            | 0.09            | 0.09            |
| 1 MB        | 13.1            | 25.8            | 0.12            | 0.12            |
| 4 MB        | **13.5** (peak) | —               | 0.12            | 0.12            |
| 64 MB+      | 4.3             | 8.1             | 0.12            | 0.12            |

Intra-node peaks at ~13.5 GB/s unidirectional around 4 MB; larger messages fall to ~4.3 GB/s (NUMA/LLC boundary). Inter-node plateaus at ~0.12 GB/s ≈ 1 GbE line rate.

---

![Latency vs message size](plots/latency_vs_size.png)

![Bandwidth vs message size](plots/bandwidth_vs_size.png)

---

## Key observations

- **α ≈ 0.3 µs intra-node** (shared memory); **≈ 49 µs inter-node** (GbE). The two-order-of-magnitude gap explains why intra-node collectives outperform inter-node by far for small messages.
- **Bidirectional ≈ 2× unidirectional** for intra-node confirms full-duplex link utilisation. At large messages, intra-node bi peaks at ~25.8 GB/s.
- The crossover from α-dominated to β-dominated is at `n ≈ α / β`. Intra-node: α≈0.3µs, β≈0.074 ns/B → crossover ≈ 4 KB. Inter-node: α≈49µs, β≈8.3 ns/B → crossover ≈ 6 KB. (The inter-node estimate uses the asymptotic large-message β; GbE's per-byte cost is higher for small messages, so the measured latency inflection actually sits closer to ~1 KB.)
- **Bandwidth cliff at 4→16 MB**: intra-node uni drops from 13.5 GB/s to 4.3 GB/s. The message leaves the L3 cache (~4-8 MB on the octane Xeon) and bandwidth falls to DRAM speed (~50 GB/s DRAM ÷ 2 copies ÷ NUMA overhead ≈ 4-5 GB/s), consistent with the measured plateau.

---

## Connection to LLM training

α and β from this benchmark are the two inputs to the α-β cost model used to predict AllReduce latency in DDP and AllGather/ReduceScatter latency in FSDP:

```
T_allreduce ≈ 2·log₂(P)·α  +  2·(P-1)/P·n·β   (recursive-doubling)
T_ring      ≈ 2·(P-1)·α    +  2·(P-1)/P·n·β   (ring, bandwidth-optimal)
```

**Why these numbers matter for hardware selection:**
- **Intra-node α ≈ 0.3 µs (CPU shared memory) vs inter-node α ≈ 49 µs (GbE)**: the intra-node floor measured here is CPU shared memory, but GPU NVLink sits in a similar sub-µs α range. Tensor-parallel and pipeline-parallel ops communicate activations and KV-cache tensors every forward/backward step — keeping TP and PP on the same node (NVLink, α ≈ 0.3–1 µs) eliminates the inter-node penalty. Production clusters pair NVLink intra-node with InfiniBand/RoCE inter-node (α ≈ 1–3 µs), roughly 20× better than the GbE measured here.
- **DRAM BW cliff**: *without* GPUDirect RDMA, gradient buffers are staged through host memory on the way to the NIC, and the LLC→DRAM transition visible here caps how fast the CPU side can feed it. Production stacks avoid this with GPUDirect RDMA (NIC DMAs straight from GPU memory) — which is exactly why its absence is a throughput cliff worth measuring.
- **Gradient bucket sizing**: the measured α determines the minimum useful bucket size. At α = 49 µs and β = 8.3 ns/B, a bucket must be at least α/β ≈ 6 KB to amortise the startup cost. On IB (α ≈ 1 µs, β ≈ 0.08 ns/B), the crossover is ≈ 12 KB — PyTorch DDP's default bucket of 25 MB is comfortably in the bandwidth-dominated regime on any production interconnect.

---

## Build & run (local)

```bash
make
mpirun -np 2 ./ping_pong   > results_pingpong.csv
mpirun -np 2 ./bandwidth   > results_bandwidth.csv
```

## Cluster execution (SLURM)

Two scripts separate intra-node (shared-memory transport) from inter-node (GbE) runs — comparing the two isolates the raw network overhead.
Build once on the login node, then submit:

```bash
module load mpi/open-mpi-4.0.5
make

sbatch run_intranode.sbatch   # 1 node, 2 tasks — shared-memory transport
sbatch run_internode.sbatch   # 2 nodes, 1 task each — GbE transport
```

Results land in `results/pingpong_{intra,inter}.csv` and `results/bandwidth_{intra,inter}.csv`.

| Script | Nodes | Tasks | Transport | What it shows |
|--------|-------|-------|-----------|--------------|
| `run_intranode.sbatch` | 1 | 2 | Shared memory | α floor ≈ 0.3 µs, BW peak ≈ 13.5 GB/s uni |
| `run_internode.sbatch` | 2 | 1/node | GbE | α floor ≈ 49 µs, BW plateau ≈ 0.12 GB/s |
