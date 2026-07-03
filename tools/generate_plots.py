#!/usr/bin/env python3
"""
Generate benchmark plots for all Distributed_Computing modules.

Run from the Distributed_Computing/ root:
    python tools/generate_plots.py
"""
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent   # Distributed_Computing/

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
})
COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


# ─── helpers ─────────────────────────────────────────────────────────────────

def save(fig: plt.Figure, rel_path: str) -> None:
    dst = ROOT / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)
    print(f"  {rel_path}")


def _bytes_fmt(b: float, _pos=None) -> str:
    b = int(b)
    if b == 0:
        return "0"
    for unit, val in [("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)]:
        if b >= val:
            v = b / val
            return f"{int(v)} {unit}" if v == int(v) else f"{v:.1f} {unit}"
    return f"{b} B"


bytes_formatter = mticker.FuncFormatter(_bytes_fmt)


def _read_csv(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", **kw)


# ─── Module 01: MPI point-to-point ───────────────────────────────────────────

def plot_m01() -> None:
    d = ROOT / "01_mpi_point_to_point/results"
    pp_intra = _read_csv(d / "pingpong_intra.csv")
    pp_inter = _read_csv(d / "pingpong_inter.csv")
    bw_intra = _read_csv(d / "bandwidth_intra.csv")
    bw_inter = _read_csv(d / "bandwidth_inter.csv")

    # --- latency ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.loglog(pp_intra["bytes"], pp_intra["latency_us"], "o-",
              label="intra-node (shared memory)", color=COLORS[0])
    ax.loglog(pp_inter["bytes"], pp_inter["latency_us"], "s-",
              label="inter-node (GbE)", color=COLORS[1])
    # annotate α floors
    ax.axhline(pp_intra["latency_us"].min(), color=COLORS[0], ls=":", lw=1,
               label=f"α intra ≈ {pp_intra['latency_us'].min():.2f} µs")
    ax.axhline(pp_inter["latency_us"].min(), color=COLORS[1], ls=":", lw=1,
               label=f"α inter ≈ {pp_inter['latency_us'].min():.0f} µs")
    ax.set_xlabel("Message size")
    ax.set_ylabel("One-way latency (µs)")
    ax.set_title("MPI Ping-Pong Latency — HAWAII cluster (csg-octane01/02)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(bytes_formatter)
    ax.tick_params(axis="x", rotation=25)
    save(fig, "01_mpi_point_to_point/plots/latency_vs_size.png")

    # --- bandwidth ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogx(bw_intra["bytes"], bw_intra["unidirectional_GBs"], "o-",
                label="intra-node uni", color=COLORS[0])
    ax.semilogx(bw_intra["bytes"], bw_intra["bidirectional_GBs"], "o--",
                label="intra-node bi", color=COLORS[0], alpha=0.6)
    ax.semilogx(bw_inter["bytes"], bw_inter["unidirectional_GBs"], "s-",
                label="inter-node uni (GbE)", color=COLORS[1])
    ax.semilogx(bw_inter["bytes"], bw_inter["bidirectional_GBs"], "s--",
                label="inter-node bi (GbE)", color=COLORS[1], alpha=0.6)
    ax.set_xlabel("Message size")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.set_title("MPI Bandwidth — HAWAII cluster (csg-octane01/02)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(bytes_formatter)
    ax.tick_params(axis="x", rotation=25)
    save(fig, "01_mpi_point_to_point/plots/bandwidth_vs_size.png")


# ─── Module 02: MPI collectives ───────────────────────────────────────────────

def plot_m02() -> None:
    d = ROOT / "02_mpi_collectives/results"
    p4 = _read_csv(d / "collectives_p4.csv")

    collectives = list(p4["collective"].unique())

    # latency P=4
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, coll in enumerate(collectives):
        sub = p4[p4["collective"] == coll]
        ax.semilogy(sub["bytes"], sub["latency_us"], "o-",
                    label=coll, color=COLORS[i % len(COLORS)])
    ax.set_xscale("log")
    ax.set_xlabel("Message size")
    ax.set_ylabel("Latency (µs, log scale)")
    ax.set_title("MPI Collective Latency — P=4, intra-node (HAWAII)")
    ax.legend(ncol=2, fontsize=8)
    ax.xaxis.set_major_formatter(bytes_formatter)
    ax.tick_params(axis="x", rotation=25)
    save(fig, "02_mpi_collectives/plots/latency_p4.png")

    # algbw P=4 — exclude the Reduce_scatter small-message plateau (benchmark artifact: ~5 s timeout)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, coll in enumerate(collectives):
        sub = p4[p4["collective"] == coll].copy()
        if coll == "Reduce_scatter":
            sub = sub[sub["latency_us"] < 5000]  # drop the ~5s flat region
        ax.semilogx(sub["bytes"], sub["algbw_GBs"], "o-",
                    label=coll, color=COLORS[i % len(COLORS)])
    ax.set_xlabel("Message size")
    ax.set_ylabel("Algorithmic bandwidth (GB/s)")
    ax.set_title("MPI Collective Algbw — P=4, intra-node (HAWAII)")
    ax.legend(ncol=2, fontsize=8)
    ax.xaxis.set_major_formatter(bytes_formatter)
    ax.tick_params(axis="x", rotation=25)
    save(fig, "02_mpi_collectives/plots/algbw_p4.png")


# ─── Module 03: ring-AllReduce ────────────────────────────────────────────────

def plot_m03() -> None:
    d = ROOT / "03_ring_allreduce/results"
    p4 = _read_csv(d / "ring_p4.csv")
    p8 = _read_csv(d / "ring_p8.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogx(p4["bytes"], p4["ring_busbw_GBs"], "o-",
                label="Ring P=4",  color=COLORS[0])
    ax.semilogx(p4["bytes"], p4["mpi_busbw_GBs"],  "o--",
                label="MPI P=4",   color=COLORS[0], alpha=0.6)
    ax.semilogx(p8["bytes"], p8["ring_busbw_GBs"], "s-",
                label="Ring P=8",  color=COLORS[1])
    ax.semilogx(p8["bytes"], p8["mpi_busbw_GBs"],  "s--",
                label="MPI P=8",   color=COLORS[1], alpha=0.6)
    ax.set_xlabel("Tensor size")
    ax.set_ylabel("Bus bandwidth (GB/s)")
    ax.set_title("Ring-AllReduce: manual ring vs MPI_Allreduce — HAWAII cluster")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(bytes_formatter)
    ax.tick_params(axis="x", rotation=25)
    save(fig, "03_ring_allreduce/plots/busbw_vs_size.png")


# ─── Module 04: NCCL collectives ─────────────────────────────────────────────

def plot_m04() -> None:
    d = ROOT / "04_nccl_collectives/results"
    df = _read_csv(d / "nccl_p4.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, coll in enumerate(df["collective"].unique()):
        sub = df[df["collective"] == coll]
        ax.semilogx(sub["bytes"], sub["busbw_GBs"], "o-",
                    label=coll, color=COLORS[i])
    ax.set_xlabel("Message size")
    ax.set_ylabel("Bus bandwidth (GB/s)")
    ax.set_title("NCCL Collective busbw — 4× A30 (NCCL_P2P_DISABLE=1)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(bytes_formatter)
    ax.tick_params(axis="x", rotation=25)
    save(fig, "04_nccl_collectives/plots/busbw_vs_size.png")


# ─── Module 05: compute/communication overlap ─────────────────────────────────

def plot_m05() -> None:
    d = ROOT / "05_compute_communication_overlap/results"
    # The CSV has a SLURM efficiency report appended after a blank line.
    # Keep only lines that are comments, the header, or data rows.
    raw_lines = []
    with open(d / "overlap.csv") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("compute_work") or (
                stripped and stripped[0].isdigit()
            ):
                raw_lines.append(line)
    df = pd.read_csv(StringIO("".join(raw_lines)), comment="#")
    df["speedup"] = df["speedup_x"].str.rstrip("x").astype(float)

    ar_labels  = {4194304: "4 MB", 16777216: "16 MB",
                  67108864: "64 MB", 268435456: "256 MB"}
    cw_labels  = {1024: "GEMM N=1024", 2048: "GEMM N=2048", 4096: "GEMM N=4096"}
    reps_vals  = sorted(df["compute_reps"].unique())

    fig, axes = plt.subplots(1, len(reps_vals), figsize=(13, 4), sharey=True)
    for ax, reps in zip(axes, reps_vals):
        sub = df[df["compute_reps"] == reps].sort_values(["compute_work", "ar_bytes"])
        for j, cw in enumerate(sorted(sub["compute_work"].unique())):
            row = sub[sub["compute_work"] == cw].sort_values("ar_bytes")
            xs  = [ar_labels.get(b, str(b)) for b in row["ar_bytes"]]
            ax.plot(xs, row["speedup"], "o-",
                    label=cw_labels.get(cw, str(cw)),
                    color=COLORS[j % len(COLORS)])
        ax.axhline(1.0, color="gray", lw=0.8, ls="--", label="no speedup")
        ax.set_title(f"compute_reps = {reps}")
        ax.set_xlabel("AllReduce size")
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Speedup (serial / overlap time)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Compute/Communication Overlap — 4× A30, 2×2 NVLink (HAWAII)", y=1.02)
    fig.tight_layout()
    save(fig, "05_compute_communication_overlap/plots/speedup.png")


# ─── Module 06: collective algorithm analysis ─────────────────────────────────

def plot_m06() -> None:
    d = ROOT / "06_collective_algorithms/results"
    datasets = [
        (_read_csv(d / "crossover_p4.csv"),  "P=4"),
        (_read_csv(d / "crossover_p8.csv"),  "P=8"),
        (_read_csv(d / "crossover_p16.csv"), "P=16"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (df, label) in zip(axes, datasets):
        ax.loglog(df["bytes"], df["ring_lat_us"], "o-",
                  label="Ring", color=COLORS[0])
        ax.loglog(df["bytes"], df["tree_lat_us"], "s-",
                  label="Tree (binomial)", color=COLORS[1])
        # mark where ring < tree (ring wins)
        wins = df[df["faster"] == "ring"]
        ax.scatter(wins["bytes"], wins["ring_lat_us"],
                   marker="*", s=80, color=COLORS[0], zorder=5,
                   label="ring faster" if ax is axes[0] else None)
        ax.set_title(label)
        ax.set_xlabel("Message size")
        ax.xaxis.set_major_formatter(bytes_formatter)
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Latency (µs)")
    fig.suptitle("Tree vs Ring Broadcast Latency — HAWAII cluster", y=1.02)
    fig.tight_layout()
    save(fig, "06_collective_algorithms/plots/crossover_latency.png")


# ─── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating plots ...")
    plot_m01()
    plot_m02()
    plot_m03()
    plot_m04()
    plot_m05()
    plot_m06()
    print("Done.")
