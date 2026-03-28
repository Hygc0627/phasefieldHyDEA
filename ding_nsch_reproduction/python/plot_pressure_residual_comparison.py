#!/usr/bin/env python3
"""
Parse pressure Poisson monitor logs from PETSc (ICPCG) and HyDEA solvers,
plot residual vs iteration on a **single** figure: two curves in two colors.

- Blue:  ICPCG — PETSc KSP (CG + IC preconditioner), native KSP iteration index.
- Orange: HyDEA — hybrid outer-1 log (ICPCG+ML 交替), native hybrid step index.

Note: 横轴“迭代次数”在两条曲线间含义不同，图仅作残差下降趋势对比。

Usage:
  python python/plot_pressure_residual_comparison.py \\
    --petsc-log output/static_droplet_petsc_icpcg_192/pressure_solver/residual_step_000001.log \\
    --hydea-log output/static_droplet_hydea_192/pressure_solver/residual_step_000001.log \\
    --out output/figures/pressure_residual_step1_outer1_petsc_vs_hydea.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

# PETSc: [pressure step 1 outer 1] petsc iter 0 residual=1.906236e+04
RE_PETSC = re.compile(
    r"\[pressure step (\d+) outer (\d+)\] petsc iter (\d+) residual=([0-9.eE+-]+)"
)

# HyDEA: [pressure step 1 outer 1] [ICPCG] iter 1 residual=...
RE_HYDEA = re.compile(
    r"\[pressure step (\d+) outer (\d+)\] \[(ICPCG|ML)\] iter (\d+) residual=([0-9.eE+-]+)"
)


def parse_petsc_outer1(path: Path, step: int = 1, outer: int = 1):
    """只取**第一次** step/outer 对应段：日志常为 append，会重复整段 outer1，
    若全部读入会在 (iter 251, 小残差) 后又接到 (iter 0, 大残差)，画出一条错误斜线。"""
    xs, ys = [], []
    started = False
    with path.open(encoding="utf-8") as f:
        for line in f:
            m = RE_PETSC.search(line)
            if not m:
                continue
            s, o, it, r = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
            if s != step:
                continue
            if o == outer:
                started = True
                xs.append(it)
                ys.append(r)
            elif started:
                break
    return xs, ys


def parse_hydea_outer1(path: Path, step: int = 1, outer: int = 1):
    """同 PETSc：只保留第一次 outer 段，避免 append 日志重复拼接。"""
    xs, ys = [], []
    started = False
    with path.open(encoding="utf-8") as f:
        for line in f:
            m = RE_HYDEA.search(line)
            if not m:
                continue
            s, o = int(m.group(1)), int(m.group(2))
            if s != step:
                continue
            if o == outer:
                started = True
                it, r = int(m.group(4)), float(m.group(5))
                xs.append(it)
                ys.append(r)
            elif started:
                break
    return xs, ys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--petsc-log",
        type=Path,
        default=Path("output/static_droplet_petsc_icpcg_192/pressure_solver/residual_step_000001.log"),
    )
    ap.add_argument(
        "--hydea-log",
        type=Path,
        default=Path("output/static_droplet_hydea_192/pressure_solver/residual_step_000001.log"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("output/figures/pressure_residual_step1_outer1_petsc_vs_hydea.png"),
    )
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--outer", type=int, default=1)
    args = ap.parse_args()

    x_p, y_p = parse_petsc_outer1(args.petsc_log, args.step, args.outer)
    x_h, y_h = parse_hydea_outer1(args.hydea_log, args.step, args.outer)

    if not x_p:
        raise SystemExit(f"no PETSc lines parsed from {args.petsc_log}")
    if not x_h:
        raise SystemExit(f"no HyDEA lines parsed from {args.hydea_log}")

    fig, ax = plt.subplots(figsize=(8, 5))

    # 折线连接 + 散点标记（按日志时间顺序连接）
    ax.semilogy(
        x_p,
        y_p,
        linestyle="-",
        linewidth=1.1,
        marker="o",
        markersize=3.5,
        color="#1f77b4",
        markerfacecolor="#1f77b4",
        markeredgecolor="#0d5a8c",
        markeredgewidth=0.5,
        alpha=0.9,
        label="ICPCG (PETSc CG+ICC)",
    )
    ax.semilogy(
        x_h,
        y_h,
        linestyle="-",
        linewidth=1.1,
        marker="s",
        markersize=3.5,
        color="#ff7f0e",
        markerfacecolor="#ff7f0e",
        markeredgecolor="#cc6600",
        markeredgewidth=0.5,
        alpha=0.9,
        label="HyDEA (ICPCG+ML, outer 1)",
    )

    ax.set_xlabel("Iteration count")
    ax.set_ylabel("Residual (log scale)")
    ax.set_title(
        r"Static droplet 192$\times$192, $\rho_r=\eta_r=1$ — Poisson, step 1, outer 1",
        fontsize=11,
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.55)

    ymin = min(min(y_p), min(y_h))
    ymax = max(max(y_p), max(y_h))
    ax.set_ylim(ymin * 0.4, ymax * 2.5)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
