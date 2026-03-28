#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_single_row_csv(path: Path) -> dict[str, float | str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader)
    parsed: dict[str, float | str] = {}
    for key, value in row.items():
        if value is None:
            continue
        try:
            parsed[key] = float(value)
        except ValueError:
            parsed[key] = value
    return parsed


def read_history_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    data: dict[str, list[float]] = {key: [] for key in reader.fieldnames or []}
    for row in rows:
        for key, value in row.items():
            data[key].append(float(value))
    return {key: np.asarray(values) for key, values in data.items()}


def read_final_fields(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    data: dict[str, list[float]] = {key: [] for key in reader.fieldnames or []}
    for row in rows:
        for key, value in row.items():
            data[key].append(float(value))
    return {key: np.asarray(values) for key, values in data.items()}


def parse_cfg(path: Path) -> dict[str, float | str]:
    values: dict[str, float | str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, value = [token.strip() for token in line.split("=", 1)]
            try:
                values[key] = float(value)
            except ValueError:
                values[key] = value
    return values


def solve_reference_variable_viscosity_profile(eta: np.ndarray, re_value: float, body_force_x: float, dy: float) -> np.ndarray:
    n = eta.size
    a = np.zeros((n, n), dtype=float)
    b = np.full(n, -re_value * body_force_x, dtype=float)
    for j in range(n):
        eta_s = eta[j] if j == 0 else 0.5 * (eta[j - 1] + eta[j])
        eta_n = eta[j] if j == n - 1 else 0.5 * (eta[j] + eta[j + 1])
        if j == 0:
            a[j, j] += -(eta_n + 2.0 * eta_s) / (dy * dy)
            a[j, j + 1] += eta_n / (dy * dy)
        elif j == n - 1:
            a[j, j - 1] += eta_s / (dy * dy)
            a[j, j] += -(2.0 * eta_n + eta_s) / (dy * dy)
        else:
            a[j, j - 1] += eta_s / (dy * dy)
            a[j, j] += -(eta_s + eta_n) / (dy * dy)
            a[j, j + 1] += eta_n / (dy * dy)
    return np.linalg.solve(a, b)


def reshape_on_grid(fields: dict[str, np.ndarray], nx: int, ny: int, key: str) -> np.ndarray:
    values = fields[key]
    return values.reshape(ny, nx)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()

    results_root: Path = args.results_root
    data_root = results_root / "data"
    figure_root = results_root / "figures"
    table_root = results_root / "tables"
    figure_root.mkdir(parents=True, exist_ok=True)
    table_root.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, float | str]] = []
    for case_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        summary_path = case_dir / "summary.csv"
        if summary_path.exists():
            summaries.append(read_single_row_csv(summary_path))

    summaries.sort(key=lambda row: str(row["name"]))
    with (table_root / "phase4_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        if summaries:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

    history_cases = [
        "phase4_variable_density_transport_dr10_64",
        "phase4_variable_viscosity_shear_mu10_64",
        "phase4_static_droplet_dr10_mu10_64",
    ]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), constrained_layout=True)
    for case_name in history_cases:
        history = read_history_csv(data_root / case_name / "history.csv")
        axes[0].semilogy(history["time"], np.maximum(history["divergence_l2"], 1.0e-18), label=case_name)
        axes[1].semilogy(
            history["time"], np.maximum(history["pressure_correction_residual"], 1.0e-18), label=case_name
        )
    axes[0].set_title("Phase 4 Divergence History")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$||\nabla \cdot u||_2$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Phase 4 Pressure-Correction Residual")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("residual")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.savefig(figure_root / "phase4_histories.png", dpi=180)
    plt.close(fig)

    repo_root = results_root.parents[1]

    shear_case = "phase4_variable_viscosity_shear_mu10_64"
    shear_fields = read_final_fields(data_root / shear_case / "final_cell_fields.csv")
    shear_summary = read_single_row_csv(data_root / shear_case / "summary.csv")
    shear_cfg = parse_cfg(repo_root / "testcases" / "phase4" / "02_variable_viscosity_shear_mu10_64.cfg")
    nx = int(shear_summary["nx"])
    ny = int(shear_summary["ny"])
    dy = 1.0 / ny
    u_grid = reshape_on_grid(shear_fields, nx, ny, "u")
    eta_grid = reshape_on_grid(shear_fields, nx, ny, "eta")
    y = reshape_on_grid(shear_fields, nx, ny, "y")[:, 0]
    u_mean = u_grid.mean(axis=1)
    eta_mean = eta_grid.mean(axis=1)
    u_ref = solve_reference_variable_viscosity_profile(
        eta_mean, float(shear_cfg["re"]), float(shear_cfg["body_force_x"]), dy
    )
    l2_error = float(np.sqrt(np.mean((u_mean - u_ref) ** 2)))

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(u_mean, y, label="solver", linewidth=2.0)
    ax.plot(u_ref, y, "--", label="1D steady reference", linewidth=2.0)
    ax.set_title(
        f"Variable-Viscosity Shear Startup vs Steady Reference (t={float(shear_summary['final_time']):.2e}, L2={l2_error:.3e})"
    )
    ax.set_xlabel("u")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(figure_root / "phase4_variable_viscosity_profile.png", dpi=180)
    plt.close(fig)

    transport_case = "phase4_variable_density_transport_dr10_64"
    transport_fields = read_final_fields(data_root / transport_case / "final_cell_fields.csv")
    transport_summary = read_single_row_csv(data_root / transport_case / "summary.csv")
    nx = int(transport_summary["nx"])
    ny = int(transport_summary["ny"])
    c_grid = reshape_on_grid(transport_fields, nx, ny, "c")
    x_vals = reshape_on_grid(transport_fields, nx, ny, "x")[0, :]
    y_vals = reshape_on_grid(transport_fields, nx, ny, "y")[:, 0]
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    pcm = ax.pcolormesh(x_vals, y_vals, c_grid, shading="nearest", cmap="viridis")
    ax.contour(x_vals, y_vals, c_grid, levels=[0.5], colors="white", linewidths=1.0)
    ax.set_title(f"Variable-Density Transport Short-Time Phase (t={float(transport_summary['final_time']):.2e})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(pcm, ax=ax, label="c")
    fig.savefig(figure_root / "phase4_variable_density_transport_phase.png", dpi=180)
    plt.close(fig)

    droplet_case = "phase4_static_droplet_dr10_mu10_64"
    droplet_fields = read_final_fields(data_root / droplet_case / "final_cell_fields.csv")
    droplet_summary = read_single_row_csv(data_root / droplet_case / "summary.csv")
    nx = int(droplet_summary["nx"])
    ny = int(droplet_summary["ny"])
    pressure_grid = reshape_on_grid(droplet_fields, nx, ny, "pressure")
    phase_grid = reshape_on_grid(droplet_fields, nx, ny, "c")
    x = reshape_on_grid(droplet_fields, nx, ny, "x")[0, :]
    j_mid = ny // 2
    fig, ax1 = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax1.plot(x, pressure_grid[j_mid, :], label="pressure", linewidth=2.0)
    ax1.set_xlabel("x")
    ax1.set_ylabel("pressure")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(x, phase_grid[j_mid, :], "--", color="tab:orange", label="c", linewidth=2.0)
    ax2.set_ylabel("phase fraction")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax1.set_title("Variable-Property Static Droplet Centerline Profile")
    fig.savefig(figure_root / "phase4_static_droplet_pressure_profile.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
