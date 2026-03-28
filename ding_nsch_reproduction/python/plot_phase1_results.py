#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_summary(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    converted = {}
    for key, value in row.items():
        if key in {"name", "benchmark"}:
            converted[key] = value
        elif key in {"nx", "ny", "steps", "poisson_iterations"}:
            converted[key] = int(value)
        else:
            converted[key] = float(value)
    return converted


def read_history(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True)


def read_fields(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True)


def convergence_order(h, err):
    if len(h) < 2:
        return np.array([])
    values = np.full(len(err) - 1, np.nan)
    for idx in range(len(err) - 1):
        if h[idx] <= 0.0 or h[idx + 1] <= 0.0:
            continue
        if err[idx] <= 0.0 or err[idx + 1] <= 0.0:
            continue
        denominator = np.log(h[idx] / h[idx + 1])
        if abs(denominator) < 1.0e-14:
            continue
        values[idx] = np.log(err[idx] / err[idx + 1]) / denominator
    return values


def reference_slope(h, err, order, scale=1.0):
    if len(h) == 0 or len(err) == 0:
        return np.array([])
    anchor_h = h[-1]
    anchor_e = err[-1]
    if anchor_h <= 0.0 or anchor_e <= 0.0:
        return np.array([])
    return scale * anchor_e * (h / anchor_h) ** order


def temporal_group_key(row):
    name = row["name"]
    token = "_dt_"
    if token not in name:
        return None
    return name.split(token)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    args = parser.parse_args()

    root = Path(args.results_root)
    data_root = root / "data"
    figures_root = root / "figures"
    tables_root = root / "tables"
    figures_root.mkdir(parents=True, exist_ok=True)
    tables_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for summary_path in sorted(data_root.glob("*/summary.csv")):
      summaries.append(read_summary(summary_path))

    by_benchmark = {}
    temporal_groups = {}
    for row in summaries:
        by_benchmark.setdefault(row["benchmark"], []).append(row)
        group = temporal_group_key(row)
        if group is not None:
            temporal_groups.setdefault(group, []).append(row)

    for benchmark, rows in by_benchmark.items():
        rows.sort(key=lambda item: item["nx"])
        h = np.array([1.0 / row["nx"] for row in rows])
        vel = np.array([row["velocity_l2_error"] for row in rows])
        pgrad = np.array([row["pressure_gradient_l2_error"] for row in rows])
        orders_vel = convergence_order(h, vel)
        orders_pgrad = convergence_order(h, pgrad)

        with (tables_root / f"{benchmark}_convergence.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "name",
                    "nx",
                    "ny",
                    "h",
                    "velocity_l2_error",
                    "velocity_order",
                    "pressure_gradient_l2_error",
                    "pressure_gradient_order",
                    "divergence_l2",
                ]
            )
            for idx, row in enumerate(rows):
                writer.writerow(
                    [
                        row["name"],
                        row["nx"],
                        row["ny"],
                        h[idx],
                        row["velocity_l2_error"],
                        "" if idx == 0 else orders_vel[idx - 1],
                        row["pressure_gradient_l2_error"],
                        "" if idx == 0 else orders_pgrad[idx - 1],
                        row["divergence_l2"],
                    ]
                )

        plt.figure(figsize=(6, 4))
        plt.loglog(h, vel, marker="o", label="velocity L2")
        plt.loglog(h, pgrad, marker="s", label="pressure-gradient L2")
        ref_scale = 0.35 if len(vel) == 0 or vel[-1] >= pgrad[-1] else 2.5
        ref = reference_slope(h, vel, 2.0, scale=ref_scale)
        if len(ref) != 0:
            plt.loglog(h, ref, "k--", linewidth=1.2, label=r"reference $O(h^2)$")
        observed_orders = []
        valid_orders_vel = orders_vel[np.isfinite(orders_vel)]
        valid_orders_pgrad = orders_pgrad[np.isfinite(orders_pgrad)]
        if len(valid_orders_vel) != 0:
            observed_orders.append(f"vel~{np.mean(valid_orders_vel):.2f}")
        if len(valid_orders_pgrad) != 0 and np.all(pgrad > 0.0):
            observed_orders.append(f"pgrad~{np.mean(valid_orders_pgrad):.2f}")
        plt.gca().invert_xaxis()
        plt.xlabel("h")
        plt.ylabel("error")
        plt.title(f"{benchmark} convergence")
        if observed_orders:
            plt.text(
                0.03,
                0.05,
                ", ".join(observed_orders),
                transform=plt.gca().transAxes,
                bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9},
            )
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_root / f"{benchmark}_convergence.png", dpi=200)
        plt.close()

        for row in rows:
            case_dir = data_root / row["name"]
            history = read_history(case_dir / "divergence_history.csv")
            plt.figure(figsize=(6, 4))
            plt.semilogy(history["time"], history["divergence_l2"], marker="o")
            plt.xlabel("time")
            plt.ylabel("divergence L2")
            plt.title(f"{row['name']} divergence history")
            plt.tight_layout()
            plt.savefig(figures_root / f"{row['name']}_divergence.png", dpi=200)
            plt.close()

        finest = rows[-1]
        fields = read_fields(data_root / finest["name"] / "final_cell_fields.csv")
        x = np.unique(fields["x"])
        y = np.unique(fields["y"])
        speed = fields["speed"].reshape(len(x), len(y)).T
        vort = fields["vorticity"].reshape(len(x), len(y)).T
        xx, yy = np.meshgrid(x, y)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        pcm0 = axes[0].pcolormesh(xx, yy, speed, shading="auto")
        fig.colorbar(pcm0, ax=axes[0])
        axes[0].set_title(f"{finest['name']} speed")
        pcm1 = axes[1].pcolormesh(xx, yy, vort, shading="auto")
        fig.colorbar(pcm1, ax=axes[1])
        axes[1].set_title(f"{finest['name']} vorticity")
        for ax in axes:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
        fig.tight_layout()
        fig.savefig(figures_root / f"{benchmark}_velocity_vorticity.png", dpi=200)
        plt.close(fig)

    for group, rows in temporal_groups.items():
        rows.sort(key=lambda item: item["dt"], reverse=True)
        dt = np.array([row["dt"] for row in rows])
        vel = np.array([row["velocity_l2_error"] for row in rows])
        pgrad = np.array([row["pressure_gradient_l2_error"] for row in rows])
        orders_vel = convergence_order(dt, vel)
        orders_pgrad = convergence_order(dt, pgrad)

        with (tables_root / f"{group}_temporal_convergence.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "name",
                    "dt",
                    "steps",
                    "velocity_l2_error",
                    "velocity_order",
                    "pressure_gradient_l2_error",
                    "pressure_gradient_order",
                    "divergence_l2",
                ]
            )
            for idx, row in enumerate(rows):
                writer.writerow(
                    [
                        row["name"],
                        row["dt"],
                        row["steps"],
                        row["velocity_l2_error"],
                        "" if idx == 0 else orders_vel[idx - 1],
                        row["pressure_gradient_l2_error"],
                        "" if idx == 0 else orders_pgrad[idx - 1],
                        row["divergence_l2"],
                    ]
                )

        plt.figure(figsize=(6, 4))
        plt.loglog(dt, vel, marker="o", label="velocity L2")
        plt.loglog(dt, pgrad, marker="s", label="pressure-gradient L2")
        ref = reference_slope(dt, vel, 2.0, scale=0.35)
        if len(ref) != 0:
            plt.loglog(dt, ref, "k--", linewidth=1.2, label=r"reference $O(\Delta t^2)$")
        observed_orders = []
        valid_orders_vel = orders_vel[np.isfinite(orders_vel)]
        valid_orders_pgrad = orders_pgrad[np.isfinite(orders_pgrad)]
        if len(valid_orders_vel) != 0:
            observed_orders.append(f"vel~{np.mean(valid_orders_vel):.2f}")
        if len(valid_orders_pgrad) != 0 and np.all(pgrad > 0.0):
            observed_orders.append(f"pgrad~{np.mean(valid_orders_pgrad):.2f}")
        plt.gca().invert_xaxis()
        plt.xlabel(r"$\Delta t$")
        plt.ylabel("error")
        plt.title(f"{group} temporal convergence")
        if observed_orders:
            plt.text(
                0.03,
                0.05,
                ", ".join(observed_orders),
                transform=plt.gca().transAxes,
                bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9},
            )
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_root / f"{group}_temporal_convergence.png", dpi=200)
        plt.close()

        reference_row = min(rows, key=lambda item: item["dt"])
        reference_fields = read_fields(data_root / reference_row["name"] / "final_cell_fields.csv")
        self_rows = []
        self_errors = []
        for row in rows:
            if row["name"] == reference_row["name"]:
                continue
            fields = read_fields(data_root / row["name"] / "final_cell_fields.csv")
            du = fields["u"] - reference_fields["u"]
            dv = fields["v"] - reference_fields["v"]
            self_error = np.sqrt(np.mean(du * du + dv * dv))
            self_rows.append(row)
            self_errors.append(self_error)

        if len(self_rows) >= 2:
            self_dt = np.array([row["dt"] for row in self_rows])
            self_err = np.array(self_errors)
            self_orders = convergence_order(self_dt, self_err)

            with (tables_root / f"{group}_temporal_self_convergence.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "name",
                        "dt",
                        "steps",
                        "velocity_self_error_l2",
                        "velocity_self_order",
                        "reference_case",
                    ]
                )
                for idx, row in enumerate(self_rows):
                    writer.writerow(
                        [
                            row["name"],
                            row["dt"],
                            row["steps"],
                            self_err[idx],
                            "" if idx == 0 else self_orders[idx - 1],
                            reference_row["name"],
                        ]
                    )

            plt.figure(figsize=(6, 4))
            plt.loglog(self_dt, self_err, marker="o", label="velocity self-error L2")
            ref = reference_slope(self_dt, self_err, 2.0, scale=0.35)
            if len(ref) != 0:
                plt.loglog(self_dt, ref, "k--", linewidth=1.2, label=r"reference $O(\Delta t^2)$")
            valid_self_orders = self_orders[np.isfinite(self_orders)]
            if len(valid_self_orders) != 0:
                plt.text(
                    0.03,
                    0.05,
                    f"vel~{np.mean(valid_self_orders):.2f}",
                    transform=plt.gca().transAxes,
                    bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9},
                )
            plt.gca().invert_xaxis()
            plt.xlabel(r"$\Delta t$")
            plt.ylabel("self-error")
            plt.title(f"{group} temporal self-convergence")
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_root / f"{group}_temporal_self_convergence.png", dpi=200)
            plt.close()


if __name__ == "__main__":
    main()
