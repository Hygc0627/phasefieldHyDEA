#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_summary(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    converted = {"name": row["name"]}
    for key, value in row.items():
        if key == "name":
            continue
        if key in {"nx", "ny", "steps"}:
            converted[key] = int(value)
        else:
            converted[key] = float(value)
    return converted


def read_history(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True)


def convergence_order(h, err):
    if len(h) < 2:
        return np.array([])
    values = np.full(len(err) - 1, np.nan)
    for idx in range(len(err) - 1):
        if h[idx] <= 0.0 or h[idx + 1] <= 0.0 or err[idx] <= 0.0 or err[idx + 1] <= 0.0:
            continue
        denominator = np.log(h[idx] / h[idx + 1])
        if abs(denominator) < 1.0e-14:
            continue
        values[idx] = np.log(err[idx] / err[idx + 1]) / denominator
    return values


def reference_slope(h, err, order, scale=1.0):
    if len(h) == 0 or len(err) == 0 or err[-1] <= 0.0 or h[-1] <= 0.0:
        return np.array([])
    return scale * err[-1] * (h / h[-1]) ** order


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

    for row in summaries:
        history = read_history(data_root / row["name"] / "history.csv")
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        axes[0, 0].plot(history["time"], history["mass_drift"])
        axes[0, 0].set_title(f"{row['name']} mass drift")
        axes[0, 1].plot(history["time"], history["free_energy"])
        axes[0, 1].set_title(f"{row['name']} free energy")
        axes[1, 0].plot(history["time"], history["c_min"], label="c_min")
        axes[1, 0].plot(history["time"], history["c_max"], label="c_max")
        axes[1, 0].legend()
        axes[1, 0].set_title(f"{row['name']} c bounds")
        axes[1, 1].semilogy(history["time"], np.maximum(history["equation_residual"], 1.0e-18), label="eq")
        axes[1, 1].semilogy(history["time"], np.maximum(history["iterate_residual"], 1.0e-18), label="iter")
        axes[1, 1].legend()
        axes[1, 1].set_title(f"{row['name']} CH residuals")
        for ax in axes.flat:
            ax.set_xlabel("time")
        fig.tight_layout()
        fig.savefig(figures_root / f"{row['name']}_history.png", dpi=200)
        plt.close(fig)

    static_rows = [row for row in summaries if row["name"].startswith("static_interface_")]
    if static_rows:
        static_rows.sort(key=lambda item: item["nx"])
        h = np.array([1.0 / row["nx"] for row in static_rows])
        error = np.array([row["interface_error_l2"] for row in static_rows])
        thickness_error = np.array([row["interface_thickness_error"] for row in static_rows])
        orders_error = convergence_order(h, error)
        orders_thickness = convergence_order(h, thickness_error)

        with (tables_root / "static_interface_convergence.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "name",
                    "nx",
                    "ny",
                    "h",
                    "interface_error_l2",
                    "interface_order",
                    "interface_thickness",
                    "interface_thickness_error",
                    "thickness_order",
                ]
            )
            for idx, row in enumerate(static_rows):
                writer.writerow(
                    [
                        row["name"],
                        row["nx"],
                        row["ny"],
                        h[idx],
                        row["interface_error_l2"],
                        "" if idx == 0 else orders_error[idx - 1],
                        row["interface_thickness"],
                        row["interface_thickness_error"],
                        "" if idx == 0 else orders_thickness[idx - 1],
                    ]
                )

        plt.figure(figsize=(6, 4))
        plt.loglog(h, error, marker="o", label="interface L2")
        plt.loglog(h, thickness_error, marker="s", label="thickness error")
        ref = reference_slope(h, error, 2.0, scale=0.35)
        if len(ref) != 0:
            plt.loglog(h, ref, "k--", linewidth=1.2, label=r"reference $O(h^2)$")
        plt.gca().invert_xaxis()
        plt.xlabel("h")
        plt.ylabel("error")
        plt.title("Phase 2 static interface convergence")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_root / "static_interface_convergence.png", dpi=200)
        plt.close()


if __name__ == "__main__":
    main()
