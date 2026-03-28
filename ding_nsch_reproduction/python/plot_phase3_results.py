#!/usr/bin/env python3

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def read_config(path: Path):
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, value = [part.strip() for part in line.split("=", 1)]
            values[key] = value
    return values


def read_summary(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    converted = {"name": row["name"]}
    for key, value in row.items():
        if key == "name":
            continue
        if key in {"nx", "ny", "steps", "poisson_iterations"}:
            converted[key] = int(value)
        else:
            converted[key] = float(value)
    return converted


def read_history(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True)


def read_field(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True)


def reshape_field(field, key, nx, ny):
    return np.asarray(field[key]).reshape(nx, ny).T


def theoretical_pressure_profile(profile, interface_radius, pressure_jump):
    radius = np.asarray(profile["radius"])
    pressure = np.asarray(profile["pressure"])
    c = np.asarray(profile["c"])

    outside_mask = c < 0.25
    outside_reference = np.mean(pressure[outside_mask]) if np.any(outside_mask) else np.min(pressure)

    theory = np.full_like(radius, outside_reference)
    theory[radius <= interface_radius] = outside_reference + pressure_jump
    return theory


def outside_reference_pressure(profile):
    pressure = np.asarray(profile["pressure"])
    c = np.asarray(profile["c"])
    outside_mask = c < 0.25
    if np.any(outside_mask):
        return np.mean(pressure[outside_mask])
    return np.min(pressure)


def centered_x_coordinate(profile, interface_center_x):
    return np.asarray(profile["x"]) - interface_center_x


def rh_label(interface_radius, nx, lx):
    h = lx / nx
    return interface_radius / h


def abs_rel_error(actual, theory):
    absolute = actual - theory
    relative = absolute / theory if theory else float("nan")
    return absolute, relative


def central_gradient_x(values, spacing, periodic):
    grad = np.zeros_like(values)
    if periodic:
        grad[:, :] = (np.roll(values, -1, axis=1) - np.roll(values, 1, axis=1)) / (2.0 * spacing)
        return grad
    grad[:, 1:-1] = (values[:, 2:] - values[:, :-2]) / (2.0 * spacing)
    grad[:, 0] = (values[:, 1] - values[:, 0]) / spacing
    grad[:, -1] = (values[:, -1] - values[:, -2]) / spacing
    return grad


def diffuse_reference_phase(x_center, interface_radius, cn):
    width = 2.0 * math.sqrt(2.0) * cn
    radius = np.abs(np.asarray(x_center))
    return 0.5 - 0.5 * np.tanh((radius - interface_radius) / width)


def diffuse_reference_phase_derivative_x(x_center, interface_radius, cn):
    width = 2.0 * math.sqrt(2.0) * cn
    x_center = np.asarray(x_center)
    xi = (np.abs(x_center) - interface_radius) / width
    return -0.5 * (1.0 / np.cosh(xi) ** 2) * np.sign(x_center) / width


def centerline_surface_tension_profile(field, row, cfg):
    x = reshape_field(field, "x", row["nx"], row["ny"])
    y = reshape_field(field, "y", row["nx"], row["ny"])
    c = reshape_field(field, "c", row["nx"], row["ny"])
    mu = reshape_field(field, "mu", row["nx"], row["ny"])

    dx = float(np.mean(np.diff(x[0, :])))
    center_y = float(cfg.get("interface_center_y", "0.5"))
    j_center = int(np.argmin(np.abs(y[:, 0] - center_y)))
    periodic_x = cfg.get("bc_x", "periodic").strip().lower() == "periodic"

    dcdx = central_gradient_x(c, dx, periodic=periodic_x)
    fx = mu * dcdx / (row["re"] * row["ca"])

    x_center = x[j_center, :] - float(cfg.get("interface_center_x", "0.5"))
    f_ref = row["laplace_pressure_jump_estimate"] * diffuse_reference_phase_derivative_x(
        x_center, float(cfg.get("interface_radius", "0.0")), row["cn"]
    )
    return x_center, fx[j_center, :], f_ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    args = parser.parse_args()

    root = Path(args.results_root)
    data_root = root / "data"
    figures_root = root / "figures"
    tables_root = root / "tables"
    project_root = root.parent.parent
    cases_root = project_root / "cases" / "phase3"
    figures_root.mkdir(parents=True, exist_ok=True)
    tables_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for summary_path in sorted(data_root.glob("*/summary.csv")):
        summaries.append(read_summary(summary_path))

    if not summaries:
        return

    for row in summaries:
        history = read_history(data_root / row["name"] / "history.csv")
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        axes[0, 0].semilogy(history["time"], np.maximum(history["max_speed"], 1.0e-18))
        axes[0, 0].set_title(f"{row['name']} max speed")
        axes[0, 1].plot(history["time"], history["pressure_jump"], label="measured")
        axes[0, 1].axhline(row["laplace_pressure_jump_estimate"], linestyle="--", color="k", label="Laplace trend")
        axes[0, 1].legend()
        axes[0, 1].set_title(f"{row['name']} pressure jump")
        axes[1, 0].semilogy(history["time"], np.maximum(history["mass_drift"], 1.0e-18))
        axes[1, 0].set_title(f"{row['name']} mass drift")
        axes[1, 1].semilogy(history["time"], np.maximum(history["divergence_l2"], 1.0e-18), label="div")
        axes[1, 1].semilogy(history["time"], np.maximum(history["poisson_residual"], 1.0e-18), label="poisson")
        axes[1, 1].legend()
        axes[1, 1].set_title(f"{row['name']} divergence / Poisson")
        for ax in axes.flat:
            ax.set_xlabel("time")
        fig.tight_layout()
        fig.savefig(figures_root / f"{row['name']}_history.png", dpi=200)
        plt.close(fig)

        profile = np.genfromtxt(data_root / row["name"] / "pressure_profile.csv", delimiter=",", names=True)
        cfg = read_config(cases_root / f"{row['name']}.cfg")
        interface_radius = float(cfg.get("interface_radius", "0.0"))
        theory_profile = theoretical_pressure_profile(
            profile, interface_radius=interface_radius, pressure_jump=row["laplace_pressure_jump_estimate"]
        )
        plt.figure(figsize=(6, 4))
        plt.plot(profile["radius"], profile["pressure"], label="numerical pressure")
        plt.plot(profile["radius"], theory_profile, "--", linewidth=1.4, label="theory pressure jump")
        plt.plot(profile["radius"], profile["c"], label="c")
        plt.xlabel("radius along centerline")
        plt.ylabel("value")
        plt.title(f"{row['name']} centerline profile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_root / f"{row['name']}_pressure_profile.png", dpi=200)
        plt.close()

        field = read_field(data_root / row["name"] / "final_cell_fields.csv")
        x_center, f_num, f_ref = centerline_surface_tension_profile(field, row, cfg)
        plt.figure(figsize=(6.2, 4.0))
        plt.plot(x_center, f_num, label=r"numerical $f_{st,x}$")
        plt.plot(x_center, f_ref, "--", linewidth=1.4, label=r"reference $\Delta p_{\mathrm{ref}} \partial_x c_{\mathrm{ref}}$")
        plt.xlabel(r"$x-x_c$")
        plt.ylabel(r"$f_{st,x}$")
        plt.title(f"{row['name']} surface-tension section")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(figures_root / f"{row['name']}_surface_tension_profile.png", dpi=220)
        plt.close()

    with (tables_root / "static_droplet_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "name",
                "nx",
                "ny",
                "cn",
                "dt",
                "peak_max_speed",
                "final_max_speed",
                "mass_drift",
                "pressure_jump",
                "laplace_pressure_jump_estimate",
                "pressure_jump_ratio",
            ]
        )
        for row in summaries:
            ratio = (
                row["pressure_jump"] / row["laplace_pressure_jump_estimate"]
                if row["laplace_pressure_jump_estimate"]
                else float("nan")
            )
            writer.writerow(
                [
                    row["name"],
                    row["nx"],
                    row["ny"],
                    row["cn"],
                    row["dt"],
                    row["peak_max_speed"],
                    row["max_speed"],
                    row["mass_drift"],
                    row["pressure_jump"],
                    row["laplace_pressure_jump_estimate"],
                    ratio,
                ]
            )

    ding_rows = [
        row
        for row in summaries
        if row["name"].startswith("static_droplet_ding_fixedcn_") or row["name"].startswith("static_droplet_ding_ehalfh_")
    ]
    ding_rows.sort(key=lambda item: item["name"])
    if ding_rows:
        with (tables_root / "static_droplet_ding_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "name",
                    "family",
                    "nx",
                    "ny",
                    "cn",
                    "dt",
                    "steps",
                    "peak_max_speed",
                    "pressure_jump",
                    "theory_pressure_jump",
                    "pressure_jump_abs_error",
                    "pressure_jump_rel_error",
                    "mass_drift",
                ]
            )
            for row in ding_rows:
                family = "fixedcn" if "ding_fixedcn" in row["name"] else "ehalfh"
                absolute, relative = abs_rel_error(row["pressure_jump"], row["laplace_pressure_jump_estimate"])
                writer.writerow(
                    [
                        row["name"],
                        family,
                        row["nx"],
                        row["ny"],
                        row["cn"],
                        row["dt"],
                        row["steps"],
                        row["peak_max_speed"],
                        row["pressure_jump"],
                        row["laplace_pressure_jump_estimate"],
                        absolute,
                        relative,
                        row["mass_drift"],
                    ]
                )

    grid_rows = [row for row in summaries if abs(row["cn"] - 0.03) < 1.0e-12]
    grid_rows.sort(key=lambda item: item["nx"])
    if grid_rows:
        h = np.array([1.0 / row["nx"] for row in grid_rows])
        peak_speed = np.array([row["peak_max_speed"] for row in grid_rows])
        plt.figure(figsize=(6, 4))
        plt.loglog(h, peak_speed, marker="o")
        plt.gca().invert_xaxis()
        plt.xlabel("h")
        plt.ylabel("peak spurious current")
        plt.title("Phase 3 spurious current vs grid")
        plt.tight_layout()
        plt.savefig(figures_root / "spurious_current_vs_grid.png", dpi=200)
        plt.close()

    cn_rows = [row for row in summaries if row["nx"] == 96]
    cn_rows.sort(key=lambda item: item["cn"])
    if cn_rows:
        plt.figure(figsize=(6, 4))
        plt.plot([row["cn"] for row in cn_rows], [row["peak_max_speed"] for row in cn_rows], marker="o")
        plt.xlabel("Cn")
        plt.ylabel("peak spurious current")
        plt.title("Phase 3 spurious current vs Cn")
        plt.tight_layout()
        plt.savefig(figures_root / "spurious_current_vs_cn.png", dpi=200)
        plt.close()

    contour_rows = [
        row
        for row in summaries
        if row["name"] in {"static_droplet_64_cn03", "static_droplet_96_cn03", "static_droplet_128_cn03"}
    ]
    if contour_rows:
        plt.figure(figsize=(6, 6))
        handles = []
        for row in contour_rows:
            field = read_field(data_root / row["name"] / "final_cell_fields.csv")
            x = reshape_field(field, "x", row["nx"], row["ny"])
            y = reshape_field(field, "y", row["nx"], row["ny"])
            c = reshape_field(field, "c", row["nx"], row["ny"])
            contour = plt.contour(x, y, c, levels=[0.5], linewidths=1.3)
            color = contour.get_edgecolor()[0]
            handles.append(Line2D([0], [0], color=color, linewidth=1.3, label=row["name"]))
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend(handles=handles)
        plt.gca().set_aspect("equal")
        plt.title("Phase 3 C=0.5 contour comparison")
        plt.tight_layout()
        plt.savefig(figures_root / "droplet_contour_comparison.png", dpi=200)
        plt.close()

    comparison_rows = [row for row in summaries if row["name"] in {"static_droplet_64_cn03", "static_droplet_96_cn03", "static_droplet_128_cn03"}]
    comparison_rows.sort(key=lambda item: item["nx"])
    if comparison_rows:
        styles = [
            dict(color="#1b9e77", marker="s", linestyle="--", linewidth=1.0, markersize=4.0),
            dict(color="#4ea3f1", marker="o", linestyle="--", linewidth=1.0, markersize=4.0),
            dict(color="#c07a00", marker="^", linestyle="--", linewidth=1.0, markersize=4.0),
            dict(color="#8a2be2", marker="v", linestyle="--", linewidth=1.0, markersize=4.0),
        ]

        plt.figure(figsize=(7.2, 4.8))
        handles = []
        plateau_level = None
        x_limits = None
        centerline_half_width = None
        for idx, row in enumerate(comparison_rows):
            cfg = read_config(cases_root / f"{row['name']}.cfg")
            lx = float(cfg.get("lx", "1.0"))
            interface_center_x = float(cfg.get("interface_center_x", "0.5"))
            interface_radius = float(cfg.get("interface_radius", "0.0"))
            profile = np.genfromtxt(data_root / row["name"] / "pressure_profile.csv", delimiter=",", names=True)
            x_center = centered_x_coordinate(profile, interface_center_x)
            p_shift = np.asarray(profile["pressure"]) - outside_reference_pressure(profile)
            style = styles[idx % len(styles)]
            line = plt.plot(
                x_center,
                p_shift,
                markevery=max(1, len(x_center) // 24),
                label=fr"$R/h={rh_label(interface_radius, row['nx'], lx):.2f}$",
                **style,
            )[0]
            handles.append(line)
            plateau_level = row["laplace_pressure_jump_estimate"]
            centerline_half_width = interface_radius
            x_limits = (np.min(x_center), np.max(x_center))

        if plateau_level is not None and x_limits is not None:
            theory = plt.hlines(
                plateau_level,
                x_limits[0],
                x_limits[1],
                colors="0.25",
                linewidth=1.1,
                label=fr"theory $\Delta p={plateau_level:.4f}$",
            )
            handles.insert(0, theory)
            if centerline_half_width is not None:
                plt.vlines(
                    [-centerline_half_width, centerline_half_width],
                    0.0,
                    plateau_level,
                    colors="0.6",
                    linewidth=0.8,
                    linestyles=":",
                )

        plt.xlabel(r"$x-x_c$")
        plt.ylabel("Pressure")
        plt.title("Phase 3 pressure section comparison")
        plt.legend(handles=handles, frameon=False, loc="best")
        plt.tight_layout()
        plt.savefig(figures_root / "pressure_profile_comparison_cn03.png", dpi=220)
        plt.close()

        plt.figure(figsize=(7.2, 4.8))
        handles = []
        ref_handle = None
        for idx, row in enumerate(comparison_rows):
            cfg = read_config(cases_root / f"{row['name']}.cfg")
            lx = float(cfg.get("lx", "1.0"))
            field = read_field(data_root / row["name"] / "final_cell_fields.csv")
            x_center, f_num, f_ref = centerline_surface_tension_profile(field, row, cfg)
            style = styles[idx % len(styles)]
            line = plt.plot(
                x_center,
                f_num,
                markevery=max(1, len(x_center) // 24),
                label=fr"$R/h={rh_label(float(cfg.get('interface_radius', '0.0')), row['nx'], lx):.2f}$",
                **style,
            )[0]
            handles.append(line)
            if ref_handle is None:
                ref_handle = plt.plot(
                    x_center,
                    f_ref,
                    color="0.2",
                    linewidth=1.2,
                    linestyle="-",
                    label=r"reference $\Delta p_{\mathrm{ref}} \partial_x c_{\mathrm{ref}}$",
                )[0]

        if ref_handle is not None:
            handles.insert(0, ref_handle)
        plt.xlabel(r"$x-x_c$")
        plt.ylabel(r"$f_{st,x}$")
        plt.title("Phase 3 surface-tension section comparison")
        plt.legend(handles=handles, frameon=False, loc="best")
        plt.tight_layout()
        plt.savefig(figures_root / "surface_tension_profile_comparison_cn03.png", dpi=220)
        plt.close()

    for family_name, row_key, title in [
        ("fixedcn", "static_droplet_ding_fixedcn_", r"Phase 3 pressure section comparison, fixed $Cn=0.01$"),
        ("ehalfh", "static_droplet_ding_ehalfh_", r"Phase 3 pressure section comparison, $e=0.5h$"),
    ]:
        family_rows = [row for row in summaries if row["name"].startswith(row_key)]
        family_rows.sort(key=lambda item: item["nx"])
        if family_rows:
            styles = [
                dict(color="#1b9e77", marker="s", linestyle="--", linewidth=1.0, markersize=4.0),
                dict(color="#4ea3f1", marker="o", linestyle="--", linewidth=1.0, markersize=4.0),
                dict(color="#c07a00", marker="^", linestyle="--", linewidth=1.0, markersize=4.0),
            ]
            plt.figure(figsize=(7.2, 4.8))
            handles = []
            plateau_level = None
            x_limits = None
            centerline_half_width = None
            for idx, row in enumerate(family_rows):
                cfg = read_config(cases_root / f"{row['name']}.cfg")
                lx = float(cfg.get("lx", "1.0"))
                interface_center_x = float(cfg.get("interface_center_x", "0.5"))
                interface_radius = float(cfg.get("interface_radius", "0.0"))
                profile = np.genfromtxt(data_root / row["name"] / "pressure_profile.csv", delimiter=",", names=True)
                x_center = centered_x_coordinate(profile, interface_center_x)
                p_shift = np.asarray(profile["pressure"]) - outside_reference_pressure(profile)
                style = styles[idx % len(styles)]
                line = plt.plot(
                    x_center,
                    p_shift,
                    markevery=max(1, len(x_center) // 24),
                    label=fr"$R/h={rh_label(interface_radius, row['nx'], lx):.2f}$",
                    **style,
                )[0]
                handles.append(line)
                plateau_level = row["laplace_pressure_jump_estimate"]
                centerline_half_width = interface_radius
                x_limits = (np.min(x_center), np.max(x_center))

            if plateau_level is not None and x_limits is not None:
                theory = plt.hlines(
                    plateau_level,
                    x_limits[0],
                    x_limits[1],
                    colors="0.25",
                    linewidth=1.1,
                    label=fr"theory $\Delta p={plateau_level:.4f}$",
                )
                handles.insert(0, theory)
                if centerline_half_width is not None:
                    plt.vlines(
                        [-centerline_half_width, centerline_half_width],
                        0.0,
                        plateau_level,
                        colors="0.6",
                        linewidth=0.8,
                        linestyles=":",
                    )

            plt.xlabel(r"$x-x_c$")
            plt.ylabel("Pressure")
            plt.title(title)
            plt.legend(handles=handles, frameon=False, loc="best")
            plt.tight_layout()
            plt.savefig(figures_root / f"pressure_profile_comparison_{family_name}.png", dpi=220)
            plt.close()

            h = np.array([1.0 / row["nx"] for row in family_rows])
            peak_speed = np.array([row["peak_max_speed"] for row in family_rows])
            pressure_rel = np.array(
                [abs_rel_error(row["pressure_jump"], row["laplace_pressure_jump_estimate"])[1] for row in family_rows]
            )

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].loglog(h, peak_speed, marker="o")
            axes[0].invert_xaxis()
            axes[0].set_xlabel("h")
            axes[0].set_ylabel("peak spurious current")
            axes[0].set_title(f"{family_name}: spurious current")
            axes[1].semilogx(h, np.abs(pressure_rel), marker="o")
            axes[1].invert_xaxis()
            axes[1].set_xlabel("h")
            axes[1].set_ylabel("|relative pressure-jump error|")
            axes[1].set_title(f"{family_name}: pressure jump error")
            fig.tight_layout()
            fig.savefig(figures_root / f"ding_family_metrics_{family_name}.png", dpi=220)
            plt.close(fig)

            plt.figure(figsize=(7.2, 4.8))
            handles = []
            ref_handle = None
            for idx, row in enumerate(family_rows):
                cfg = read_config(cases_root / f"{row['name']}.cfg")
                lx = float(cfg.get("lx", "1.0"))
                field = read_field(data_root / row["name"] / "final_cell_fields.csv")
                x_center, f_num, f_ref = centerline_surface_tension_profile(field, row, cfg)
                style = styles[idx % len(styles)]
                line = plt.plot(
                    x_center,
                    f_num,
                    markevery=max(1, len(x_center) // 24),
                    label=fr"$R/h={rh_label(float(cfg.get('interface_radius', '0.0')), row['nx'], lx):.2f}$",
                    **style,
                )[0]
                handles.append(line)
                if ref_handle is None:
                    ref_handle = plt.plot(
                        x_center,
                        f_ref,
                        color="0.2",
                        linewidth=1.2,
                        linestyle="-",
                        label=r"reference $\Delta p_{\mathrm{ref}} \partial_x c_{\mathrm{ref}}$",
                    )[0]

            if ref_handle is not None:
                handles.insert(0, ref_handle)
            plt.xlabel(r"$x-x_c$")
            plt.ylabel(r"$f_{st,x}$")
            plt.title(f"Phase 3 surface-tension section comparison, {family_name}")
            plt.legend(handles=handles, frameon=False, loc="best")
            plt.tight_layout()
            plt.savefig(figures_root / f"surface_tension_profile_comparison_{family_name}.png", dpi=220)
            plt.close()


if __name__ == "__main__":
    main()
