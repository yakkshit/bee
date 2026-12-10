"""
Temperature-Faceted Individual Bee Consumption Boxplot Module.
Implements multi-panel (faceted by Temperature: e.g., 20°C, 25°C, 30°C, 35°C, Room Temp)
boxplots overlaid with jittered individual bee data points (1 dot = 1 bee),
pesticide treatments & controls on the X-axis, food consumption (µL/bee) on the Y-axis,
and a clean horizontal bottom legend.
"""
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


# Publication palette inspired by the reference figure (teal, burnt orange, slate blue, amber, crimson, purple, cyan, olive)
FACET_PALETTE = [
    "#1b7862",  # Deep Teal (matches left box in reference)
    "#b85d19",  # Burnt Orange (matches right box in reference)
    "#2563eb",  # Royal Blue
    "#dc2626",  # Crimson Red
    "#7c3aed",  # Violet
    "#0891b2",  # Cyan
    "#ca8a04",  # Ochre Gold
    "#be185d",  # Magenta
    "#475569",  # Slate
    "#15803d",  # Forest Green
]


def classify_temperature_panel(temp_val, mode="auto_bins"):
    """
    Maps a numeric incubator temperature (°C) to a clean facet panel label.
    - mode == 'auto_bins': Groups into standard bioassay temperature panels:
      20°C (<22°C), Room Temp / 25°C (22–27°C), 30°C (27–32.5°C), 35°C (>=32.5°C).
    - mode == 'exact_rounded': Rounds to nearest 1°C (e.g. '24°C', '25°C', '30°C').
    """
    if temp_val is None or (isinstance(temp_val, float) and np.isnan(temp_val)):
        return "Unknown Temp"
    t = float(temp_val)
    if mode == "exact_rounded":
        return f"{int(round(t))}°C"
    # Standard protocol bins: 20, 25/RT, 30, 35
    if t < 22.0:
        return "20°C"
    elif t < 27.0:
        return "25°C / Room Temp" if abs(t - 25.0) > 1.2 else "25°C"
    elif t < 32.5:
        return "30°C"
    else:
        return "35°C"


def _panel_sort_key(label):
    """Sorts temperature panels numerically (20°C -> 25°C -> 30°C -> 35°C), then Room Temp / text."""
    import re
    s = str(label).strip()
    if "room" in s.lower():
        return (1, 0.0, s)
    m = re.search(r"(-?\d+(?:\.\d+)?)", s)
    if m:
        return (0, float(m.group(1)), s)
    return (2, 0.0, s)


def resolve_condition_panel(condition_val, fallback_temp_c, temp_mode="auto_bins"):
    """
    Resolves the thermal panel label prioritizing the user's `condition` column:
      - 'R', 'r', 'room', 'room temp', 'room temperature', 'rt', 'ambient' -> 'Room Temp'
      - Numeric values (e.g. '20', '20°C', '30 C', '35') -> '20°C', '30°C', '35°C'
      - If condition is blank/missing, falls back to incubator Temp (°C).
    """
    import re
    if temp_mode == "single_panel":
        return "All Temperatures Combined"

    c_str = "" if condition_val is None else str(condition_val).strip()
    if c_str and c_str.lower() not in ["nan", "none", "null", "", "-", "--", "—", "n/a", "na"]:
        c_low = c_str.lower()
        if c_low in {"r", "rt", "room", "room temp", "room temperature", "room_temp", "roomtemp", "ambient"} or "room" in c_low:
            return "Room Temp"
        m = re.search(r"(-?\d+(?:\.\d+)?)", c_str)
        if m:
            num = float(m.group(1))
            if abs(num - round(num)) < 1e-6:
                return f"{int(round(num))}°C"
            return f"{num:g}°C"
        return c_str

    return classify_temperature_panel(fallback_temp_c, mode=temp_mode)


def _extract_batch_condition(b):
    """Finds the condition string from batch dict or its metadata."""
    c_val = b.get("condition", "")
    if c_val and str(c_val).strip():
        return str(c_val).strip()
    meta = b.get("metadata", {}) or {}
    for k, v in meta.items():
        if str(k).strip().lower() in ["condition", "conditon", "temp_condition", "thermal_condition"]:
            if v and str(v).strip():
                return str(v).strip()
    return ""


def extract_individual_bee_consumption_df(batches_with_cons, label_mode="Key / Display Name", temp_mode="auto_bins"):
    """
    Extracts a tidy DataFrame where each row is ONE individual bee from processed_batches,
    containing:
      - bee_id
      - treatment (X-axis category)
      - temp_c (numeric °C)
      - temp_panel (Facet panel label)
      - temp_treatment (TempTreatment metadata if present)
      - dataset_label (Cohort/File display name)
      - mean_cons (µL/bee/day while alive)
      - total_cons (µL/bee total while alive)
      - mean_tcons (µL/bee/day of TCons if present)
      - total_tcons (µL/bee total TCons if present)
      - status_label ('Survived (Censored)' or 'Deceased')
    """
    rows = []
    for b in batches_with_cons:
        b_bees = b.get("individual_bees")
        if b_bees is None or (isinstance(b_bees, pd.DataFrame) and b_bees.empty):
            continue

        if label_mode == "Treatment Solution (Code)":
            t_lbl = b.get("code_name") or b.get("cohort_name") or b.get("name", "Cohort")
        elif label_mode == "File Name":
            raw_fn = str(b.get("filename") or b.get("orig_name") or b.get("name", "Dataset")).replace("\\", "/").split("/")[-1]
            t_lbl = raw_fn.rsplit(".", 1)[0] if "." in raw_fn else raw_fn
        else:
            # Strict rule: use key if non-empty, otherwise use exact file name stem
            k_val = str(b.get("key", "") or "").strip()
            if k_val and k_val.lower() not in ["nan", "none", ""]:
                t_lbl = k_val
            else:
                raw_fn = str(b.get("filename") or b.get("orig_name") or b.get("name", "Dataset")).replace("\\", "/").split("/")[-1]
                t_lbl = raw_fn.rsplit(".", 1)[0] if "." in raw_fn else raw_fn

        # Determine treatment name (standardized treatment or key)
        raw_treat = b.get("treatment") or b.get("code_name") or t_lbl
        if isinstance(raw_treat, str) and raw_treat.strip().lower() in ["", "batch", "nan", "none"]:
            raw_treat = t_lbl

        # Compute shared treatment group: key if filled, else shared trailing letter (e.g. 'A' from FM_261203_04A)
        import re as _re
        k_raw = str(b.get("key", "") or "").strip()
        if k_raw and k_raw.lower() not in ["nan", "none", ""]:
            treat_group = k_raw
        else:
            raw_fn = str(b.get("filename") or b.get("orig_name") or b.get("name", "Dataset")).replace("\\", "/").split("/")[-1]
            stem = raw_fn.rsplit(".", 1)[0] if "." in raw_fn else raw_fn
            m_let = _re.search(r"([A-Za-z])$", stem)
            treat_group = f"Treatment {m_let.group(1).upper()}" if m_let else stem

        meta = b.get("metadata", {}) or {}
        temp_treat_meta = meta.get("TempTreatment", "")
        batch_condition = _extract_batch_condition(b)
        has_tcons = bool(b.get("has_tconsumption", False))
        tcons_matrix = b.get("tcons_matrix", [])

        if isinstance(b_bees, pd.DataFrame):
            bee_iter = b_bees.to_dict("records")
        else:
            bee_iter = list(b_bees)

        for idx_b, bee in enumerate(bee_iter):
            temp_c = bee.get("temp", b.get("temp_val", 25.0))
            try:
                temp_c = float(temp_c)
            except Exception:
                temp_c = 25.0
            if np.isnan(temp_c):
                temp_c = 25.0

            if temp_mode == "temp_treatment" and temp_treat_meta:
                panel_lbl = str(temp_treat_meta)
            elif temp_mode == "single_panel":
                panel_lbl = "All Temperatures Combined"
            else:
                panel_lbl = resolve_condition_panel(batch_condition, temp_c, temp_mode=temp_mode)

            mean_c = float(bee.get("mean_consumption", 0.0))
            tot_c = float(bee.get("total_consumption", 0.0))

            # Optional TCons extraction for the same bee
            mean_tc = 0.0
            tot_tc = 0.0
            if has_tcons and idx_b < len(tcons_matrix):
                tc_vals = tcons_matrix[idx_b]
                if tc_vals:
                    tot_tc = float(np.sum(tc_vals))
                    mean_tc = float(np.mean(tc_vals))

            ev = int(bee.get("event", 0))
            status_lbl = "Deceased" if ev == 1 else "Survived (Censored)"

            rows.append({
                "bee_id": bee.get("bee_id", f"Bee {idx_b + 1}"),
                "treatment": str(t_lbl),
                "treatment_group": str(treat_group),
                "raw_treatment": str(raw_treat),
                "dataset_label": str(t_lbl),
                "temp_c": temp_c,
                "temp_panel": panel_lbl,
                "temp_treatment": str(temp_treat_meta) if temp_treat_meta else panel_lbl,
                "mean_cons": mean_c,
                "total_cons": tot_c,
                "mean_tcons": mean_tc,
                "total_tcons": tot_tc,
                "status_label": status_lbl,
                "has_tcons": has_tcons,
            })

    return pd.DataFrame(rows)


def generate_faceted_bee_consumption_boxplot(
    df_bees,
    y_col="mean_cons",
    y_label="Food Consumption (µL / bee / day)",
    x_col="treatment",
    panel_col="temp_panel",
    hue_col=None,
    show_ref_line=True,
    ref_line_val=None,
    ref_line_label=None,
    dpi=130,
):
    """
    Renders a multi-panel faceted boxplot + jittered individual bee scatter plot
    matching the publication style of the professor's reference figure:
      - Panels across the top (e.g., 20°C | 25°C | 30°C | 35°C)
      - X-axis: Pesticide treatments & controls
      - Y-axis: Food consumption (µL / bee)
      - Each dot: 1 individual bee (horizontally jittered)
      - Bottom horizontal legend
    """
    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=dpi)
        ax.text(0.5, 0.5, "No individual bee consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    panels = sorted(df_bees[panel_col].unique().tolist(), key=_panel_sort_key)
    x_categories = list(dict.fromkeys(df_bees[x_col].tolist()))
    # Put control / sucrose cohorts first on the X-axis if present
    ctrl_cats = [c for c in x_categories if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in x_categories if c not in ctrl_cats]
    x_categories = ctrl_cats + other_cats

    if hue_col and hue_col in df_bees.columns:
        hue_levels = list(dict.fromkeys(df_bees[hue_col].tolist()))
    else:
        hue_col = None
        hue_levels = [None]

    n_panels = max(1, len(panels))
    # Determine per-panel X-categories (only treatments that have data in that panel)
    panel_x_cats = {}
    max_panel_x = 1
    for p_name in panels:
        df_p_tmp = df_bees[df_bees[panel_col] == p_name]
        p_cats = [c for c in x_categories if not df_p_tmp[df_p_tmp[x_col] == c].empty]
        panel_x_cats[p_name] = p_cats if p_cats else x_categories
        max_panel_x = max(max_panel_x, len(panel_x_cats[p_name]))

    n_x = max_panel_x
    n_hue = max(1, len(hue_levels))

    # Legend items & rows
    n_leg_items = len(hue_levels) if hue_col is not None else len(x_categories)
    if show_ref_line and ref_line_val is not None and ref_line_label:
        n_leg_items += 1
    n_leg_cols = min(max(1, n_leg_items), 5)
    n_leg_rows = int(np.ceil(n_leg_items / n_leg_cols)) if n_leg_items > 0 else 1

    # Dynamic sizing so panels, rotated X-labels, and multi-row legend never collide
    per_panel_w = max(3.8, min(7.0, 0.95 * n_x + 1.4))
    fig_w = max(9.5, min(20.0, per_panel_w * n_panels + 1.2))
    has_long_x = any(len(str(c)) > 9 for c in x_categories) or n_x > 3
    fig_h = 5.4 + (0.45 if has_long_x else 0.0) + 0.34 * max(0, n_leg_rows - 1)

    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h), sharey=True, dpi=dpi, squeeze=False)
    axes_flat = axes[0]

    # Determine Y-limits with comfortable headroom
    all_y = pd.to_numeric(df_bees[y_col], errors="coerce").dropna().values
    y_max_data = float(np.max(all_y)) if len(all_y) > 0 else 20.0
    if ref_line_val is not None:
        y_max_data = max(y_max_data, float(ref_line_val))
    y_top = max(1.0, y_max_data * 1.12)

    # Color mapping
    if hue_col is not None:
        color_map = {h: FACET_PALETTE[i % len(FACET_PALETTE)] for i, h in enumerate(hue_levels)}
    else:
        color_map = {c: FACET_PALETTE[i % len(FACET_PALETTE)] for i, c in enumerate(x_categories)}

    rng = np.random.default_rng(42)

    # Compute dodged box width & offsets
    group_span = 0.72
    box_w = (group_span / n_hue) * 0.82 if n_hue > 1 else 0.52

    for p_idx, panel_name in enumerate(panels):
        ax = axes_flat[p_idx]
        df_p = df_bees[df_bees[panel_col] == panel_name]
        p_cats = panel_x_cats[panel_name]
        n_px = len(p_cats)

        # Clean light ggplot2-inspired grid & subtle border
        ax.set_facecolor("#ffffff")
        ax.grid(True, which="major", axis="both", linestyle="-", linewidth=0.7, color="#e2e8f0", zorder=1)
        for spine_name in ["top", "right", "left", "bottom"]:
            ax.spines[spine_name].set_color("#cbd5e1")
            ax.spines[spine_name].set_linewidth(0.9)

        # Optional reference dashed line across all panels (like the dashed line in the reference figure)
        if show_ref_line and ref_line_val is not None:
            ax.axhline(
                float(ref_line_val),
                color="#b91c1c",
                linestyle=(0, (4, 3)),
                linewidth=1.35,
                alpha=0.85,
                zorder=2,
            )

        for x_idx, x_cat in enumerate(p_cats):
            df_px = df_p[df_p[x_col] == x_cat]
            for h_idx, h_val in enumerate(hue_levels):
                if hue_col is not None:
                    df_cell = df_px[df_px[hue_col] == h_val]
                    col = color_map[h_val]
                else:
                    df_cell = df_px
                    col = color_map[x_cat]

                vals = pd.to_numeric(df_cell[y_col], errors="coerce").dropna().values
                if len(vals) == 0:
                    continue

                if n_hue > 1:
                    offset = -group_span / 2.0 + (h_idx + 0.5) * (group_span / n_hue)
                else:
                    offset = 0.0
                pos = x_idx + offset

                # Boxplot (transparent fill + solid border + bold median, matching reference image)
                bp = ax.boxplot(
                    [vals],
                    positions=[pos],
                    widths=box_w,
                    patch_artist=True,
                    showfliers=False,
                    manage_ticks=False,
                    zorder=3,
                )
                for patch in bp["boxes"]:
                    patch.set_facecolor(col)
                    patch.set_alpha(0.24)
                    patch.set_edgecolor(col)
                    patch.set_linewidth(1.45)
                for med in bp["medians"]:
                    med.set_color(col)
                    med.set_linewidth(2.3)
                for whisk in bp["whiskers"]:
                    whisk.set_color(col)
                    whisk.set_linewidth(1.3)
                for cap in bp["caps"]:
                    cap.set_color(col)
                    cap.set_linewidth(1.3)

                # Individual bee dots (each dot = 1 bee) with controlled horizontal jitter
                jitter_spread = box_w * 0.24
                x_jit = pos + rng.uniform(-jitter_spread, jitter_spread, size=len(vals))
                ax.scatter(
                    x_jit,
                    vals,
                    s=24,
                    color=col,
                    alpha=0.72,
                    edgecolors=col,
                    linewidths=0.55,
                    zorder=4,
                )

        ax.set_title(str(panel_name), fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
        ax.set_xticks(np.arange(n_px))
        rot_angle = 35 if n_px > 3 or max((len(str(c)) for c in p_cats), default=0) > 9 else 0
        ha_align = "right" if rot_angle > 0 else "center"
        ax.set_xticklabels(p_cats, rotation=rot_angle, ha=ha_align, fontsize=9.2, fontweight="bold", color="#1e293b")
        ax.set_xlim(-0.55, n_px - 0.45)
        ax.set_ylim(-0.03 * y_top, y_top)
        ax.tick_params(axis="y", labelsize=9.5, colors="#334155")

        if p_idx == 0:
            ax.set_ylabel(y_label, fontsize=11.5, fontweight="bold", color="#0f172a", labelpad=8)

    # Bottom horizontal legend (matching the Baetidae / Leptophlebiidae style in the reference figure)
    legend_handles = []
    if hue_col is not None:
        for h_val in hue_levels:
            col = color_map[h_val]
            legend_handles.append(
                mpatches.Patch(facecolor=col, edgecolor=col, alpha=0.55, linewidth=1.4, label=str(h_val))
            )
    else:
        for x_cat in x_categories:
            col = color_map[x_cat]
            legend_handles.append(
                mpatches.Patch(facecolor=col, edgecolor=col, alpha=0.55, linewidth=1.4, label=str(x_cat))
            )

    if show_ref_line and ref_line_val is not None and ref_line_label:
        legend_handles.append(
            Line2D([0], [0], color="#b91c1c", linestyle=(0, (4, 3)), linewidth=1.4, label=ref_line_label)
        )

    x_label_space = 0.20 if has_long_x else 0.11
    leg_space = 0.055 * n_leg_rows + 0.03
    bottom_margin = min(0.46, x_label_space + leg_space)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=bottom_margin, wspace=0.06)

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.015),
            ncol=n_leg_cols,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#e2e8f0",
            fontsize=9.2,
            handlelength=1.4,
            columnspacing=1.4,
        )

    return fig





# Distinct marker shapes matching the Frontiers reference figure (diamond, triangle, circle, square, inverted triangle, pentagon, star)
POINTRANGE_MARKERS = ["D", "^", "o", "s", "v", "P", "X", "*"]
POINTRANGE_PALETTE = [
    "#e16a5c",  # Coral Red (W0.S0)
    "#6da32f",  # Olive Green (W1.S0)
    "#0ea5a4",  # Teal Cyan (W0.S1)
    "#9b4dca",  # Vivid Purple (W1.S1)
    "#2563eb",  # Royal Blue
    "#d97706",  # Amber
    "#db2777",  # Pink
    "#334155",  # Dark Slate
]


def generate_temp_pesticide_pointrange_plot(
    df_bees,
    y_col="mean_cons",
    y_label="Mean Food Consumption (µL / bee / day)",
    x_col="temp_panel",
    hue_col="treatment",
    err_mode="SEM",
    connect_lines=False,
    dpi=130,
):
    """
    Renders the Frontiers-style Temperature x Pesticide Concentration Point-Range Plot:
      - X-axis: Temperature (°C)
      - Y-axis: Mean Food Consumption (µL / bee)
      - Color & Marker Shape: Pesticide treatments / concentrations (including controls)
      - Error Bars: ±1 SEM, ±1 SD, or 95% CI
      - Right-side Legend titled 'Pesticide / Treatment'
    """
    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=dpi)
        ax.text(0.5, 0.5, "No consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    temps = sorted(df_bees[x_col].unique().tolist(), key=_panel_sort_key)
    treats = list(dict.fromkeys(df_bees[hue_col].tolist()))
    # Order controls first, then treatments
    ctrl_cats = [c for c in treats if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in treats if c not in ctrl_cats]
    treats = ctrl_cats + other_cats

    n_temps = max(1, len(temps))
    n_treats = max(1, len(treats))

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=dpi)
    ax.set_facecolor("#f8fafc")
    ax.grid(False)

    for spine_name in ["top", "right", "left", "bottom"]:
        ax.spines[spine_name].set_color("#1e293b")
        ax.spines[spine_name].set_linewidth(1.15)

    # Dodge width across treatments at each temperature tick
    dodge_span = min(0.45, 0.09 * n_treats) if n_treats > 1 else 0.0
    x_base = np.arange(n_temps, dtype=float)

    legend_handles = []
    for t_idx, treat in enumerate(treats):
        col = POINTRANGE_PALETTE[t_idx % len(POINTRANGE_PALETTE)]
        marker = POINTRANGE_MARKERS[t_idx % len(POINTRANGE_MARKERS)]

        if n_treats > 1:
            offset = -dodge_span / 2.0 + (t_idx + 0.5) * (dodge_span / n_treats)
        else:
            offset = 0.0

        xs_plot = []
        ys_mean = []
        ys_err = []

        for x_i, temp_lbl in enumerate(temps):
            sub = df_bees[(df_bees[x_col] == temp_lbl) & (df_bees[hue_col] == treat)]
            vals = pd.to_numeric(sub[y_col], errors="coerce").dropna().values
            if len(vals) == 0:
                continue
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            sem = float(sd / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            if err_mode == "SD":
                err = sd
            elif err_mode == "95% CI":
                err = 1.96 * sem
            else:
                err = sem

            xs_plot.append(x_base[x_i] + offset)
            ys_mean.append(m)
            ys_err.append(err)

        if xs_plot:
            if connect_lines and len(xs_plot) >= 2:
                ax.plot(xs_plot, ys_mean, color=col, linewidth=1.6, alpha=0.65, linestyle="--", zorder=2)

            ax.errorbar(
                xs_plot,
                ys_mean,
                yerr=ys_err,
                fmt=marker,
                color=col,
                ecolor=col,
                elinewidth=2.3,
                capsize=0,
                markersize=9.5,
                markeredgecolor=col,
                markerfacecolor=col,
                zorder=4,
            )

        legend_handles.append(
            Line2D(
                [0], [0],
                color=col,
                marker=marker,
                linestyle="-",
                linewidth=2.0,
                markersize=8.5,
                markerfacecolor=col,
                markeredgecolor=col,
                label=str(treat),
            )
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels([str(t).replace("°C", "") if str(t).endswith("°C") and "Room" not in str(t) else str(t) for t in temps], fontsize=11.5, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Temperature (°C)", fontsize=13.5, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_ylabel(y_label, fontsize=13.0, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_xlim(-0.55, n_temps - 0.45)
    ax.tick_params(axis="both", which="major", labelsize=11, colors="#0f172a", length=5, width=1.1)

    err_tag = "± 1 SEM" if err_mode == "SEM" else ("± 1 SD" if err_mode == "SD" else "95% CI")
    ax.set_title(f"Temperature × Pesticide Treatment Effect ({err_tag})", fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)

    n_leg_cols = 2 if len(legend_handles) > 8 else 1
    right_m = 0.64 if n_leg_cols == 2 else 0.72
    fig.subplots_adjust(left=0.12, right=right_m, top=0.90, bottom=0.15)
    ax.legend(
        handles=legend_handles,
        title="Pesticide /\nTreatment",
        title_fontsize=11.0,
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),
        ncol=n_leg_cols,
        frameon=False,
        fontsize=9.5 if n_leg_cols == 2 else 10.5,
        labelspacing=0.75 if n_leg_cols == 2 else 0.9,
        handletextpad=0.6,
        columnspacing=1.0,
    )

    return fig





VIOLIN_PALETTE = [
    "#4c3f91",  # Deep Indigo/Purple (Foragers style)
    "#0ea5e9",  # Bright Cyan Blue (Recently Settled style)
    "#8fb3c9",  # Muted Slate Blue (Agriculturalists style)
    "#f4a261",  # Soft Peach/Amber (Expats style)
    "#a42424",  # Deep Crimson (American Industrial style)
    "#1b7862",  # Deep Teal
    "#6da32f",  # Olive Green
    "#be185d",  # Magenta
]


def generate_temp_faceted_violin_plot(
    df_bees,
    y_col="mean_cons",
    y_label="Food Consumption (µL / bee / day)",
    x_col="treatment",
    panel_col="temp_panel",
    show_sig_brackets=True,
    dpi=130,
):
    """
    Renders a ggplot2-inspired multi-panel Violin + Inner Mini-Boxplot + Jittered Individual Bee Dots plot:
      - Separate panels for each Temperature (with gray facet strip headers)
      - Distinct fill color per Pesticide Treatment / Control
      - Violin distribution shape + narrow inner white boxplot
      - Individual jittered dots (1 dot = 1 bee)
      - Optional pairwise Mann-Whitney U significance brackets (*, **, ***)
    """
    import scipy.stats as sp_stats

    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=dpi)
        ax.text(0.5, 0.5, "No individual bee consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    panels = sorted(df_bees[panel_col].unique().tolist(), key=_panel_sort_key)
    x_categories = list(dict.fromkeys(df_bees[x_col].tolist()))
    ctrl_cats = [c for c in x_categories if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in x_categories if c not in ctrl_cats]
    x_categories = ctrl_cats + other_cats

    n_panels = max(1, len(panels))
    panel_x_cats = {}
    max_panel_x = 1
    for p_name in panels:
        df_p_tmp = df_bees[df_bees[panel_col] == p_name]
        p_cats = [c for c in x_categories if not df_p_tmp[df_p_tmp[x_col] == c].empty]
        panel_x_cats[p_name] = p_cats if p_cats else x_categories
        max_panel_x = max(max_panel_x, len(panel_x_cats[p_name]))

    n_x = max_panel_x
    n_leg_cols = min(max(1, len(x_categories)), 5)
    n_leg_rows = int(np.ceil(len(x_categories) / n_leg_cols)) if x_categories else 1

    per_panel_w = max(4.0, min(7.2, 1.05 * n_x + 1.4))
    fig_w = max(9.5, min(20.0, per_panel_w * n_panels + 1.2))
    fig_h = 5.6 + 0.35 * max(0, n_leg_rows - 1)

    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h), sharey=True, dpi=dpi, squeeze=False)
    axes_flat = axes[0]

    all_y = pd.to_numeric(df_bees[y_col], errors="coerce").dropna().values
    y_min_data = float(np.min(all_y)) if len(all_y) > 0 else 0.0
    y_max_data = float(np.max(all_y)) if len(all_y) > 0 else 20.0
    y_span = max(1.0, y_max_data - y_min_data)

    color_map = {c: VIOLIN_PALETTE[i % len(VIOLIN_PALETTE)] for i, c in enumerate(x_categories)}
    rng = np.random.default_rng(99)

    max_brackets_across_panels = 0
    panel_sig_pairs = {}

    if show_sig_brackets and n_x >= 2:
        for panel_name in panels:
            df_p = df_bees[df_bees[panel_col] == panel_name]
            sig_list = []
            # Compare reference control (idx 0) vs others, or all pairs if <= 4 treatments
            pairs_to_test = []
            if n_x <= 4:
                for i in range(n_x):
                    for j in range(i + 1, n_x):
                        pairs_to_test.append((i, j))
            else:
                for j in range(1, n_x):
                    pairs_to_test.append((0, j))

            raw_pvals = []
            valid_pairs = []
            for i, j in pairs_to_test:
                v1 = pd.to_numeric(df_p[df_p[x_col] == x_categories[i]][y_col], errors="coerce").dropna().values
                v2 = pd.to_numeric(df_p[df_p[x_col] == x_categories[j]][y_col], errors="coerce").dropna().values
                if len(v1) >= 3 and len(v2) >= 3 and (np.std(v1) > 0 or np.std(v2) > 0):
                    try:
                        _, p_u = sp_stats.mannwhitneyu(v1, v2, alternative="two-sided")
                        raw_pvals.append(float(p_u))
                        valid_pairs.append((i, j))
                    except Exception:
                        pass

            m_tests = max(1, len(raw_pvals))
            for (i, j), p_u in zip(valid_pairs, raw_pvals):
                p_adj = min(1.0, p_u * m_tests)  # Bonferroni adjustment within panel
                if p_adj < 0.001:
                    sig_list.append((i, j, "***"))
                elif p_adj < 0.01:
                    sig_list.append((i, j, "**"))
                elif p_adj < 0.05:
                    sig_list.append((i, j, "*"))
            # Cap at 4 brackets per panel so layout stays clean
            sig_list = sig_list[:4]
            panel_sig_pairs[panel_name] = sig_list
            max_brackets_across_panels = max(max_brackets_across_panels, len(sig_list))

    y_bottom = min(0.0, y_min_data - 0.05 * y_span)
    extra_top = 0.09 * y_span * max(1, max_brackets_across_panels) if max_brackets_across_panels > 0 else 0.06 * y_span
    y_top = y_max_data + extra_top + 0.06 * y_span

    for p_idx, panel_name in enumerate(panels):
        ax = axes_flat[p_idx]
        df_p = df_bees[df_bees[panel_col] == panel_name]
        p_cats = panel_x_cats[panel_name]
        n_px = len(p_cats)

        # Classic ggplot2 gray panel + crisp white gridlines
        ax.set_facecolor("#ebebeb")
        ax.grid(True, which="major", axis="both", linestyle="-", linewidth=1.0, color="#ffffff", zorder=1)
        for spine_name in ["top", "right", "left", "bottom"]:
            ax.spines[spine_name].set_color("#cbd5e1")
            ax.spines[spine_name].set_linewidth(0.8)

        for x_idx, x_cat in enumerate(p_cats):
            vals = pd.to_numeric(df_p[df_p[x_col] == x_cat][y_col], errors="coerce").dropna().values
            if len(vals) == 0:
                continue

            col = color_map[x_cat]

            # 1. Violin distribution shape (only if >= 2 distinct values for KDE)
            if len(vals) >= 3 and np.std(vals) > 1e-6:
                vp = ax.violinplot(
                    [vals],
                    positions=[x_idx],
                    widths=0.72,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                )
                for body in vp["bodies"]:
                    body.set_facecolor(col)
                    body.set_edgecolor("#1e293b")
                    body.set_linewidth(1.1)
                    body.set_alpha(0.88)
                    body.set_zorder(2)

            # 2. Inner narrow white boxplot
            bp = ax.boxplot(
                [vals],
                positions=[x_idx],
                widths=0.11,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                zorder=3,
            )
            for patch in bp["boxes"]:
                patch.set_facecolor("#ffffff")
                patch.set_alpha(0.85)
                patch.set_edgecolor("#0f172a")
                patch.set_linewidth(1.0)
            for med in bp["medians"]:
                med.set_color("#0f172a")
                med.set_linewidth(2.0)
            for whisk in bp["whiskers"]:
                whisk.set_color("#0f172a")
                whisk.set_linewidth(1.0)
            for cap in bp["caps"]:
                cap.set_color("#0f172a")
                cap.set_linewidth(1.0)

            # 3. Individual bee dots (dark green/slate dots overlaid on violin)
            x_jit = x_idx + rng.uniform(-0.075, 0.075, size=len(vals))
            ax.scatter(
                x_jit,
                vals,
                s=22,
                color="#14532d",
                alpha=0.82,
                edgecolors="#052e16",
                linewidths=0.4,
                zorder=4,
            )

        # 4. Pairwise significance brackets
        sig_list = panel_sig_pairs.get(panel_name, [])
        for b_idx, (i, j, stars) in enumerate(sig_list):
            y_br = y_max_data + (0.045 + 0.075 * b_idx) * y_span
            h_tick = 0.02 * y_span
            ax.plot([i, i, j, j], [y_br - h_tick, y_br, y_br, y_br - h_tick], color="#0f172a", linewidth=1.2, zorder=5)
            ax.text((i + j) / 2.0, y_br + 0.005 * y_span, stars, ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#0f172a", zorder=5)

        # Facet strip header box (matching ggplot2 gray strip)
        ax.set_title(
            f"  {panel_name}  ",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            pad=8,
            bbox=dict(boxstyle="square,pad=0.35", facecolor="#d9d9d9", edgecolor="#cbd5e1", linewidth=0.8),
        )

        ax.set_xticks(np.arange(n_px))
        ax.set_xticklabels(p_cats, rotation=38, ha="right", fontsize=9.2, fontweight="bold", color="#1e293b")
        ax.set_xlim(-0.55, n_px - 0.45)
        ax.set_ylim(y_bottom, y_top)
        ax.tick_params(axis="y", labelsize=10.0, colors="#1e293b")

        if p_idx == 0:
            ax.set_ylabel(y_label, fontsize=11.5, fontweight="bold", color="#0f172a", labelpad=8)

    # Bottom horizontal legend for treatment colors
    legend_handles = [
        mpatches.Patch(facecolor=color_map[c], edgecolor="#1e293b", linewidth=1.0, alpha=0.88, label=str(c))
        for c in x_categories
    ]
    x_label_space = 0.21 if (any(len(str(c)) > 9 for c in x_categories) or n_x > 3) else 0.14
    leg_space = 0.055 * n_leg_rows + 0.03
    bottom_margin = min(0.46, x_label_space + leg_space)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=bottom_margin, wspace=0.07)

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.015),
            ncol=n_leg_cols,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#e2e8f0",
            fontsize=9.2,
            handlelength=1.4,
            columnspacing=1.4,
        )

    return fig





def _bee_sort_key(bee_id_str):
    """Sorts 'Bee 1' / 'B1' .. 'Bee 14' / 'B14' numerically."""
    import re
    m = re.search(r"(\d+)", str(bee_id_str))
    return (0, int(m.group(1)), str(bee_id_str)) if m else (1, 0, str(bee_id_str))


def _short_bee_label(bee_id_str):
    """Converts 'Bee 1' -> 'B1', 'Bee 14' -> 'B14', preserving custom IDs."""
    import re
    m = re.match(r"^(?:bee\s*|b)(\d+)$", str(bee_id_str).strip(), flags=re.IGNORECASE)
    if m:
        return f"B{m.group(1)}"
    return str(bee_id_str).strip()


def generate_bee_treatment_temp_heatmap(
    df_bees,
    y_col="mean_cons",
    cbar_label="Amount of food consumed (µL / bee / day)",
    show_values=False,
    group_by_treatment=True,
    dpi=130,
):
    """
    Renders the Individual Bee (B1–B14) × Treatment & Temperature Heatmap:
      - Rows: Individual bees (B1 to B14)
      - Columns: Experimental treatments across temperatures (grouped by Temperature)
      - Color intensity: Amount of food consumed (µL/bee)
      - Missing cells: Marked with subtle gray 'X' diagonals matching reference figure
    """
    from matplotlib.colors import LinearSegmentedColormap

    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=dpi)
        ax.text(0.5, 0.5, "No individual bee consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    work = df_bees.copy()
    work["bee_short"] = work["bee_id"].apply(_short_bee_label)
    bee_rows = sorted(work["bee_short"].unique().tolist(), key=_bee_sort_key)

    temps = sorted(work["temp_panel"].unique().tolist(), key=_panel_sort_key)
    group_field = "treatment_group" if (group_by_treatment and "treatment_group" in work.columns) else "treatment"
    treats = sorted(work[group_field].unique().tolist())
    ctrl_cats = [c for c in treats if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in treats if c not in ctrl_cats]
    treats = ctrl_cats + other_cats

    # Build ordered columns: side-by-side by treatment (A: 30°C | RT) OR grouped by temperature
    col_tuples = []
    if group_by_treatment:
        for tr in treats:
            for tp in temps:
                if not work[(work["temp_panel"] == tp) & (work[group_field] == tr)].empty:
                    col_tuples.append((tp, tr))
    else:
        for tp in temps:
            for tr in treats:
                if not work[(work["temp_panel"] == tp) & (work[group_field] == tr)].empty:
                    col_tuples.append((tp, tr))

    n_rows = len(bee_rows)
    n_cols = len(col_tuples)
    if n_rows == 0 or n_cols == 0:
        fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=dpi)
        ax.text(0.5, 0.5, "Insufficient bee × treatment records for heatmap.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    mat = np.full((n_rows, n_cols), np.nan, dtype=float)
    row_idx_map = {b: i for i, b in enumerate(bee_rows)}

    for c_i, (tp, tr) in enumerate(col_tuples):
        sub = work[(work["temp_panel"] == tp) & (work[group_field] == tr)]
        for _, r in sub.iterrows():
            r_i = row_idx_map.get(r["bee_short"])
            if r_i is not None:
                val = pd.to_numeric(r[y_col], errors="coerce")
                if pd.notna(val):
                    mat[r_i, c_i] = float(val)

    # White -> Periwinkle -> Deep Cobalt Blue colormap (matching reference screenshot)
    blue_cmap = LinearSegmentedColormap.from_list(
        "bee_intake_blue",
        ["#f4f4fb", "#c7c5f4", "#7b75e8", "#322cd4", "#0000c8"],
    )
    blue_cmap.set_bad(color="#f8fafc")

    valid_vals = mat[np.isfinite(mat)]
    vmax = float(np.max(valid_vals)) if len(valid_vals) > 0 and np.max(valid_vals) > 0 else 1.0
    vmin = 0.0

    fig_w = max(8.5, min(18.0, 0.85 * n_cols + 3.4))
    fig_h = max(5.8, min(11.0, 0.36 * n_rows + 2.4))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    im = ax.imshow(mat, cmap=blue_cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")

    # Thin cell gridlines + gray X for missing/NaN cells
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    for r_i in range(n_rows):
        for c_i in range(n_cols):
            val = mat[r_i, c_i]
            if np.isnan(val):
                ax.plot([c_i - 0.5, c_i + 0.5], [r_i - 0.5, r_i + 0.5], color="#94a3b8", linewidth=0.9)
                ax.plot([c_i - 0.5, c_i + 0.5], [r_i + 0.5, r_i - 0.5], color="#94a3b8", linewidth=0.9)
            elif show_values:
                txt_col = "#ffffff" if val > 0.55 * vmax else "#0f172a"
                ax.text(c_i, r_i, f"{val:.1f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=txt_col)

    # Bold vertical dividers between groups (treatments when side-by-side, else temperatures)
    div_idx = 1 if group_by_treatment else 0
    if n_cols > 1:
        for c_i in range(1, n_cols):
            if col_tuples[c_i][div_idx] != col_tuples[c_i - 1][div_idx]:
                ax.axvline(c_i - 0.5, color="#0f172a", linewidth=1.8, zorder=4)

    # Bold outer frame matching reference figure
    for spine_name in ["top", "right", "left", "bottom"]:
        ax.spines[spine_name].set_color("#0f172a")
        ax.spines[spine_name].set_linewidth(1.5)

    # Labels
    col_labels = [f"{tr} ({tp})" if len(temps) > 1 else f"{tr}" for tp, tr in col_tuples]
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=9.2, fontweight="bold", color="#0f172a")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(bee_rows, fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.set_ylabel("Individual Bee (B1 – B14)", fontsize=12.0, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_xlabel("Experimental Treatments & Temperatures", fontsize=12.0, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_title("Individual Bee Food Consumption Heatmap (Bees × Treatment × Temperature)", fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)

    # Right Colorbar matching reference style
    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.03)
    cbar.outline.set_edgecolor("#0f172a")
    cbar.outline.set_linewidth(1.2)
    cbar.ax.tick_params(labelsize=9.5, colors="#0f172a")
    cbar.set_label(cbar_label, fontsize=11.0, fontweight="bold", color="#0f172a", labelpad=12)
    cbar.ax.text(1.35, 1.01, "(Highest intake)", transform=cbar.ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
    cbar.ax.text(1.35, -0.01, "(0 µL / No intake)", transform=cbar.ax.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold", color="#334155")

    fig.tight_layout()
    return fig





TEMP_SIDE_COLORS = [
    "#1d4ed8",  # Cool Blue (e.g. 20°C)
    "#0d9488",  # Emerald Teal (e.g. 25°C / Room Temp)
    "#d97706",  # Warm Amber (e.g. 30°C)
    "#dc2626",  # Hot Crimson (e.g. 35°C)
    "#7c3aed",  # Violet
    "#0891b2",  # Cyan
]


def generate_grouped_treatment_side_by_side_boxplot(
    df_bees,
    y_col="mean_cons",
    y_label="Food Consumption (µL / bee / day)",
    group_col="treatment_group",
    temp_col="temp_panel",
    show_ref_line=True,
    ref_line_val=None,
    ref_line_label=None,
    dpi=130,
):
    """
    Alternate Boxplot (Plot 1B):
      - X-axis: Unified Treatment / Shared Key / Ending Letter (e.g., Treatment A..H or shared key)
      - Side-by-side dodged boxes under each X-axis treatment: Temperatures (e.g. 20°C, 25°C/RT, 30°C)
      - Alternating shaded background bands behind every treatment group
      - Generous vertical gap between rotated X-axis labels and the bottom horizontal legend
      - Overlaid jittered individual bee dots (1 dot = 1 bee)
    """
    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=dpi)
        ax.text(0.5, 0.5, "No individual bee consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig



    x_groups = sorted(df_bees[group_col].unique().tolist())
    ctrl_cats = [c for c in x_groups if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in x_groups if c not in ctrl_cats]
    x_groups = ctrl_cats + other_cats

    temps = sorted(df_bees[temp_col].unique().tolist(), key=_panel_sort_key)
    n_x = max(1, len(x_groups))
    n_t = max(1, len(temps))

    fig_w = max(10.0, min(20.0, 1.45 * n_x + 2.2))
    fig_h = 6.4

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.set_facecolor("#ffffff")
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.75, color="#e2e8f0", zorder=1)

    for spine_name in ["top", "right", "left", "bottom"]:
        ax.spines[spine_name].set_color("#94a3b8")
        ax.spines[spine_name].set_linewidth(0.95)

    for x_idx in range(n_x):
        bg_col = "#e2e8f0" if x_idx % 2 == 0 else "#f8fafc"
        ax.axvspan(x_idx - 0.48, x_idx + 0.48, facecolor=bg_col, alpha=0.55, zorder=0)
        if x_idx > 0:
            ax.axvline(x_idx - 0.5, color="#cbd5e1", linestyle="-", linewidth=0.9, zorder=1)

    all_y = pd.to_numeric(df_bees[y_col], errors="coerce").dropna().values
    y_max_data = float(np.max(all_y)) if len(all_y) > 0 else 20.0
    if ref_line_val is not None:
        y_max_data = max(y_max_data, float(ref_line_val))
    y_top = max(1.0, y_max_data * 1.12)

    if show_ref_line and ref_line_val is not None:
        ax.axhline(float(ref_line_val), color="#b91c1c", linestyle=(0, (4, 3)), linewidth=1.35, alpha=0.85, zorder=2)

    temp_color_map = {t: TEMP_SIDE_COLORS[i % len(TEMP_SIDE_COLORS)] for i, t in enumerate(temps)}
    rng = np.random.default_rng(108)

    group_span = 0.74
    box_w = (group_span / n_t) * 0.80 if n_t > 1 else 0.48

    for x_idx, x_grp in enumerate(x_groups):
        df_x = df_bees[df_bees[group_col] == x_grp]
        for t_idx, t_lbl in enumerate(temps):
            df_cell = df_x[df_x[temp_col] == t_lbl]
            vals = pd.to_numeric(df_cell[y_col], errors="coerce").dropna().values
            if len(vals) == 0:
                continue

            col = temp_color_map[t_lbl]
            offset = (-group_span / 2.0 + (t_idx + 0.5) * (group_span / n_t)) if n_t > 1 else 0.0
            pos = x_idx + offset

            bp = ax.boxplot([vals], positions=[pos], widths=box_w, patch_artist=True, showfliers=False, manage_ticks=False, zorder=3)
            for patch in bp["boxes"]:
                patch.set_facecolor(col)
                patch.set_alpha(0.26)
                patch.set_edgecolor(col)
                patch.set_linewidth(1.5)
            for med in bp["medians"]:
                med.set_color(col)
                med.set_linewidth(2.3)
            for whisk in bp["whiskers"]:
                whisk.set_color(col)
                whisk.set_linewidth(1.3)
            for cap in bp["caps"]:
                cap.set_color(col)
                cap.set_linewidth(1.3)

            jitter_spread = box_w * 0.24
            x_jit = pos + rng.uniform(-jitter_spread, jitter_spread, size=len(vals))
            ax.scatter(x_jit, vals, s=22, color=col, alpha=0.78, edgecolors=col, linewidths=0.5, zorder=4)

    ax.set_xticks(np.arange(n_x))
    rot_angle = 28 if n_x > 4 or max((len(str(g)) for g in x_groups), default=0) > 10 else 0
    ha_align = "right" if rot_angle > 0 else "center"
    ax.set_xticklabels(x_groups, rotation=rot_angle, ha=ha_align, fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.set_xlim(-0.55, n_x - 0.45)
    ax.set_ylim(-0.03 * y_top, y_top)
    ax.set_ylabel(y_label, fontsize=11.8, fontweight="bold", color="#0f172a", labelpad=8)
    ax.set_xlabel("Treatment / Shared Key (or File Suffix)", fontsize=11.5, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_title("Side-by-Side Temperature Comparison per Treatment (Shaded Cohort Bands)", fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)

    legend_handles = [
        mpatches.Patch(facecolor=temp_color_map[t], edgecolor=temp_color_map[t], alpha=0.55, linewidth=1.4, label=str(t))
        for t in temps
    ]
    if show_ref_line and ref_line_val is not None and ref_line_label:
        legend_handles.append(Line2D([0], [0], color="#b91c1c", linestyle=(0, (4, 3)), linewidth=1.4, label=ref_line_label))

    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.28 if rot_angle > 0 else 0.22)
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.015),
            ncol=min(len(legend_handles), 6),
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
            fontsize=9.8,
            handlelength=1.5,
            columnspacing=1.6,
        )

    return fig





HEATMAP_TEMP_CMAPS = [
    ("Blues", ["#f0f7ff", "#bfdbfe", "#60a5fa", "#2563eb", "#1e3a8a"]),
    ("Greens", ["#f0fdf4", "#bbf7d0", "#4ade80", "#16a34a", "#14532d"]),
    ("Oranges", ["#fff7ed", "#fed7aa", "#fb923c", "#ea580c", "#9a3412"]),
    ("Reds", ["#fef2f2", "#fecaca", "#f87171", "#dc2626", "#7f1d1d"]),
    ("Purples", ["#f5f3ff", "#ddd6fe", "#a78bfa", "#7c3aed", "#4c1d95"]),
]


def generate_bee_treatment_multicolor_heatmap(
    df_bees,
    y_col="mean_cons",
    unit_label="µL / bee / day",
    show_values=False,
    group_by_treatment=True,
    dpi=130,
):
    """
    Multi-Temperature Color-Coded Heatmap (Plot 4B):
      - Rows: Individual bees (B1 to B14)
      - Columns: Experimental treatments grouped by Temperature
      - Distinct sequential colormap & separate labeled colorbar legend per Temperature
      - Missing cells marked with subtle gray '×'
    """
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=dpi)
        ax.text(0.5, 0.5, "No individual bee consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    work = df_bees.copy()
    work["bee_short"] = work["bee_id"].apply(_short_bee_label)
    bee_rows = sorted(work["bee_short"].unique().tolist(), key=_bee_sort_key)

    temps = sorted(work["temp_panel"].unique().tolist(), key=_panel_sort_key)
    group_field = "treatment_group" if (group_by_treatment and "treatment_group" in work.columns) else "treatment"
    treats = sorted(work[group_field].unique().tolist())
    ctrl_cats = [c for c in treats if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in treats if c not in ctrl_cats]
    treats = ctrl_cats + other_cats

    col_tuples = []
    if group_by_treatment:
        for tr in treats:
            for tp in temps:
                if not work[(work["temp_panel"] == tp) & (work[group_field] == tr)].empty:
                    col_tuples.append((tp, tr))
    else:
        for tp in temps:
            for tr in treats:
                if not work[(work["temp_panel"] == tp) & (work[group_field] == tr)].empty:
                    col_tuples.append((tp, tr))

    n_rows = len(bee_rows)
    n_cols = len(col_tuples)
    if n_rows == 0 or n_cols == 0:
        fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=dpi)
        ax.text(0.5, 0.5, "Insufficient bee × treatment records for multi-temperature heatmap.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    mat = np.full((n_rows, n_cols), np.nan, dtype=float)
    row_idx_map = {b: i for i, b in enumerate(bee_rows)}
    for c_i, (tp, tr) in enumerate(col_tuples):
        sub = work[(work["temp_panel"] == tp) & (work[group_field] == tr)]
        for _, r in sub.iterrows():
            r_i = row_idx_map.get(r["bee_short"])
            if r_i is not None:
                val = pd.to_numeric(r[y_col], errors="coerce")
                if pd.notna(val):
                    mat[r_i, c_i] = float(val)

    valid_vals = mat[np.isfinite(mat)]
    vmax = float(np.max(valid_vals)) if len(valid_vals) > 0 and np.max(valid_vals) > 0 else 1.0
    norm = Normalize(vmin=0.0, vmax=vmax)

    # Build per-temperature colormaps and RGBA matrix
    temp_cmaps = {}
    for t_i, tp in enumerate(temps):
        _, hex_stops = HEATMAP_TEMP_CMAPS[t_i % len(HEATMAP_TEMP_CMAPS)]
        temp_cmaps[tp] = LinearSegmentedColormap.from_list(f"temp_cmap_{t_i}", hex_stops)

    rgba_img = np.ones((n_rows, n_cols, 4), dtype=float)
    rgba_img[:, :, :3] = 0.97  # near-white background for NaNs

    for c_i, (tp, _) in enumerate(col_tuples):
        cmap_t = temp_cmaps[tp]
        for r_i in range(n_rows):
            val = mat[r_i, c_i]
            if np.isfinite(val):
                rgba_img[r_i, c_i] = cmap_t(norm(val))

    n_temps = len(temps)
    fig_w = max(9.5, min(20.0, 0.85 * n_cols + 4.4))
    fig_h = max(6.2, min(11.5, 0.38 * n_rows + 2.6))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    ax.imshow(rgba_img, aspect="auto", interpolation="nearest")

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    for r_i in range(n_rows):
        for c_i in range(n_cols):
            val = mat[r_i, c_i]
            if np.isnan(val):
                ax.plot([c_i - 0.5, c_i + 0.5], [r_i - 0.5, r_i + 0.5], color="#94a3b8", linewidth=0.9)
                ax.plot([c_i - 0.5, c_i + 0.5], [r_i + 0.5, r_i - 0.5], color="#94a3b8", linewidth=0.9)
            elif show_values:
                txt_col = "#ffffff" if val > 0.58 * vmax else "#0f172a"
                ax.text(c_i, r_i, f"{val:.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)

    # Bold vertical dividers & top group headers
    div_idx = 1 if group_by_treatment else 0
    if n_cols > 1:
        block_starts = [0]
        for c_i in range(1, n_cols):
            if col_tuples[c_i][div_idx] != col_tuples[c_i - 1][div_idx]:
                ax.axvline(c_i - 0.5, color="#0f172a", linewidth=2.0, zorder=4)
                block_starts.append(c_i)
        block_starts.append(n_cols)
        if not group_by_treatment and n_temps > 1:
            for b_i in range(len(block_starts) - 1):
                s_c, e_c = block_starts[b_i], block_starts[b_i + 1]
                mid_c = (s_c + e_c - 1) / 2.0
                tp_lbl = col_tuples[s_c][0]
                ax.text(mid_c, -0.75, str(tp_lbl), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0f172a")

    for spine_name in ["top", "right", "left", "bottom"]:
        ax.spines[spine_name].set_color("#0f172a")
        ax.spines[spine_name].set_linewidth(1.5)

    col_labels = [f"{tr} ({tp})" if group_by_treatment and n_temps > 1 else f"{tr}" for tp, tr in col_tuples]
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=42, ha="right", fontsize=9.2, fontweight="bold", color="#0f172a")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(bee_rows, fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.set_ylabel("Individual Bee (B1 – B14)", fontsize=12.0, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_xlabel("Side-by-Side Treatments & Temperatures" if group_by_treatment else "Experimental Treatments (Grouped by Temperature)", fontsize=11.8, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_title("Multi-Temperature Color-Coded Bee Consumption Heatmap", fontsize=12.5, fontweight="bold", color="#0f172a", pad=16 if group_by_treatment else (22 if n_temps > 1 else 12))

    # Reserve right side for stacked per-temperature colorbar legends
    right_margin = 0.80 if n_temps <= 2 else 0.78
    fig.subplots_adjust(left=0.08, right=right_margin, top=0.88, bottom=0.22)

    # Draw separate colorbar axis for each temperature on the right
    top_y = 0.88
    bot_y = 0.22
    total_h = top_y - bot_y
    gap_h = 0.045 if n_temps > 1 else 0.0
    cb_h = max(0.08, (total_h - gap_h * max(0, n_temps - 1)) / max(1, n_temps))

    for t_i, tp in enumerate(temps):
        y0 = top_y - (t_i + 1) * cb_h - t_i * gap_h
        cax = fig.add_axes([right_margin + 0.025, y0, 0.022, cb_h])
        sm = ScalarMappable(norm=norm, cmap=temp_cmaps[tp])
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_edgecolor("#0f172a")
        cb.outline.set_linewidth(1.0)
        cb.ax.tick_params(labelsize=8.5, colors="#0f172a")
        cb.set_label(f"{tp}\n({unit_label})", fontsize=8.8, fontweight="bold", color="#0f172a", labelpad=6)

    return fig






def _resolve_treatment_label(b, label_mode="Key / Display Name"):
    """Strictly resolves treatment label: uses key if filled, otherwise exact filename stem."""
    if label_mode == "Treatment Solution (Code)":
        return b.get("code_name") or b.get("cohort_name") or b.get("name", "Cohort")
    elif label_mode == "File Name":
        raw_fn = str(b.get("filename") or b.get("orig_name") or b.get("name", "Dataset")).replace("\\", "/").split("/")[-1]
        return raw_fn.rsplit(".", 1)[0] if "." in raw_fn else raw_fn
    k_val = str(b.get("key", "") or "").strip()
    if k_val and k_val.lower() not in ["nan", "none", ""]:
        return k_val
    raw_fn = str(b.get("filename") or b.get("orig_name") or b.get("name", "Dataset")).replace("\\", "/").split("/")[-1]
    return raw_fn.rsplit(".", 1)[0] if "." in raw_fn else raw_fn


def extract_daily_bee_trajectories(batches_with_cons, label_mode="Key / Display Name", temp_mode="auto_bins", use_tcons=False, alive_only=False):
    """
    Extracts tidy daily consumption records per individual bee for trajectory plotting:
      - day: post-starvation experimental day (1, 2, ...)
      - bee_uid: unique bee identifier within treatment & temp panel
      - treatment: key if present else filename stem
      - treatment_group: shared key or trailing letter (e.g. 'Treatment A')
      - temp_panel: temperature facet label
      - cons: daily food consumption (µL)
    """
    import re as _re
    rows = []
    for b_idx, b in enumerate(batches_with_cons):
        t_lbl = _resolve_treatment_label(b, label_mode=label_mode)
        k_raw = str(b.get("key", "") or "").strip()
        if k_raw and k_raw.lower() not in ["nan", "none", ""]:
            treat_group = k_raw
        else:
            raw_fn = str(b.get("filename") or b.get("orig_name") or b.get("name", "Dataset")).replace("\\", "/").split("/")[-1]
            stem = raw_fn.rsplit(".", 1)[0] if "." in raw_fn else raw_fn
            m_let = _re.search(r"([A-Za-z])$", stem)
            treat_group = f"Treatment {m_let.group(1).upper()}" if m_let else stem
        meta = b.get("metadata", {}) or {}
        temp_treat_meta = meta.get("TempTreatment", "")

        try:
            temp_c = b.get("temp_val", np.nan)
            if temp_c is None or (isinstance(temp_c, float) and np.isnan(temp_c)):
                b_bees_tmp = b.get("individual_bees")
                if isinstance(b_bees_tmp, pd.DataFrame) and "temp" in b_bees_tmp.columns and not b_bees_tmp.empty:
                    temp_c = float(b_bees_tmp["temp"].iloc[0])
                elif isinstance(b_bees_tmp, list) and b_bees_tmp:
                    temp_c = float(b_bees_tmp[0].get("temp", 25.0))
                else:
                    temp_c = 25.0
            temp_c = float(temp_c)
        except Exception:
            temp_c = 25.0
        if np.isnan(temp_c):
            temp_c = 25.0

        if temp_mode == "temp_treatment" and temp_treat_meta:
            panel_lbl = str(temp_treat_meta)
        elif temp_mode == "single_panel":
            panel_lbl = "All Temperatures Combined"
        else:
            panel_lbl = resolve_condition_panel(_extract_batch_condition(b), temp_c, temp_mode=temp_mode)

        matrix = b.get("tcons_matrix", []) if use_tcons else b.get("cons_matrix", [])
        if not matrix:
            continue

        elapsed = b.get("elapsed_days")
        num_days = b.get("num_days", len(matrix[0]) if matrix else 0)
        if elapsed is None or len(elapsed) < num_days:
            days_arr = np.arange(1.0, num_days + 1.0)
        else:
            days_arr = np.asarray(elapsed[:num_days], dtype=float)

        b_bees = b.get("individual_bees")
        bee_durs = []
        if isinstance(b_bees, pd.DataFrame) and "duration" in b_bees.columns:
            bee_durs = b_bees["duration"].tolist()
        elif isinstance(b_bees, list):
            bee_durs = [x.get("duration", 9999.0) for x in b_bees]

        for idx_bee, bee_series in enumerate(matrix):
            max_alive_day = bee_durs[idx_bee] if idx_bee < len(bee_durs) else 9999.0
            for d_i in range(min(num_days, len(bee_series))):
                d_val = float(days_arr[d_i])
                if alive_only and d_val > max_alive_day + 1e-6:
                    continue
                rows.append({
                    "bee_uid": f"{b_idx}_{idx_bee}",
                    "treatment": str(t_lbl),
                    "treatment_group": str(treat_group),
                    "temp_panel": panel_lbl,
                    "day": d_val,
                    "cons": float(bee_series[d_i]),
                })

    return pd.DataFrame(rows)


TRAJECTORY_PALETTE = [
    "#1e293b",  # Charcoal / Pure Control
    "#94a3b8",  # Slate Gray / Low
    "#1e3a8a",  # Deep Navy / Medium
    "#67b7d1",  # Sky Teal / High
    "#dc2626",  # Crimson
    "#059669",  # Emerald
    "#d97706",  # Amber
    "#7c3aed",  # Violet
]


def generate_temp_faceted_daily_trajectories_plot(
    df_traj,
    y_label="Food Consumption (µL / bee)",
    show_dots=True,
    show_sem_bands=True,
    dpi=130,
):
    """
    Renders the professor's daily trajectory plot across experimental temperatures:
      - X-axis: Experimental Day (Day 1, Day 2, ...)
      - Y-axis: Food Consumption (µL / bee)
      - Thin lines (+ optional dots): Individual bees
      - Thick lines (+ optional ±SEM dashed envelopes): Average consumption per treatment
      - Different colors: Pesticide treatments and controls
      - Separate panels: Experimental temperatures
    """
    import scipy.stats as sp_stats

    if df_traj is None or df_traj.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=dpi)
        ax.text(0.5, 0.5, "No daily consumption trajectory data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig




    panels = sorted(df_traj["temp_panel"].unique().tolist(), key=_panel_sort_key)
    treats = list(dict.fromkeys(df_traj["treatment"].tolist()))
    ctrl_cats = [c for c in treats if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in treats if c not in ctrl_cats]
    treats = ctrl_cats + other_cats

    n_panels = max(1, len(panels))
    per_panel_w = max(4.8, min(7.5, 6.2))
    fig_w = max(8.8, min(20.0, per_panel_w * n_panels + 0.8))
    fig_h = 5.4

    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h), sharey=True, dpi=dpi, squeeze=False)
    axes_flat = axes[0]

    color_map = {t: TRAJECTORY_PALETTE[i % len(TRAJECTORY_PALETTE)] for i, t in enumerate(treats)}

    all_y = pd.to_numeric(df_traj["cons"], errors="coerce").dropna().values
    y_max = float(np.max(all_y)) if len(all_y) > 0 else 20.0
    y_top = max(1.0, y_max * 1.12)

    all_days = sorted(df_traj["day"].unique().tolist())
    x_min = min(all_days) - 0.5 if all_days else 0.5
    x_max = max(all_days) + 0.5 if all_days else 10.5

    for p_idx, panel_name in enumerate(panels):
        ax = axes_flat[p_idx]
        df_p = df_traj[df_traj["temp_panel"] == panel_name]

        ax.set_facecolor("#ffffff")
        ax.grid(False)
        for spine_name in ["top", "right", "left", "bottom"]:
            ax.spines[spine_name].set_color("#1e293b")
            ax.spines[spine_name].set_linewidth(1.1)

        legend_handles = []
        kw_groups = []
        for t in treats:
            df_pt = df_p[df_p["treatment"] == t]
            if df_pt.empty:
                continue
            col = color_map[t]
            kw_groups.append(df_pt["cons"].values)

            # 1. Thin lines for individual bees
            for _, df_bee in df_pt.groupby("bee_uid"):
                df_b_sorted = df_bee.sort_values("day")
                ax.plot(
                    df_b_sorted["day"].values,
                    df_b_sorted["cons"].values,
                    color=col,
                    linewidth=0.65,
                    alpha=0.20,
                    zorder=2,
                )

            # Optional individual bee dots
            if show_dots:
                ax.scatter(
                    df_pt["day"].values,
                    df_pt["cons"].values,
                    s=14,
                    color=col,
                    alpha=0.45,
                    edgecolors="none",
                    zorder=3,
                )

            # 2. Thick line for average consumption + optional ±SEM dashed envelopes
            grp_day = df_pt.groupby("day", as_index=False)["cons"].agg(["mean", "std", "count"]).reset_index()
            grp_day = grp_day.sort_values("day")
            d_xs = grp_day["day"].values
            d_means = grp_day["mean"].values
            d_sems = np.where(grp_day["count"].values > 1, grp_day["std"].fillna(0.0).values / np.sqrt(grp_day["count"].values), 0.0)

            ax.plot(d_xs, d_means, color=col, linewidth=2.6, alpha=0.95, zorder=5)
            if show_sem_bands and len(d_xs) > 0:
                ax.plot(d_xs, np.maximum(0.0, d_means - d_sems), color=col, linewidth=1.1, linestyle="--", alpha=0.65, zorder=4)
                ax.plot(d_xs, d_means + d_sems, color=col, linewidth=1.1, linestyle="--", alpha=0.65, zorder=4)

            legend_handles.append(Line2D([0], [0], color=col, linewidth=2.6, label=str(t)))

        # Kruskal-Wallis p-value annotation in panel
        p_txt = ""
        valid_kw = [g for g in kw_groups if len(g) > 0]
        if len(valid_kw) >= 2:
            try:
                _, kw_p = sp_stats.kruskal(*valid_kw)
                p_txt = "P < 0.001" if kw_p < 0.001 else f"P = {kw_p:.3f}"
            except Exception:
                p_txt = ""

        ax.set_title(str(panel_name), fontsize=12.0, fontweight="bold", color="#0f172a", pad=10)
        ax.set_xlabel("Days", fontsize=12.0, fontweight="bold", color="#0f172a", labelpad=8)
        if p_idx == 0:
            ax.set_ylabel(y_label, fontsize=12.0, fontweight="bold", color="#0f172a", labelpad=8)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.04 * y_top, y_top)
        ax.tick_params(axis="both", labelsize=10.5, colors="#0f172a")

        if legend_handles:
            leg = ax.legend(
                handles=legend_handles,
                loc="upper right",
                frameon=False,
                fontsize=9.5,
                handlelength=1.8,
            )
            if p_txt and p_idx == n_panels - 1:
                ax.text(0.96, max(0.45, 0.92 - 0.065 * len(legend_handles)), p_txt, transform=ax.transAxes,
                        ha="right", va="top", fontsize=10.0, fontstyle="italic", fontweight="bold", color="#0f172a")

    fig.tight_layout()
    return fig



def generate_grouped_treatment_side_by_side_violin_plot(
    df_bees,
    y_col="mean_cons",
    y_label="Food Consumption (µL / bee / day)",
    group_col="treatment_group",
    temp_col="temp_panel",
    show_sig_brackets=True,
    dpi=130,
):
    """
    Alternate Violin Plot (Plot 3B):
      - X-axis: Unified Treatment / Shared Key / Ending Letter (Treatment A..H)
      - Side-by-side dodged violins under each treatment: Temperatures (e.g. 30°C vs Room Temp)
      - Alternating shaded background bands per treatment
      - Inner mini-boxplot + jittered individual bee dots + pairwise Mann-Whitney U brackets between temperatures
    """
    import scipy.stats as sp_stats

    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=dpi)
        ax.text(0.5, 0.5, "No individual bee consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig



    x_groups = sorted(df_bees[group_col].unique().tolist())
    ctrl_cats = [c for c in x_groups if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in x_groups if c not in ctrl_cats]
    x_groups = ctrl_cats + other_cats

    temps = sorted(df_bees[temp_col].unique().tolist(), key=_panel_sort_key)
    n_x = max(1, len(x_groups))
    n_t = max(1, len(temps))

    fig_w = max(10.0, min(20.0, 1.55 * n_x + 2.2))
    fig_h = 6.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.set_facecolor("#ffffff")
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.75, color="#e2e8f0", zorder=1)

    for spine_name in ["top", "right", "left", "bottom"]:
        ax.spines[spine_name].set_color("#94a3b8")
        ax.spines[spine_name].set_linewidth(0.95)

    for x_idx in range(n_x):
        bg_col = "#e2e8f0" if x_idx % 2 == 0 else "#f8fafc"
        ax.axvspan(x_idx - 0.48, x_idx + 0.48, facecolor=bg_col, alpha=0.55, zorder=0)
        if x_idx > 0:
            ax.axvline(x_idx - 0.5, color="#cbd5e1", linestyle="-", linewidth=0.9, zorder=1)

    all_y = pd.to_numeric(df_bees[y_col], errors="coerce").dropna().values
    y_min_data = float(np.min(all_y)) if len(all_y) > 0 else 0.0
    y_max_data = float(np.max(all_y)) if len(all_y) > 0 else 20.0
    y_span = max(1.0, y_max_data - y_min_data)

    temp_color_map = {t: TEMP_SIDE_COLORS[i % len(TEMP_SIDE_COLORS)] for i, t in enumerate(temps)}
    rng = np.random.default_rng(144)

    group_span = 0.74
    v_w = (group_span / n_t) * 0.82 if n_t > 1 else 0.50

    has_any_sig = False
    for x_idx, x_grp in enumerate(x_groups):
        df_x = df_bees[df_bees[group_col] == x_grp]
        pos_list = []
        vals_list = []
        for t_idx, t_lbl in enumerate(temps):
            df_cell = df_x[df_x[temp_col] == t_lbl]
            vals = pd.to_numeric(df_cell[y_col], errors="coerce").dropna().values
            if len(vals) == 0:
                continue

            col = temp_color_map[t_lbl]
            offset = (-group_span / 2.0 + (t_idx + 0.5) * (group_span / n_t)) if n_t > 1 else 0.0
            pos = x_idx + offset
            pos_list.append(pos)
            vals_list.append(vals)

            if len(vals) >= 3 and np.std(vals) > 1e-6:
                vp = ax.violinplot([vals], positions=[pos], widths=v_w, showmeans=False, showmedians=False, showextrema=False)
                for body in vp["bodies"]:
                    body.set_facecolor(col)
                    body.set_edgecolor("#1e293b")
                    body.set_linewidth(1.0)
                    body.set_alpha(0.65)
                    body.set_zorder(2)

            bp = ax.boxplot([vals], positions=[pos], widths=v_w * 0.28, patch_artist=True, showfliers=False, manage_ticks=False, zorder=3)
            for patch in bp["boxes"]:
                patch.set_facecolor("#ffffff")
                patch.set_alpha(0.88)
                patch.set_edgecolor("#0f172a")
                patch.set_linewidth(0.95)
            for med in bp["medians"]:
                med.set_color("#0f172a")
                med.set_linewidth(1.9)
            for whisk in bp["whiskers"]:
                whisk.set_color("#0f172a")
                whisk.set_linewidth(0.95)
            for cap in bp["caps"]:
                cap.set_color("#0f172a")
                cap.set_linewidth(0.95)

            x_jit = pos + rng.uniform(-v_w * 0.14, v_w * 0.14, size=len(vals))
            ax.scatter(x_jit, vals, s=18, color="#0f172a", alpha=0.75, edgecolors="none", zorder=4)

        if show_sig_brackets and len(vals_list) >= 2:
            try:
                _, p_u = sp_stats.mannwhitneyu(vals_list[0], vals_list[1], alternative="two-sided")
                if p_u < 0.05:
                    has_any_sig = True
                    stars = "***" if p_u < 0.001 else ("**" if p_u < 0.01 else "*")
                    y_br = max(float(np.max(vals_list[0])), float(np.max(vals_list[1]))) + 0.04 * y_span
                    h_t = 0.02 * y_span
                    ax.plot([pos_list[0], pos_list[0], pos_list[1], pos_list[1]], [y_br - h_t, y_br, y_br, y_br - h_t], color="#0f172a", linewidth=1.2, zorder=5)
                    ax.text((pos_list[0] + pos_list[1]) / 2.0, y_br + 0.005 * y_span, stars, ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#0f172a", zorder=5)
            except Exception:
                pass

    y_bottom = min(0.0, y_min_data - 0.04 * y_span)
    y_top = y_max_data + (0.14 if has_any_sig else 0.08) * y_span

    ax.set_xticks(np.arange(n_x))
    rot_angle = 28 if n_x > 4 or max((len(str(g)) for g in x_groups), default=0) > 10 else 0
    ha_align = "right" if rot_angle > 0 else "center"
    ax.set_xticklabels(x_groups, rotation=rot_angle, ha=ha_align, fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.set_xlim(-0.55, n_x - 0.45)
    ax.set_ylim(y_bottom, y_top)
    ax.set_ylabel(y_label, fontsize=11.8, fontweight="bold", color="#0f172a", labelpad=8)
    ax.set_xlabel("Treatment / Shared Key (or File Suffix)", fontsize=11.5, fontweight="bold", color="#0f172a", labelpad=10)
    ax.set_title("Side-by-Side Temperature Violin Comparison per Treatment (Shaded Cohort Bands)", fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)

    legend_handles = [
        mpatches.Patch(facecolor=temp_color_map[t], edgecolor="#1e293b", alpha=0.65, linewidth=1.2, label=str(t))
        for t in temps
    ]
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.28 if rot_angle > 0 else 0.22)
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.015),
            ncol=min(len(legend_handles), 6),
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
            fontsize=9.8,
            handlelength=1.5,
            columnspacing=1.6,
        )

    return fig




def generate_treatment_faceted_daily_trajectories_plot(
    df_traj,
    y_label="Food Consumption (µL / bee)",
    show_dots=True,
    show_sem_bands=True,
    dpi=130,
):
    """
    Alternate Trajectory View (Plot 5B):
      - Separate panels for each Treatment / Shared Key (Treatment A..H)
      - Inside each panel: compares 30°C vs Room Temp (etc.) side-by-side across Days
      - Thin lines = individual bees, Thick lines = mean consumption per temperature
    """
    import scipy.stats as sp_stats

    if df_traj is None or df_traj.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=dpi)
        ax.text(0.5, 0.5, "No daily consumption trajectory data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig



    group_col = "treatment_group" if "treatment_group" in df_traj.columns else "treatment"
    treats = sorted(df_traj[group_col].unique().tolist())
    ctrl_cats = [c for c in treats if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in treats if c not in ctrl_cats]
    treats = ctrl_cats + other_cats

    temps = sorted(df_traj["temp_panel"].unique().tolist(), key=_panel_sort_key)
    temp_color_map = {t: TEMP_SIDE_COLORS[i % len(TEMP_SIDE_COLORS)] for i, t in enumerate(temps)}

    n_panels = len(treats)
    n_cols = min(4, max(1, n_panels))
    n_rows = int(np.ceil(n_panels / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows + 0.8), sharey=True, sharex=True, dpi=dpi, squeeze=False)
    axes_flat = axes.flatten()

    all_y = pd.to_numeric(df_traj["cons"], errors="coerce").dropna().values
    y_top = max(1.0, float(np.max(all_y)) * 1.12) if len(all_y) > 0 else 20.0
    all_days = sorted(df_traj["day"].unique().tolist())
    x_min = min(all_days) - 0.5 if all_days else 0.5
    x_max = max(all_days) + 0.5 if all_days else 6.5

    for idx_t, tr in enumerate(treats):
        ax = axes_flat[idx_t]
        df_tr = df_traj[df_traj[group_col] == tr]
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1", zorder=1)
        for spine_name in ["top", "right"]:
            ax.spines[spine_name].set_visible(False)

        kw_groups = []
        for tp in temps:
            df_pt = df_tr[df_tr["temp_panel"] == tp]
            if df_pt.empty:
                continue
            col = temp_color_map[tp]
            kw_groups.append(df_pt["cons"].values)

            for _, df_bee in df_pt.groupby("bee_uid"):
                df_b_s = df_bee.sort_values("day")
                ax.plot(df_b_s["day"].values, df_b_s["cons"].values, color=col, linewidth=0.65, alpha=0.20, zorder=2)

            if show_dots:
                ax.scatter(df_pt["day"].values, df_pt["cons"].values, s=12, color=col, alpha=0.40, edgecolors="none", zorder=3)

            grp_day = df_pt.groupby("day", as_index=False)["cons"].agg(["mean", "std", "count"]).reset_index().sort_values("day")
            d_xs = grp_day["day"].values
            d_means = grp_day["mean"].values
            d_sems = np.where(grp_day["count"].values > 1, grp_day["std"].fillna(0.0).values / np.sqrt(grp_day["count"].values), 0.0)
            ax.plot(d_xs, d_means, color=col, linewidth=2.4, alpha=0.95, zorder=5)
            if show_sem_bands and len(d_xs) > 0:
                ax.plot(d_xs, np.maximum(0.0, d_means - d_sems), color=col, linewidth=1.0, linestyle="--", alpha=0.65, zorder=4)
                ax.plot(d_xs, d_means + d_sems, color=col, linewidth=1.0, linestyle="--", alpha=0.65, zorder=4)

        p_txt = ""
        valid_kw = [g for g in kw_groups if len(g) > 0]
        if len(valid_kw) >= 2:
            try:
                _, kw_p = sp_stats.kruskal(*valid_kw)
                p_txt = "p < 0.001" if kw_p < 0.001 else f"p = {kw_p:.3f}"
            except Exception:
                pass

        ax.set_title(f"{tr}" + (f" ({p_txt})" if p_txt else ""), fontsize=10.5, fontweight="bold", color="#0f172a", pad=6)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.04 * y_top, y_top)
        if idx_t % n_cols == 0:
            ax.set_ylabel(y_label, fontsize=10.0, fontweight="bold")
        if idx_t >= (n_rows - 1) * n_cols:
            ax.set_xlabel("Days", fontsize=10.0, fontweight="bold")

    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].axis("off")

    legend_handles = [Line2D([0], [0], color=temp_color_map[tp], linewidth=2.6, label=str(tp)) for tp in temps]
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.14, hspace=0.28, wspace=0.12)
    if legend_handles:
        fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=min(len(legend_handles), 6), frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=10.0)

    return fig


def generate_dual_encoded_pointrange_plot(
    df_bees,
    y_col="mean_cons",
    y_label="Mean Food Consumption (µL / bee / day)",
    group_col="treatment_group",
    temp_col="temp_panel",
    err_mode="SEM",
    encoding_mode="treat_color_temp_symbol",
    connect_within_treatment=True,
    dpi=130,
):
    """
    Alternate Point-Range Plots (2B & 2C) with dual visual encoding (Color + Marker Shape)
    and side-by-side temperatures under each treatment:
      - encoding_mode == 'treat_color_temp_symbol':
          Treatments -> Colors | Temperatures/Conditions -> Marker Symbols
      - encoding_mode == 'temp_color_treat_symbol':
          Temperatures/Conditions -> Colors | Treatments -> Marker Symbols
    """
    if df_bees is None or df_bees.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=dpi)
        ax.text(0.5, 0.5, "No consumption data available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig

    x_groups = sorted(df_bees[group_col].unique().tolist())
    ctrl_cats = [c for c in x_groups if "sucrose" in c.lower() or "control" in c.lower() or "ctrl" in c.lower()]
    other_cats = [c for c in x_groups if c not in ctrl_cats]
    x_groups = ctrl_cats + other_cats

    temps = sorted(df_bees[temp_col].unique().tolist(), key=_panel_sort_key)
    n_x = max(1, len(x_groups))
    n_t = max(1, len(temps))

    fig_w = max(10.0, min(20.0, 1.35 * n_x + 3.4))
    fig_h = 5.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.set_facecolor("#ffffff")
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.7, color="#e2e8f0", zorder=1)

    for spine_name in ["top", "right", "left", "bottom"]:
        ax.spines[spine_name].set_color("#1e293b")
        ax.spines[spine_name].set_linewidth(1.1)

    # Shaded alternating bands per treatment
    for x_idx in range(n_x):
        bg_col = "#e2e8f0" if x_idx % 2 == 0 else "#f8fafc"
        ax.axvspan(x_idx - 0.48, x_idx + 0.48, facecolor=bg_col, alpha=0.55, zorder=0)
        if x_idx > 0:
            ax.axvline(x_idx - 0.5, color="#cbd5e1", linestyle="-", linewidth=0.85, zorder=1)

    if encoding_mode == "treat_color_temp_symbol":
        treat_colors = {tr: POINTRANGE_PALETTE[i % len(POINTRANGE_PALETTE)] for i, tr in enumerate(x_groups)}
        temp_markers = {tp: POINTRANGE_MARKERS[i % len(POINTRANGE_MARKERS)] for i, tp in enumerate(temps)}
        title_suffix = "Color = Treatment | Symbol = Temperature"
    else:
        temp_colors = {tp: TEMP_SIDE_COLORS[i % len(TEMP_SIDE_COLORS)] for i, tp in enumerate(temps)}
        treat_markers = {tr: POINTRANGE_MARKERS[i % len(POINTRANGE_MARKERS)] for i, tr in enumerate(x_groups)}
        title_suffix = "Color = Temperature | Symbol = Treatment"

    dodge_span = min(0.54, 0.24 * n_t) if n_t > 1 else 0.0

    for x_idx, x_grp in enumerate(x_groups):
        df_x = df_bees[df_bees[group_col] == x_grp]
        xs_conn = []
        ys_conn = []
        for t_idx, t_lbl in enumerate(temps):
            df_cell = df_x[df_x[temp_col] == t_lbl]
            vals = pd.to_numeric(df_cell[y_col], errors="coerce").dropna().values
            if len(vals) == 0:
                continue

            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            sem = float(sd / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            err = sd if err_mode == "SD" else (1.96 * sem if err_mode == "95% CI" else sem)

            offset = (-dodge_span / 2.0 + (t_idx + 0.5) * (dodge_span / n_t)) if n_t > 1 else 0.0
            pos = x_idx + offset
            xs_conn.append(pos)
            ys_conn.append(m)

            if encoding_mode == "treat_color_temp_symbol":
                col = treat_colors[x_grp]
                marker = temp_markers[t_lbl]
            else:
                col = temp_colors[t_lbl]
                marker = treat_markers[x_grp]

            ax.errorbar(
                [pos],
                [m],
                yerr=[err],
                fmt=marker,
                color=col,
                ecolor=col,
                elinewidth=2.2,
                capsize=0,
                markersize=9.5,
                markeredgecolor="#0f172a" if encoding_mode == "temp_color_treat_symbol" else col,
                markeredgewidth=0.7,
                markerfacecolor=col,
                zorder=4,
            )

        if connect_within_treatment and len(xs_conn) >= 2:
            line_col = treat_colors[x_grp] if encoding_mode == "treat_color_temp_symbol" else "#64748b"
            ax.plot(xs_conn, ys_conn, color=line_col, linestyle="--", linewidth=1.4, alpha=0.65, zorder=3)

    rot_angle = 28 if n_x > 4 or max((len(str(g)) for g in x_groups), default=0) > 10 else 0
    ha_align = "right" if rot_angle > 0 else "center"
    ax.set_xticks(np.arange(n_x))
    ax.set_xticklabels(x_groups, rotation=rot_angle, ha=ha_align, fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.set_xlim(-0.55, n_x - 0.45)
    ax.set_xlabel("Treatment / Shared Key (Side-by-Side Temperatures)", fontsize=11.5, fontweight="bold", color="#0f172a", labelpad=8)
    ax.set_ylabel(y_label, fontsize=11.8, fontweight="bold", color="#0f172a", labelpad=8)

    err_tag = "± 1 SEM" if err_mode == "SEM" else ("± 1 SD" if err_mode == "SD" else "95% CI")
    ax.set_title(f"Treatment × Temperature Mean Consumption ({err_tag} | {title_suffix})", fontsize=11.8, fontweight="bold", color="#0f172a", pad=12)

    # Build dual-section right legend
    if encoding_mode == "treat_color_temp_symbol":
        sec1_title = "Treatments (Colors)"
        sec1_handles = [mpatches.Patch(facecolor=treat_colors[tr], edgecolor=treat_colors[tr], label=str(tr)) for tr in x_groups]
        sec2_title = "Condition / Temp (Symbols)"
        sec2_handles = [Line2D([0], [0], color="#334155", marker=temp_markers[tp], linestyle="None", markersize=8.5, markerfacecolor="#334155", label=str(tp)) for tp in temps]
    else:
        sec1_title = "Condition / Temp (Colors)"
        sec1_handles = [mpatches.Patch(facecolor=temp_colors[tp], edgecolor=temp_colors[tp], label=str(tp)) for tp in temps]
        sec2_title = "Treatments (Symbols)"
        sec2_handles = [Line2D([0], [0], color="#334155", marker=treat_markers[tr], linestyle="None", markersize=8.5, markerfacecolor="#334155", label=str(tr)) for tr in x_groups]

    fig.subplots_adjust(left=0.08, right=0.76, top=0.90, bottom=0.20 if rot_angle > 0 else 0.14)
    leg1 = ax.legend(
        handles=sec1_handles,
        title=sec1_title,
        title_fontsize=10.0,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=sec2_handles,
        title=sec2_title,
        title_fontsize=10.0,
        loc="lower left",
        bbox_to_anchor=(1.02, 0.0),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )

    return fig



