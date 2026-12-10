"""
Dedicated Tab: Temperature × Pesticide Consumption Studio
Implements the two professor-recommended publication plots:
1. Temperature-Faceted Individual Bee Consumption Boxplot (panels = Temperature, X = Treatments & Controls, Y = Food Consumption µL/bee, each dot = 1 bee)
2. Temperature × Pesticide Mean Food Consumption Point-Range / Interaction Plot (X = Temperature °C, Y = Mean Food Consumption µL/bee, Color & Shape = Pesticide Treatment/Concentration, Error Bars = SEM/SD/95% CI)
"""
import io
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from modules.core.batch_parser import parse_batch_df
from modules.core.consumption_boxplot import (
    extract_individual_bee_consumption_df,
    extract_daily_bee_trajectories,
    generate_faceted_bee_consumption_boxplot,
    generate_grouped_treatment_side_by_side_boxplot,
    generate_temp_pesticide_pointrange_plot,
    generate_dual_encoded_pointrange_plot,
    generate_temp_faceted_violin_plot,
    generate_grouped_treatment_side_by_side_violin_plot,
    generate_bee_treatment_temp_heatmap,
    generate_bee_treatment_multicolor_heatmap,
    generate_temp_faceted_daily_trajectories_plot,
    generate_treatment_faceted_daily_trajectories_plot,
)
from modules.global_exporter import get_all_active_batches


def _resolve_active_consumption_batches():
    """Returns processed_batches from session_state, or parses active batches on demand."""
    processed = st.session_state.get("processed_batches")
    if processed and isinstance(processed, list) and len(processed) > 0:
        return [b for b in processed if b.get("has_consumption", False)]

    active_dict = get_all_active_batches()
    parsed_list = []
    for fname, (lbl, c_df) in active_dict.items():
        if c_df is None or c_df.empty:
            continue
        p_res = parse_batch_df(c_df)
        p_item = dict(p_res)
        p_item["name"] = lbl
        p_item["filename"] = fname
        if p_item.get("has_consumption", False):
            parsed_list.append(p_item)
    return parsed_list


def _get_or_render_thermal_png(cache_key, render_fn, export_dpi=130):
    """
    Caches rendered PNG bytes in st.session_state so unrelated widget changes or tab switches
    display instantaneously without re-rendering all 7 matplotlib figures.
    """
    cache_store = st.session_state.setdefault("_thermal_png_cache", {})
    if cache_key in cache_store:
        png_bytes = cache_store[cache_key]
        st.image(png_bytes, use_column_width=True)
        return png_bytes
    fig = render_fn()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=export_dpi, bbox_inches="tight")
    png_bytes = buf.getvalue()
    plt.close(fig)
    cache_store[cache_key] = png_bytes
    st.image(png_bytes, use_column_width=True)
    return png_bytes


def render_thermal_consumption_tab():
    """Renders the dedicated Temperature × Pesticide Consumption tab with both professor plots."""
    col_hdr, col_zip = st.columns([2.6, 1.4])
    with col_hdr:
        st.header("🌡️ Temperature × Pesticide Consumption Studio")
        st.caption(
            "Publication-grade multi-temperature & pesticide treatment visualizations: "
            "**(1) Temperature-Faceted Individual Bee Boxplots** and "
            "**(2) Temperature × Pesticide Mean Consumption Point-Range Interaction Plot**."
        )
    with col_zip:
        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        zip_placeholder = st.empty()

    batches_with_cons = _resolve_active_consumption_batches()
    if not batches_with_cons:
        st.info(
            "ℹ️ **No Consumption Data Loaded**: Upload CSV observation sheets containing `Cons` columns "
            "in the **Multi-CSV Probit Comparison** tab (or **Single CSV Analysis** tab) to generate these plots."
        )
        return

    has_any_tcons = any(b.get("has_tconsumption", False) for b in batches_with_cons)

    # Shared Controls Bar
    with st.expander("⚙️ Configure Axes, Temperature Faceting & Label Resolution", expanded=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.2, 1.1])
        with c1:
            lbl_mode = st.selectbox(
                "Treatment / Cohort Labels:",
                ["Key / Display Name", "Treatment Solution (Code)", "File Name"],
                index=0,
                key="therm_lbl_mode",
            )
        with c2:
            temp_mode_lbl = st.selectbox(
                "Temperature Grouping:",
                [
                    "Auto Temperature Bins (20/25/30/35°C)",
                    "Exact Rounded Temp (°C)",
                    "TempTreatment Metadata",
                ],
                index=0,
                key="therm_temp_mode",
            )
            temp_mode = {
                "Auto Temperature Bins (20/25/30/35°C)": "auto_bins",
                "Exact Rounded Temp (°C)": "exact_rounded",
                "TempTreatment Metadata": "temp_treatment",
            }[temp_mode_lbl]
        with c3:
            y_opts = [
                "Mean Daily Sucrose (µL / bee / day)",
                "Total Sucrose Intake (µL / bee)",
            ]
            if has_any_tcons:
                y_opts.extend([
                    "Mean Daily Treatment TCons (µL / bee / day)",
                    "Total Treatment TCons (µL / bee)",
                ])
            y_choice = st.selectbox("Consumption Metric (Y-Axis):", y_opts, index=0, key="therm_y_choice")
        with c4:
            err_mode = st.selectbox(
                "Error Bar Metric (Plot 2):",
                ["SEM", "SD", "95% CI"],
                index=0,
                key="therm_err_mode",
            )

    df_bees = extract_individual_bee_consumption_df(
        batches_with_cons,
        label_mode=lbl_mode,
        temp_mode=temp_mode,
    )

    if df_bees.empty:
        st.warning("⚠️ Individual bee consumption records could not be extracted from the active datasets.")
        return

    if y_choice == "Total Sucrose Intake (µL / bee)":
        y_col, y_label = "total_cons", "Total Food Consumption (µL / bee)"
    elif y_choice == "Mean Daily Treatment TCons (µL / bee / day)":
        y_col, y_label = "mean_tcons", "Treatment Consumption (µL / bee / day)"
    elif y_choice == "Total Treatment TCons (µL / bee)":
        y_col, y_label = "total_tcons", "Total Treatment Consumption (µL / bee)"
    else:
        y_col, y_label = "mean_cons", "Food Consumption (µL / bee / day)"

    data_fp = (
        len(df_bees),
        tuple(sorted(df_bees["treatment"].unique().tolist())),
        tuple(sorted(df_bees["temp_panel"].unique().tolist())),
        round(float(df_bees[y_col].sum()), 4),
        lbl_mode,
        temp_mode,
        y_col,
    )

    if "multi_plot_images" not in st.session_state:
        st.session_state["multi_plot_images"] = {}

    thermal_bundle = {}

    # =========================================================================
    # PLOT 1: TEMPERATURE-FACETED INDIVIDUAL BEE CONSUMPTION BOXPLOT
    # =========================================================================
    st.markdown("---")
    st.subheader("1. Temperature-Faceted Individual Bee Consumption Boxplot")
    st.caption(
        "Panels represent **Temperatures** (`20°C`, `25°C / Room Temp`, `30°C`, `35°C`), "
        "X-axis shows **Pesticide Treatments & Controls**, Y-axis shows **Food Consumption (µL / bee)**, "
        "and each jittered dot represents **one individual bee**."
    )

    col_p1_a, col_p1_b = st.columns([1.6, 1.4])
    with col_p1_a:
        hue_opts = [
            "Treatment / Cohort (1 Box per Treatment)",
            "Survival Outcome (Survived vs. Deceased)",
        ]
        if has_any_tcons:
            hue_opts.append("Intake Type (Sucrose Cons vs. TCons)")
        p1_hue = st.selectbox("Legend Grouping (Box Color / Dodged Series):", hue_opts, index=0, key="therm_p1_hue")
    with col_p1_b:
        st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        p1_show_ref = st.checkbox("Show Control Mean Baseline (Dashed Line)", value=True, key="therm_p1_ref")

    df_p1 = df_bees.copy()
    y_col_p1, y_lbl_p1, hue_col_p1 = y_col, y_label, None
    if p1_hue == "Survival Outcome (Survived vs. Deceased)":
        hue_col_p1 = "status_label"
    elif p1_hue == "Intake Type (Sucrose Cons vs. TCons)" and has_any_tcons:
        use_tot = "Total" in y_choice
        c_col = "total_cons" if use_tot else "mean_cons"
        tc_col = "total_tcons" if use_tot else "mean_tcons"
        df_c = df_p1.copy()
        df_c["intake_val"] = df_c[c_col]
        df_c["intake_type"] = "Sucrose (Cons)"
        df_tc = df_p1.copy()
        df_tc["intake_val"] = df_tc[tc_col]
        df_tc["intake_type"] = "Treatment (TCons)"
        df_p1 = pd.concat([df_c, df_tc], ignore_index=True)
        y_col_p1 = "intake_val"
        y_lbl_p1 = "Total Food / Treatment Intake (µL / bee)" if use_tot else "Food / Treatment Intake (µL / bee / day)"
        hue_col_p1 = "intake_type"

    ref_val = None
    ref_lbl = None
    if p1_show_ref:
        ctrl_m = df_p1["treatment"].str.lower().str.contains("sucrose|control|ctrl", na=False)
        ref_val = float(df_p1.loc[ctrl_m, y_col_p1].mean()) if ctrl_m.any() else float(df_p1[y_col_p1].mean())
        ref_lbl = f"Control Mean ({ref_val:.1f} µL)"

    png1 = _get_or_render_thermal_png(
        ("p1", data_fp, p1_hue, p1_show_ref),
        lambda: generate_faceted_bee_consumption_boxplot(
            df_p1,
            y_col=y_col_p1,
            y_label=y_lbl_p1,
            x_col="treatment",
            panel_col="temp_panel",
            hue_col=hue_col_p1,
            show_ref_line=p1_show_ref,
            ref_line_val=ref_val,
            ref_line_label=ref_lbl,
            dpi=160,
        ),
    )

    st.session_state["multi_plot_images"]["temperature_faceted_bee_consumption_boxplot.png"] = png1
    thermal_bundle["01_temperature_faceted_bee_consumption_boxplot.png"] = png1

    st.download_button(
        "📥 Download Temperature-Faceted Boxplot (PNG)",
        data=png1,
        file_name="temperature_faceted_bee_consumption_boxplot.png",
        mime="image/png",
        key="dl_therm_tab_boxplot",
    )

    with st.expander("🔀 Alternate Boxplot View (Plot 1B): Side-by-Side Temperatures Under Shared Key / File Ending Letter", expanded=False):
        st.caption(
            "Groups files sharing the same **`key`** (or same **ending letter** like `A`, `B`, `C`... when `key` is blank) "
            "under a single treatment label on the X-axis, places **temperatures side by side** with shaded treatment bands, "
            "and adds a clean gap above the bottom legend."
        )
        png1b = _get_or_render_thermal_png(
            ("p1b", data_fp, p1_show_ref),
            lambda: generate_grouped_treatment_side_by_side_boxplot(
                df_bees,
                y_col=y_col,
                y_label=y_label,
                group_col="treatment_group",
                temp_col="temp_panel",
                show_ref_line=p1_show_ref,
                ref_line_val=ref_val,
                ref_line_label=ref_lbl,
                dpi=160,
            ),
        )

        st.session_state["multi_plot_images"]["side_by_side_treatment_temperature_boxplot.png"] = png1b
        thermal_bundle["01b_side_by_side_treatment_temperature_boxplot.png"] = png1b

        st.download_button(
            "📥 Download Side-by-Side Treatment Boxplot (PNG)",
            data=png1b,
            file_name="side_by_side_treatment_temperature_boxplot.png",
            mime="image/png",
            key="dl_therm_tab_boxplot_alt",
        )

    # =========================================================================
    # PLOT 2: TEMPERATURE × PESTICIDE MEAN CONSUMPTION POINT-RANGE PLOT
    # =========================================================================
    st.markdown("---")
    st.subheader("2. Temperature × Pesticide Mean Food Consumption Interaction Plot")
    st.caption(
        "Shows pesticide treatment / concentration effects across temperatures: "
        "**X-axis = Temperature (°C)**, **Y-axis = Mean Food Consumption (µL / bee)**, "
        "and **Colors & Marker Shapes = Pesticide Treatments & Controls** with error bars."
    )

    c_p2_1, c_p2_2 = st.columns([1.2, 1.2])
    with c_p2_1:
        p2_connect = st.checkbox("Connect Means Across Temperatures (Interaction Lines)", value=True, key="therm_p2_connect")
    with c_p2_2:
        p2_group_shared = st.checkbox("Group by Shared Treatment / Ending Letter (A–H)", value=True, key="therm_p2_grp")

    p2_hue_col = "treatment_group" if p2_group_shared else "treatment"
    png2 = _get_or_render_thermal_png(
        ("p2", data_fp, err_mode, p2_connect, p2_hue_col),
        lambda: generate_temp_pesticide_pointrange_plot(
            df_bees,
            y_col=y_col,
            y_label=f"Mean {y_label}" if not y_label.startswith("Mean") else y_label,
            x_col="temp_panel",
            hue_col=p2_hue_col,
            err_mode=err_mode,
            connect_lines=p2_connect,
            dpi=160,
        ),
    )

    st.session_state["multi_plot_images"]["temperature_pesticide_mean_consumption_pointrange.png"] = png2
    thermal_bundle["02_temperature_pesticide_mean_consumption_pointrange.png"] = png2

    st.download_button(
        "📥 Download Temperature × Pesticide Point-Range Plot (PNG)",
        data=png2,
        file_name="temperature_pesticide_mean_consumption_pointrange.png",
        mime="image/png",
        key="dl_therm_tab_pointrange",
    )

    with st.expander("🔀 Alternate Point-Range Views (Plot 2B & 2C): Color × Symbol Dual Encoding", expanded=False):
        st.caption(
            "Compare **Treatments** and **Temperatures/Conditions** side by side using both encoding conventions: "
            "**Plot 2B** (`Color = Treatment`, `Symbol = Temperature`) and **Plot 2C** (`Color = Temperature`, `Symbol = Treatment`)."
        )
        col_2bc_a, col_2bc_b = st.columns(2)
        with col_2bc_a:
            st.markdown("##### Plot 2B: Color = Treatment | Symbol = Temperature")
            png2b = _get_or_render_thermal_png(
                ("p2b", data_fp, err_mode, p2_connect),
                lambda: generate_dual_encoded_pointrange_plot(
                    df_bees,
                    y_col=y_col,
                    y_label=f"Mean {y_label}" if not y_label.startswith("Mean") else y_label,
                    group_col="treatment_group",
                    temp_col="temp_panel",
                    err_mode=err_mode,
                    encoding_mode="treat_color_temp_symbol",
                    connect_within_treatment=p2_connect,
                    dpi=130,
                ),
            )
            st.session_state["multi_plot_images"]["pointrange_treat_color_temp_symbol.png"] = png2b
            thermal_bundle["02b_pointrange_treat_color_temp_symbol.png"] = png2b
            st.download_button(
                "📥 Download Plot 2B (PNG)",
                data=png2b,
                file_name="pointrange_treat_color_temp_symbol.png",
                mime="image/png",
                key="dl_therm_tab_2b",
            )
        with col_2bc_b:
            st.markdown("##### Plot 2C: Color = Temperature | Symbol = Treatment")
            png2c = _get_or_render_thermal_png(
                ("p2c", data_fp, err_mode, p2_connect),
                lambda: generate_dual_encoded_pointrange_plot(
                    df_bees,
                    y_col=y_col,
                    y_label=f"Mean {y_label}" if not y_label.startswith("Mean") else y_label,
                    group_col="treatment_group",
                    temp_col="temp_panel",
                    err_mode=err_mode,
                    encoding_mode="temp_color_treat_symbol",
                    connect_within_treatment=p2_connect,
                    dpi=130,
                ),
            )
            st.session_state["multi_plot_images"]["pointrange_temp_color_treat_symbol.png"] = png2c
            thermal_bundle["02c_pointrange_temp_color_treat_symbol.png"] = png2c
            st.download_button(
                "📥 Download Plot 2C (PNG)",
                data=png2c,
                file_name="pointrange_temp_color_treat_symbol.png",
                mime="image/png",
                key="dl_therm_tab_2c",
            )

    # =========================================================================
    # PLOT 3: TEMPERATURE-FACETED VIOLIN + MINI-BOXPLOT + INDIVIDUAL BEE DOTS
    # =========================================================================
    st.markdown("---")
    st.subheader("3. Temperature-Faceted Violin & Individual Bee Distribution Plot")
    st.caption(
        "Violin distribution shape for food consumption across **Pesticide Treatments & Controls** (distinct colors), "
        "faceted into **separate panels per Temperature**, with inner mini-boxplots and **individual dots for each bee**."
    )

    p3_sig_brackets = st.checkbox("Show Pairwise Significance Brackets (* Mann-Whitney U, Bonferroni-adjusted)", value=True, key="therm_p3_sig")

    png3 = _get_or_render_thermal_png(
        ("p3", data_fp, p3_sig_brackets),
        lambda: generate_temp_faceted_violin_plot(
            df_bees,
            y_col=y_col,
            y_label=y_label,
            x_col="treatment",
            panel_col="temp_panel",
            show_sig_brackets=p3_sig_brackets,
            dpi=160,
        ),
    )

    st.session_state["multi_plot_images"]["temperature_faceted_violin_consumption.png"] = png3
    thermal_bundle["03_temperature_faceted_violin_consumption.png"] = png3

    st.download_button(
        "📥 Download Temperature-Faceted Violin Plot (PNG)",
        data=png3,
        file_name="temperature_faceted_violin_consumption.png",
        mime="image/png",
        key="dl_therm_tab_violin",
    )

    with st.expander("🔀 Alternate Violin View (Plot 3B): Side-by-Side Temperatures per Treatment (Shaded Bands)", expanded=False):
        st.caption(
            "Places **30°C and Room Temp side by side** under each unified Treatment (`Treatment A`..`Treatment H` or shared `key`) "
            "with shaded treatment bands and significance brackets (`*`) comparing temperatures within each treatment."
        )
        png3b = _get_or_render_thermal_png(
            ("p3b", data_fp, p3_sig_brackets),
            lambda: generate_grouped_treatment_side_by_side_violin_plot(
                df_bees,
                y_col=y_col,
                y_label=y_label,
                group_col="treatment_group",
                temp_col="temp_panel",
                show_sig_brackets=p3_sig_brackets,
                dpi=160,
            ),
        )
        st.session_state["multi_plot_images"]["side_by_side_treatment_violin_plot.png"] = png3b
        thermal_bundle["03b_side_by_side_treatment_violin_plot.png"] = png3b
        st.download_button(
            "📥 Download Side-by-Side Treatment Violin Plot (PNG)",
            data=png3b,
            file_name="side_by_side_treatment_violin_plot.png",
            mime="image/png",
            key="dl_therm_tab_violin_alt",
        )

    # =========================================================================
    # PLOT 4: INDIVIDUAL BEE (B1–B14) × TREATMENT & TEMPERATURE HEATMAP
    # =========================================================================
    st.markdown("---")
    st.subheader("4. Individual Bee (B1–B14) × Treatment & Temperature Heatmap")
    st.caption(
        "Rows show **Individual Bees (`B1` to `B14`)**, columns show **Experimental Treatments & Temperatures**, "
        "and color intensity represents the **Amount of Food Consumed (µL / bee)** (gray `×` indicates no observation)."
    )

    c_p4_1, c_p4_2 = st.columns([1.0, 1.4])
    with c_p4_1:
        p4_show_vals = st.checkbox("Show Numeric Consumption Values Inside Cells", value=False, key="therm_p4_vals")
    with c_p4_2:
        p4_col_order = st.radio(
            "Column Order:",
            ["Side-by-Side by Treatment (A: 30°C | RT)", "Grouped by Temperature (All 30°C | All RT)"],
            index=0,
            horizontal=True,
            key="therm_p4_order",
        )
    p4_grp_treat = p4_col_order.startswith("Side-by-Side")

    png4 = _get_or_render_thermal_png(
        ("p4", data_fp, p4_show_vals, p4_grp_treat),
        lambda: generate_bee_treatment_temp_heatmap(
            df_bees,
            y_col=y_col,
            cbar_label=f"Amount of food consumed ({y_label.split('(')[-1].rstrip(')')})",
            show_values=p4_show_vals,
            group_by_treatment=p4_grp_treat,
            dpi=160,
        ),
    )

    st.session_state["multi_plot_images"]["bee_treatment_temperature_heatmap.png"] = png4
    thermal_bundle["04_bee_treatment_temperature_heatmap.png"] = png4

    st.download_button(
        "📥 Download Bee × Treatment & Temperature Heatmap (PNG)",
        data=png4,
        file_name="bee_treatment_temperature_heatmap.png",
        mime="image/png",
        key="dl_therm_tab_heatmap",
    )

    with st.expander("🎨 Alternate Heatmap View (Plot 4B): Multi-Temperature Color-Coded Heatmap Legends", expanded=False):
        st.caption(
            "Uses **distinct color scales and separate colorbar legends for each temperature** "
            "(e.g. Blues for 30°C, Greens for Room Temp) so side-by-side treatment columns are visually distinct."
        )
        png4b = _get_or_render_thermal_png(
            ("p4b", data_fp, p4_show_vals, p4_grp_treat),
            lambda: generate_bee_treatment_multicolor_heatmap(
                df_bees,
                y_col=y_col,
                unit_label=y_label.split("(")[-1].rstrip(")"),
                show_values=p4_show_vals,
                group_by_treatment=p4_grp_treat,
                dpi=160,
            ),
        )

        st.session_state["multi_plot_images"]["bee_treatment_multicolor_heatmap.png"] = png4b
        thermal_bundle["04b_bee_treatment_multicolor_heatmap.png"] = png4b

        st.download_button(
            "📥 Download Multi-Temperature Color Heatmap (PNG)",
            data=png4b,
            file_name="bee_treatment_multicolor_heatmap.png",
            mime="image/png",
            key="dl_therm_tab_heatmap_alt",
        )

    # =========================================================================
    # PLOT 5: TEMPERATURE-FACETED DAILY INDIVIDUAL & MEAN CONSUMPTION TRAJECTORIES
    # =========================================================================
    st.markdown("---")
    st.subheader("5. Temperature-Faceted Daily Individual & Mean Consumption Trajectories")
    st.caption(
        "X-axis = **Experimental Day** (post-2h starvation), Y-axis = **Food Consumption (µL / bee)**, "
        "**Thin lines** = individual bees, **Thick lines** = average consumption per treatment/control, "
        "and **Separate panels** = experimental temperatures."
    )

    c_p5_1, c_p5_2, c_p5_3 = st.columns([1.2, 1.0, 1.0])
    with c_p5_1:
        p5_alive_only = st.checkbox("Surviving Bees Only (Exclude days after death)", value=True, key="therm_p5_alive")
    with c_p5_2:
        p5_show_dots = st.checkbox("Show Individual Bee Dots", value=True, key="therm_p5_dots")
    with c_p5_3:
        p5_show_sem = st.checkbox("Show ±1 SEM Dashed Bands", value=True, key="therm_p5_sem")

    use_tcons_traj = "TCons" in y_choice
    df_traj = extract_daily_bee_trajectories(
        batches_with_cons,
        label_mode=lbl_mode,
        temp_mode=temp_mode,
        use_tcons=use_tcons_traj,
        alive_only=p5_alive_only,
    )

    png5 = _get_or_render_thermal_png(
        ("p5", data_fp, p5_alive_only, p5_show_dots, p5_show_sem, use_tcons_traj),
        lambda: generate_temp_faceted_daily_trajectories_plot(
            df_traj,
            y_label="Treatment Consumption (µL / bee)" if use_tcons_traj else "Food Consumption (µL / bee)",
            show_dots=p5_show_dots,
            show_sem_bands=p5_show_sem,
            dpi=160,
        ),
    )

    st.session_state["multi_plot_images"]["temperature_faceted_daily_trajectories.png"] = png5
    thermal_bundle["05_temperature_faceted_daily_trajectories.png"] = png5

    st.download_button(
        "📥 Download Daily Individual & Mean Trajectories Plot (PNG)",
        data=png5,
        file_name="temperature_faceted_daily_trajectories.png",
        mime="image/png",
        key="dl_therm_tab_traj",
    )

    with st.expander("🔀 Alternate Trajectory View (Plot 5B): Facet by Treatment (Compare 30°C vs Room Temp Inside Each Panel)", expanded=False):
        st.caption(
            "Dedicated panel for each Treatment (`Treatment A`..`Treatment H` or shared `key`), "
            "comparing **30°C vs Room Temp** daily trajectories directly inside the same panel."
        )
        png5b = _get_or_render_thermal_png(
            ("p5b", data_fp, p5_alive_only, p5_show_dots, p5_show_sem, use_tcons_traj),
            lambda: generate_treatment_faceted_daily_trajectories_plot(
                df_traj,
                y_label="Treatment Consumption (µL / bee)" if use_tcons_traj else "Food Consumption (µL / bee)",
                show_dots=p5_show_dots,
                show_sem_bands=p5_show_sem,
                dpi=160,
            ),
        )
        st.session_state["multi_plot_images"]["treatment_faceted_daily_trajectories.png"] = png5b
        thermal_bundle["05b_treatment_faceted_daily_trajectories.png"] = png5b
        st.download_button(
            "📥 Download Treatment-Faceted Trajectories Plot (PNG)",
            data=png5b,
            file_name="treatment_faceted_daily_trajectories.png",
            mime="image/png",
            key="dl_therm_tab_traj_alt",
        )

    # =========================================================================
    # SUMMARY TABLE & COMBINED ZIP EXPORT
    # =========================================================================
    st.markdown("---")
    st.subheader("📋 Temperature × Treatment Consumption Summary Table")

    grp_df = (
        df_bees.groupby(["temp_panel", "treatment"], as_index=False)[y_col]
        .agg(
            N_Bees="count",
            Mean="mean",
            SD="std",
            Median="median",
        )
        .fillna(0.0)
    )
    grp_df["SEM"] = grp_df.apply(lambda r: r["SD"] / np.sqrt(r["N_Bees"]) if r["N_Bees"] > 1 else 0.0, axis=1)
    grp_df = grp_df.rename(columns={"temp_panel": "Temperature Panel", "treatment": "Treatment / Control"})
    st.dataframe(grp_df.round(3), use_container_width=True)

    summary_csv = grp_df.to_csv(index=False).encode("utf-8")
    indiv_csv = df_bees.to_csv(index=False).encode("utf-8")
    thermal_bundle["temperature_treatment_summary.csv"] = summary_csv
    thermal_bundle["individual_bee_consumption_records.csv"] = indiv_csv

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn, data in thermal_bundle.items():
            zf.writestr(fn, data)
    zip_bytes = zbuf.getvalue()

    zip_placeholder.download_button(
        "📦 Download All Thermal & Pesticide Plots (ZIP)",
        data=zip_bytes,
        file_name="temperature_pesticide_consumption_plots.zip",
        mime="application/zip",
        key="dl_therm_zip_top",
    )

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "📊 Download Summary Table (CSV)",
            data=summary_csv,
            file_name="temperature_treatment_summary.csv",
            mime="text/csv",
            key="dl_therm_summary_csv",
        )
    with c_dl2:
        st.download_button(
            "🐝 Download Individual Bee Data (CSV)",
            data=indiv_csv,
            file_name="individual_bee_consumption_records.csv",
            mime="text/csv",
            key="dl_therm_indiv_csv",
        )
