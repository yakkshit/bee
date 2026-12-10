"""
Multi-Cohort Sucrose Consumption & Feeding Kinetics Comparative Module.
Compares daily sucrose intake, day-by-day cohort feeding dynamics,
cumulative nutritional intake, and Kaplan-Meier feeding cessation kinetics (time-to-anorexia).
"""
import io
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from modules.core.cohort_manager import compute_adaptive_marker_sizes


def render_multi_consumption_analysis(processed_batches, settings=None, multi_plot_images=None):
    """
    Renders the dedicated Multi-Cohort Sucrose Consumption Comparative Analysis section.
    Includes:
    1. Daily Mean Sucrose Consumption Across All Days (Line Plot with SEM ribbons)
    2. Day-by-Day Grouped Bar Chart of Sucrose Consumption (comparing all cohorts on each day)
    3. Multi-Cohort Kaplan-Meier Feeding Cessation (Anorexia Endpoint) Step Curves
    4. Cumulative Mean Sucrose Intake Over Time
    5. Cohort × Day Sucrose Intake Heatmap Matrix
    6. Individual Bee Total Intake vs Survival Time Joint Scatter
    7. Multi-Cohort Consumption Summary Table & CSV Export
    """
    if settings is None:
        settings = {}
    if multi_plot_images is None:
        multi_plot_images = {}

    line_width = settings.get('line_width', 2.4)
    marker_size = settings.get('marker_size', 7.0)
    jitter_val = settings.get('jitter_val', 0.015)

    # Filter batches that have valid consumption data
    batches_with_cons = [b for b in processed_batches if b.get('has_consumption', False)]

    if not batches_with_cons:
        st.info("ℹ️ **Sucrose Consumption Data Not Detected**: The currently active files do not contain consumption entries (e.g. `Cons 1 (µL)`). To unlock multi-cohort feeding kinetics, upload observation sheets with consumption columns or use the default benchmark cohorts.")
        return

    st.markdown("---")
    col_mc_head, col_mc_zip = st.columns([2.6, 1.4])
    with col_mc_head:
        st.header("🍯 5. Multi-Cohort Sucrose Consumption Comparative Analysis")
        st.caption("Comparative feeding kinetics across cohorts: evaluate whether chemical treatments induced **sublethal antifeedant deterrence (anorexia)**, track day-by-day feeding dynamics, and assess the correlation between nutrient consumption and bee longevity.")
    with col_mc_zip:
        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
        multi_cons_zip_placeholder = st.empty()

    multi_cons_plots = {}

    # Top KPI Metrics Cards
    cohort_avg_intakes = []
    total_cohort_intakes = []
    all_bees_count = sum(b['num_bees'] for b in batches_with_cons)

    for b in batches_with_cons:
        d_mean = b.get('daily_mean_cons', np.array([]))
        b_disp = b.get('name') or b.get('key') or b.get('filename') or b.get('orig_name', 'Dataset')
        if len(d_mean) > 0:
            cohort_avg_intakes.append((b_disp, float(np.mean(d_mean))))
        all_c = b.get('daily_all_cons', [])
        if all_c:
            total_cohort_intakes.append(float(np.sum(all_c)))

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        if cohort_avg_intakes:
            highest_cohort = max(cohort_avg_intakes, key=lambda x: x[1])
            st.markdown(f'<div class="kpi-card"><div class="kpi-val">{highest_cohort[1]:.1f} µL</div><div class="kpi-label">Highest Intake ({highest_cohort[0]})</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="kpi-card"><div class="kpi-val">N/A</div><div class="kpi-label">Highest Intake</div></div>', unsafe_allow_html=True)
    with kpi2:
        if cohort_avg_intakes:
            lowest_cohort = min(cohort_avg_intakes, key=lambda x: x[1])
            st.markdown(f'<div class="kpi-card"><div class="kpi-val">{lowest_cohort[1]:.1f} µL</div><div class="kpi-label">Lowest Intake ({lowest_cohort[0]})</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="kpi-card"><div class="kpi-val">N/A</div><div class="kpi-label">Lowest Intake</div></div>', unsafe_allow_html=True)
    with kpi3:
        if len(cohort_avg_intakes) >= 2:
            base_val = cohort_avg_intakes[0][1]
            min_val = min(x[1] for x in cohort_avg_intakes)
            deficit_pct = ((min_val - base_val) / base_val * 100.0) if base_val > 0 else 0.0
            st.markdown(f'<div class="kpi-card"><div class="kpi-val">{deficit_pct:.1f}%</div><div class="kpi-label">Max Feeding Reduction vs Baseline</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="kpi-card"><div class="kpi-val">0.0%</div><div class="kpi-label">Feeding Deficit</div></div>', unsafe_allow_html=True)
    with kpi4:
        tot_all_str = f"{sum(total_cohort_intakes):.0f} µL" if total_cohort_intakes else "N/A"
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">{tot_all_str}</div><div class="kpi-label">Total Sucrose Consumed (All Cohorts)</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive scope toggle and cohort label format switch
    col_scope1, col_scope2 = st.columns([2.5, 1.5])
    with col_scope1:
        calc_scope = st.radio(
            "Calculation Scope for Daily Consumption:",
            [
                "All Bees (Cohort Overall Intake - Total Consumption / Starting N)",
                "Surviving Bees Only (Physiological Intake per Live Bee on Day d)"
            ],
            index=0,
            horizontal=True,
            key="multi_cons_scope_radio",
            help="All Bees divides total consumption on day d by initial N (captures population-level nutritional depletion). Surviving Bees Only computes mean consumption exclusively among bees confirmed alive on that day."
        )
    with col_scope2:
        show_sem_ribbon = st.checkbox("Show ± SEM Error Ribbons / Bars", value=True, key="multi_cons_sem_check")
        cohort_label_mode = st.radio(
            "Legend Labels:",
            ["Key / Display Name", "Treatment Solution (Code)", "File Name"],
            index=0,
            horizontal=True,
            key="multi_cons_lbl_mode",
            help="Switch between dataset Keys (display names), standardized treatment cohort names, and raw filenames in plot legends."
        )

    use_alive_only = "Surviving" in calc_scope

    def get_c_label(b_item):
        if cohort_label_mode == "Treatment Solution (Code)":
            t_lbl = b_item.get('code_name') or b_item.get('cohort_name') or b_item.get('treatment') or b_item.get('cohort')
            if t_lbl and str(t_lbl).lower() not in ['none', 'blinded', 'nan', '']:
                return str(t_lbl)
        elif cohort_label_mode == "File Name":
            return b_item.get('filename') or b_item.get('orig_name') or b_item.get('name', 'Cohort')
        # Default: Key / Display Name (e.g. 5% Acetone1, 50% Sucrose Solution)
        disp_name = b_item.get('name') or b_item.get('key')
        if disp_name and str(disp_name).strip():
            return str(disp_name).strip()
        return b_item.get('filename') or b_item.get('orig_name', 'Cohort')

    has_any_tcons = any(b.get('has_tconsumption', False) for b in batches_with_cons)

    # Find global day range across batches
    max_days_count = max(b['num_days'] for b in batches_with_cons)
    ref_batch = max(batches_with_cons, key=lambda b: b['num_days'])
    day_labels_ref = ref_batch.get('day_labels', [f"Day {d+1}" for d in range(max_days_count)])

    # =========================================================================
    # PLOT 5.1: DAILY MEAN CONSUMPTION ACROSS ALL DAYS (LINE COMPARISON)
    # =========================================================================
    st.subheader("5.1 Daily Mean Consumption Across All Observation Days")
    st.caption("Direct time-series comparison of daily consumption (µL/bee/day) across all cohorts. Shaded ribbons depict ± Standard Error of Mean (SEM) uncertainty; sample degrees of freedom: $df = N_{\\mathrm{alive}} - 1$.")

    tab_l_sucrose, tab_l_tcons, tab_l_dual = st.tabs([
        "🍯 Daily Sucrose Trajectories (Cons)",
        "🧪 Daily Treatment Trajectories (TCons)",
        "⚖️ Dual Trajectory Comparison (Sucrose vs. Treatment)"
    ])

    num_batches = len(batches_with_cons)

    with tab_l_sucrose:
        fig_cons_lines, ax_cl = plt.subplots(figsize=(10.5, 6.0), dpi=130)
        ax_cl.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

        x_cons_all = [np.arange(1, b['num_days'] + 1) for b in batches_with_cons]
        y_cons_all = [
            b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
            for b in batches_with_cons
        ]
        adaptive_sizes_cons = compute_adaptive_marker_sizes(
            x_cons_all, y_cons_all,
            base_size=marker_size, size_step=2.4,
            tol_x=0.08, tol_y=0.45
        )

        legend_handles_cons = []
        for idx, b in enumerate(batches_with_cons):
            n_days_b = b['num_days']
            x_raw = np.arange(1, n_days_b + 1)
            offset = (idx - (num_batches - 1) / 2.0) * 0.08
            x_jittered = x_raw + offset

            mean_series = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
            sem_series = b.get('daily_alive_sem_cons', b.get('daily_sem_cons')) if use_alive_only else b.get('daily_sem_cons')

            if len(mean_series) == 0:
                continue

            if show_sem_ribbon and len(sem_series) == len(mean_series):
                ax_cl.fill_between(
                    x_jittered,
                    np.clip(mean_series - sem_series, 0, None),
                    mean_series + sem_series,
                    color=b['color'], alpha=0.15, zorder=2
                )

            ax_cl.plot(
                x_jittered, mean_series,
                color=b['color'], linestyle=b['linestyle'],
                linewidth=line_width, zorder=3
            )
            b_c_sz = adaptive_sizes_cons[idx]
            ax_cl.scatter(
                x_jittered, mean_series,
                s=b_c_sz**2,
                color=b['color'], marker=b['marker'],
                edgecolor='black', linewidth=1.1,
                zorder=4 + (num_batches - idx)
            )

            b_lbl = get_c_label(b)
            legend_handles_cons.append(
                Line2D([0], [0], color=b['color'], marker=b['marker'], linestyle=b['linestyle'],
                       linewidth=line_width, markersize=marker_size, markeredgecolor='black',
                       label=b_lbl)
            )

        ax_cl.set_xlabel('Observation Day', fontsize=12.5, fontweight='bold', labelpad=8)
        ax_cl.set_ylabel('Sucrose Consumption (µL / bee / day)', fontsize=12.5, fontweight='bold', labelpad=8)
        ax_cl.set_xticks(np.arange(1, max_days_count + 1))
        ax_cl.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=10, fontweight='bold')
        ax_cl.set_xlim(0.5, max_days_count + 0.5)
        ax_cl.set_ylim(-0.5, None)
        ax_cl.spines['top'].set_visible(False)
        ax_cl.spines['right'].set_visible(False)

        num_cols_leg = min(3, max(1, num_batches))
        ax_cl.legend(handles=legend_handles_cons, loc='lower center', bbox_to_anchor=(0.5, 1.02),
                     ncol=num_cols_leg, frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=9.0)
        fig_cons_lines.tight_layout()
        st.pyplot(fig_cons_lines)

        buf_cl = io.BytesIO()
        fig_cons_lines.savefig(buf_cl, format="png", dpi=300, bbox_inches='tight')
        multi_plot_images['daily_sucrose_consumption_comparison.png'] = buf_cl.getvalue()
        multi_cons_plots['01_multi_daily_sucrose_consumption_lines.png'] = buf_cl.getvalue()
        st.download_button("📥 Download Daily Sucrose Consumption Line Chart (PNG)", data=buf_cl.getvalue(),
                           file_name="daily_sucrose_consumption_comparison.png", mime="image/png", key="dl_multi_cons_lines")
        plt.close(fig_cons_lines)

    with tab_l_tcons:
        if has_any_tcons:
            fig_tcl_lines, ax_tcl = plt.subplots(figsize=(10.5, 6.0), dpi=130)
            ax_tcl.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

            x_tcons_all = [np.arange(1, b['num_days'] + 1) for b in batches_with_cons]
            y_tcons_all = [
                b.get('daily_alive_mean_tcons', b.get('daily_mean_tcons')) if use_alive_only else b.get('daily_mean_tcons')
                for b in batches_with_cons
            ]
            adaptive_sizes_tcons = compute_adaptive_marker_sizes(
                x_tcons_all, y_tcons_all,
                base_size=marker_size, size_step=2.4,
                tol_x=0.08, tol_y=0.45
            )

            legend_handles_tcons = []
            for idx, b in enumerate(batches_with_cons):
                n_days_b = b['num_days']
                x_raw = np.arange(1, n_days_b + 1)
                offset = (idx - (num_batches - 1) / 2.0) * 0.08
                x_jittered = x_raw + offset

                mean_tseries = b.get('daily_alive_mean_tcons', b.get('daily_mean_tcons')) if use_alive_only else b.get('daily_mean_tcons')
                sem_tseries = b.get('daily_alive_sem_tcons', b.get('daily_sem_tcons')) if use_alive_only else b.get('daily_sem_tcons')

                if len(mean_tseries) == 0:
                    continue

                if show_sem_ribbon and len(sem_tseries) == len(mean_tseries):
                    ax_tcl.fill_between(
                        x_jittered,
                        np.clip(mean_tseries - sem_tseries, 0, None),
                        mean_tseries + sem_tseries,
                        color=b['color'], alpha=0.15, zorder=2
                    )

                ax_tcl.plot(
                    x_jittered, mean_tseries,
                    color=b['color'], linestyle=b['linestyle'],
                    linewidth=line_width, zorder=3
                )
                b_tc_sz = adaptive_sizes_tcons[idx]
                ax_tcl.scatter(
                    x_jittered, mean_tseries,
                    s=b_tc_sz**2,
                    color=b['color'], marker=b['marker'],
                    edgecolor='black', linewidth=1.1,
                    zorder=4 + (num_batches - idx)
                )

                b_lbl = get_c_label(b)
                legend_handles_tcons.append(
                    Line2D([0], [0], color=b['color'], marker=b['marker'], linestyle=b['linestyle'],
                           linewidth=line_width, markersize=marker_size, markeredgecolor='black',
                           label=b_lbl)
                )

            ax_tcl.set_xlabel('Observation Day', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_tcl.set_ylabel('Treatment Intake (µL / bee / day)', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_tcl.set_xticks(np.arange(1, max_days_count + 1))
            ax_tcl.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=10, fontweight='bold')
            ax_tcl.set_xlim(0.5, max_days_count + 0.5)
            ax_tcl.set_ylim(-0.2, None)
            ax_tcl.spines['top'].set_visible(False)
            ax_tcl.spines['right'].set_visible(False)

            num_cols_leg = min(3, max(1, num_batches))
            ax_tcl.legend(handles=legend_handles_tcons, loc='lower center', bbox_to_anchor=(0.5, 1.02),
                          ncol=num_cols_leg, frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=9.0)
            fig_tcl_lines.tight_layout()
            st.pyplot(fig_tcl_lines)

            buf_tcl = io.BytesIO()
            fig_tcl_lines.savefig(buf_tcl, format="png", dpi=300, bbox_inches='tight')
            multi_plot_images['daily_treatment_consumption_comparison.png'] = buf_tcl.getvalue()
            multi_cons_plots['01b_multi_daily_treatment_consumption_lines.png'] = buf_tcl.getvalue()
            st.download_button("📥 Download Daily Treatment Consumption Line Chart (PNG)", data=buf_tcl.getvalue(),
                               file_name="daily_treatment_consumption_comparison.png", mime="image/png", key="dl_multi_tcons_lines")
            plt.close(fig_tcl_lines)
        else:
            st.info("ℹ️ No Treatment Consumption ('TCons') columns detected in the active datasets.")

    with tab_l_dual:
        if has_any_tcons:
            fig_dual_l, (ax_dl1, ax_dl2) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=130, sharex=True)
            ax_dl1.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
            ax_dl2.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

            handles_dual = []
            for idx, b in enumerate(batches_with_cons):
                n_days_b = b['num_days']
                x_raw = np.arange(1, n_days_b + 1)
                offset = (idx - (num_batches - 1) / 2.0) * 0.08
                x_jittered = x_raw + offset

                m_cons = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
                m_tcons = b.get('daily_alive_mean_tcons', b.get('daily_mean_tcons')) if use_alive_only else b.get('daily_mean_tcons')

                if len(m_cons) > 0:
                    ax_dl1.plot(x_jittered, m_cons, color=b['color'], marker=b['marker'], linewidth=line_width, markersize=marker_size, markeredgecolor='black')
                if len(m_tcons) > 0:
                    ax_dl2.plot(x_jittered, m_tcons, color=b['color'], marker=b['marker'], linewidth=line_width, markersize=marker_size, markeredgecolor='black')

                b_lbl = get_c_label(b)
                handles_dual.append(Line2D([0], [0], color=b['color'], marker=b['marker'], linewidth=line_width, markersize=marker_size, markeredgecolor='black', label=b_lbl))

            ax_dl1.set_title("Sucrose Consumption (Cons)", fontsize=12.5, fontweight='bold', pad=10)
            ax_dl1.set_xlabel("Observation Day", fontsize=11.5, fontweight='bold')
            ax_dl1.set_ylabel("Sucrose Intake (µL / bee)", fontsize=11.5, fontweight='bold')
            ax_dl1.spines['top'].set_visible(False)
            ax_dl1.spines['right'].set_visible(False)

            ax_dl2.set_title("Treatment Solution Consumption (TCons)", fontsize=12.5, fontweight='bold', pad=10)
            ax_dl2.set_xlabel("Observation Day", fontsize=11.5, fontweight='bold')
            ax_dl2.set_ylabel("Treatment Intake (µL / bee)", fontsize=11.5, fontweight='bold')
            ax_dl2.spines['top'].set_visible(False)
            ax_dl2.spines['right'].set_visible(False)

            ax_dl1.set_xticks(np.arange(1, max_days_count + 1))
            ax_dl1.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=9.5, fontweight='bold')

            fig_dual_l.legend(handles=handles_dual, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=min(4, num_batches), frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=9.0)
            fig_dual_l.tight_layout(rect=[0, 0.06, 1.0, 1.0])
            st.pyplot(fig_dual_l)

            buf_dual_l = io.BytesIO()
            fig_dual_l.savefig(buf_dual_l, format="png", dpi=300, bbox_inches='tight')
            multi_plot_images['dual_consumption_trajectories.png'] = buf_dual_l.getvalue()
            st.download_button("📥 Download Dual Consumption Trajectories (PNG)", data=buf_dual_l.getvalue(), file_name="dual_consumption_trajectories.png", mime="image/png", key="dl_dual_cons_trajectories")
            plt.close(fig_dual_l)
        else:
            st.info("ℹ️ No Treatment Consumption ('TCons') columns detected in the active datasets.")

    st.markdown("---")

    # =========================================================================
    # PLOT 5.2: DAY-BY-DAY GROUPED BAR CHART OF SUCROSE & TREATMENT CONSUMPTION
    # =========================================================================
    st.subheader("5.2 Day-by-Day Grouped Bar Chart Comparison")
    st.caption("Granular day-by-day comparison of intake: directly compares the average intake across all cohorts on each individual experimental day. Whiskers denote selected dispersion metric (SEM / SD); degrees of freedom: $df = N_{\\mathrm{alive}} - 1$.")

    col_gb_ctrl1, col_gb_ctrl2 = st.columns([2.2, 1.8])
    with col_gb_ctrl1:
        gb_view_opt = st.radio(
            "Plot Layout Comparison Mode:",
            [
                "📊 Grouped Bars (All-in-One)",
                "🗂️ Faceted Panels (Small Multiples - Overlap-Free)",
                "📈 Trajectory Lines with Error Whiskers"
            ],
            index=0,
            horizontal=True,
            key="gb_shared_view_mode",
            help="Switch between grouped bars, dedicated faceted panels for each cohort, or trajectory lines to eliminate bar crowding."
        )
    with col_gb_ctrl2:
        whisker_choice = st.radio(
            "Error Whisker Metric (Black on each bar):",
            ["±1 Standard Error (SEM)", "±1 Standard Deviation (SD)", "None (Clean Bars)"],
            index=0,
            horizontal=True,
            key="gb_shared_whisker_choice",
            help="Black whiskers on bars indicate dispersion. SEM = SD / √N (precision of mean); SD = sample dispersion across individual bees."
        )

    whisker_label = (
        "Black Whisker: ±1 SEM (SE of Mean)" if whisker_choice == "±1 Standard Error (SEM)"
        else ("Black Whisker: ±1 SD (Sample Std Dev)" if whisker_choice == "±1 Standard Deviation (SD)" else None)
    )

    def get_cohort_dispersion(b, is_tcons=False):
        if whisker_choice == "None (Clean Bars)":
            return None
        if not is_tcons:
            if whisker_choice == "±1 Standard Error (SEM)":
                return b.get('daily_alive_sem_cons', b.get('daily_sem_cons')) if use_alive_only else b.get('daily_sem_cons')
            else:
                sd = b.get('daily_alive_sd_cons', b.get('daily_sd_cons')) if use_alive_only else b.get('daily_sd_cons')
                if sd is None or len(sd) == 0:
                    sem = b.get('daily_alive_sem_cons', b.get('daily_sem_cons')) if use_alive_only else b.get('daily_sem_cons')
                    n_bees = max(1, len(b.get('individual_bees', [])))
                    sd = np.array(sem) * np.sqrt(n_bees)
                return sd
        else:
            if whisker_choice == "±1 Standard Error (SEM)":
                return b.get('daily_alive_sem_tcons', b.get('daily_sem_tcons')) if use_alive_only else b.get('daily_sem_tcons')
            else:
                sd = b.get('daily_alive_sd_tcons', b.get('daily_sd_tcons')) if use_alive_only else b.get('daily_sd_tcons')
                if sd is None or len(sd) == 0:
                    sem = b.get('daily_alive_sem_tcons', b.get('daily_sem_tcons')) if use_alive_only else b.get('daily_sem_tcons')
                    n_bees = max(1, len(b.get('individual_bees', [])))
                    sd = np.array(sem) * np.sqrt(n_bees)
                return sd

    tab_gb_sucrose, tab_gb_tcons, tab_gb_dual = st.tabs([
        "🍯 Sucrose Consumption (Cons)",
        "🧪 Treatment Consumption (TCons)",
        "⚖️ Dual Intake Comparison (Cons vs. TCons)"
    ])

    total_bar_width = 0.82
    single_bar_width = total_bar_width / max(1, num_batches)
    day_indices = np.arange(max_days_count)

    with tab_gb_sucrose:
        if gb_view_opt == "🗂️ Faceted Panels (Small Multiples - Overlap-Free)":
            n_facets = len(batches_with_cons)
            n_cols = min(3, max(1, n_facets))
            n_rows = (n_facets + n_cols - 1) // n_cols
            fig_grouped_bars, axes_faceted = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.6 * n_rows), dpi=130, sharey=True)
            if n_facets == 1:
                axes_list = [axes_faceted]
            elif hasattr(axes_faceted, 'flatten'):
                axes_list = list(axes_faceted.flatten())
            else:
                axes_list = list(axes_faceted)

            global_max_cons = max([max(b.get('daily_alive_mean_cons', b.get('daily_mean_cons', [5.0]))) for b in batches_with_cons], default=15.0)

            for idx, b in enumerate(batches_with_cons):
                ax_f = axes_list[idx]
                mean_series = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
                err_series = get_cohort_dispersion(b, is_tcons=False)
                d_count = len(mean_series)
                d_x = np.arange(d_count)
                b_lbl = get_c_label(b)

                ax_f.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', axis='y', zorder=1)
                ax_f.bar(
                    d_x, mean_series,
                    width=0.65,
                    yerr=err_series if err_series is not None else None,
                    capsize=2.2,
                    error_kw=dict(elinewidth=0.9, ecolor='#0f172a', capthick=0.9),
                    color=b['color'], edgecolor='black', linewidth=1.1,
                    zorder=3
                )
                ax_f.set_title(b_lbl, fontsize=11.5, fontweight='bold', pad=8, color=b['color'])
                ax_f.set_xticks(d_x)
                ax_f.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"D{i+1}" for i in range(d_count)], rotation=45, ha='right', fontsize=8.5, fontweight='bold')
                ax_f.set_ylim(0, global_max_cons * 1.25)
                ax_f.spines['top'].set_visible(False)
                ax_f.spines['right'].set_visible(False)

                if idx % n_cols == 0:
                    ax_f.set_ylabel('Sucrose Intake (µL / bee)', fontsize=10, fontweight='bold')
                if idx >= (n_rows - 1) * n_cols:
                    ax_f.set_xlabel('Observation Day', fontsize=10, fontweight='bold')

            for un_i in range(n_facets, len(axes_list)):
                axes_list[un_i].set_visible(False)

            fig_grouped_bars.tight_layout()
            st.pyplot(fig_grouped_bars)

        elif gb_view_opt == "📈 Trajectory Lines with Error Whiskers":
            fig_grouped_bars, ax_ln = plt.subplots(figsize=(12.5, 5.8), dpi=130)
            ax_ln.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

            for idx, b in enumerate(batches_with_cons):
                mean_series = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
                err_series = get_cohort_dispersion(b, is_tcons=False)
                b_lbl = get_c_label(b)
                offset = (idx - (num_batches - 1) / 2.0) * jitter_val * 4.0
                d_x = np.arange(1, len(mean_series) + 1) + offset

                ax_ln.plot(
                    d_x, mean_series,
                    color=b['color'], marker=b['marker'], linestyle=b['linestyle'],
                    linewidth=line_width, markersize=marker_size, markeredgecolor='black',
                    label=b_lbl, zorder=3
                )
                if err_series is not None:
                    ax_ln.errorbar(
                        d_x, mean_series, yerr=err_series,
                        fmt='none', ecolor=b['color'], elinewidth=1.1, capsize=2.2, capthick=0.9, zorder=4
                    )

            ax_ln.set_xlabel('Observation Day', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_ln.set_ylabel('Sucrose Intake (µL / bee)', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_ln.set_xticks(np.arange(1, max_days_count + 1))
            ax_ln.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=10, fontweight='bold')
            ax_ln.set_xlim(0.5, max_days_count + 0.5)
            ax_ln.set_ylim(0, None)
            ax_ln.spines['top'].set_visible(False)
            ax_ln.spines['right'].set_visible(False)

            fig_grouped_bars.subplots_adjust(left=0.08, right=0.74, top=0.92, bottom=0.14)
            handles_ln, labels_ln = ax_ln.get_legend_handles_labels()
            if whisker_label:
                handles_ln.append(Line2D([0], [0], color='#1e293b', marker='|', linestyle='-', markersize=8, markeredgewidth=1.5, label=whisker_label))
                labels_ln.append(whisker_label)
            ax_ln.legend(handles=handles_ln, labels=labels_ln, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=9.0)
            st.pyplot(fig_grouped_bars)

        else:
            fig_grouped_bars, ax_gb = plt.subplots(figsize=(13.0, 5.8), dpi=130)
            ax_gb.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', axis='y', zorder=1)

            for idx, b in enumerate(batches_with_cons):
                mean_series = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
                err_series = get_cohort_dispersion(b, is_tcons=False)

                padded_means = [mean_series[d] if d < len(mean_series) else 0.0 for d in range(max_days_count)]
                padded_errs = [err_series[d] if d < len(err_series) else 0.0 for d in range(max_days_count)] if err_series is not None else None

                bar_positions = day_indices - (total_bar_width / 2.0) + (idx + 0.5) * single_bar_width
                b_lbl = get_c_label(b)
                bars = ax_gb.bar(
                    bar_positions, padded_means,
                    width=single_bar_width * 0.90,
                    yerr=padded_errs,
                    capsize=2.2,
                    error_kw=dict(elinewidth=0.95, ecolor='#1e293b', capthick=0.95),
                    color=b['color'], edgecolor='black', linewidth=1.0,
                    label=b_lbl,
                    zorder=3
                )

                if max_days_count <= 8:
                    for bar_i, bar in enumerate(bars):
                        h = bar.get_height()
                        if bar_i < len(mean_series):
                            if h > 0.5:
                                ax_gb.text(bar.get_x() + bar.get_width() / 2.0, h + 0.35, f"{h:.1f}",
                                           ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1e293b')
                        else:
                            ax_gb.text(bar.get_x() + bar.get_width() / 2.0, 0.2, "–",
                                       ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#94a3b8')

            ax_gb.set_xlabel('Observation Day', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_gb.set_ylabel('Sucrose Consumption (µL / bee)', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_gb.set_xticks(day_indices)
            ax_gb.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=10, fontweight='bold')
            plt.setp(ax_gb.xaxis.get_majorticklabels(), rotation=45, ha='right', rotation_mode='anchor')
            ax_gb.set_xlim(-0.6, max_days_count - 0.4)
            ax_gb.set_ylim(0, None)
            ax_gb.spines['top'].set_visible(False)
            ax_gb.spines['right'].set_visible(False)

            fig_grouped_bars.subplots_adjust(left=0.07, right=0.74, top=0.92, bottom=0.18)
            handles_gb, labels_gb = ax_gb.get_legend_handles_labels()
            if whisker_label:
                handles_gb.append(Line2D([0], [0], color='#1e293b', marker='|', linestyle='-', markersize=8, markeredgewidth=1.5, label=whisker_label))
                labels_gb.append(whisker_label)
            ax_gb.legend(handles=handles_gb, labels=labels_gb, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=9.0)
            st.pyplot(fig_grouped_bars)

        cohort_lengths = {get_c_label(b): len(b.get('daily_mean_cons', [])) for i, b in enumerate(batches_with_cons)}
        if len(set(cohort_lengths.values())) > 1:
            diff_info = ", ".join([f"**{k}** ({v} days)" for k, v in cohort_lengths.items()])
            st.info(f"💡 **Note on Missing Day 5 & 6 Bars:** Cohort observation durations differ across uploaded files ({diff_info}). Cohorts with 4 days (such as 02A and 02C) conclude at Day 4, so no data exists for Days 5 and 6.")

        buf_gb = io.BytesIO()
        fig_grouped_bars.savefig(buf_gb, format="png", dpi=300, bbox_inches='tight')
        multi_plot_images['day_by_day_grouped_bar_consumption.png'] = buf_gb.getvalue()
        multi_cons_plots['02_multi_day_by_day_grouped_bar_consumption.png'] = buf_gb.getvalue()
        st.download_button("📥 Download Day-by-Day Grouped Bar Chart (PNG)", data=buf_gb.getvalue(),
                           file_name="day_by_day_grouped_bar_consumption.png", mime="image/png", key="dl_multi_cons_bars")
        plt.close(fig_grouped_bars)

    with tab_gb_tcons:
        if has_any_tcons:
            fig_tgb, ax_tgb = plt.subplots(figsize=(11.5, 6.0), dpi=130)
            ax_tgb.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', axis='y', zorder=1)

            for idx, b in enumerate(batches_with_cons):
                mean_tseries = b.get('daily_alive_mean_tcons', b.get('daily_mean_tcons')) if use_alive_only else b.get('daily_mean_tcons')
                err_tseries = get_cohort_dispersion(b, is_tcons=True)

                padded_tmeans = [mean_tseries[d] if d < len(mean_tseries) else 0.0 for d in range(max_days_count)]
                padded_terrs = [err_tseries[d] if d < len(err_tseries) else 0.0 for d in range(max_days_count)] if err_tseries is not None else None

                bar_positions = day_indices - (total_bar_width / 2.0) + (idx + 0.5) * single_bar_width
                b_lbl = get_c_label(b)
                tbars = ax_tgb.bar(
                    bar_positions, padded_tmeans,
                    width=single_bar_width * 0.90,
                    yerr=padded_terrs,
                    capsize=2.5,
                    error_kw=dict(elinewidth=0.95, ecolor='#1e293b', capthick=0.95),
                    color=b['color'], edgecolor='black', linewidth=1.0,
                    label=b_lbl,
                    zorder=3
                )

                if max_days_count <= 10:
                    for bar_i, bar in enumerate(tbars):
                        h = bar.get_height()
                        if bar_i < len(mean_tseries):
                            if h > 0.1:
                                ax_tgb.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{h:.1f}",
                                            ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1e293b')
                        else:
                            ax_tgb.text(bar.get_x() + bar.get_width() / 2.0, 0.1, "–",
                                        ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#94a3b8')

            ax_tgb.set_xlabel('Observation Day', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_tgb.set_ylabel('Treatment Solution Consumption (µL / bee)', fontsize=12.5, fontweight='bold', labelpad=8)
            ax_tgb.set_xticks(day_indices)
            ax_tgb.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=10, fontweight='bold')
            plt.setp(ax_tgb.xaxis.get_majorticklabels(), rotation=45, ha='right', rotation_mode='anchor')
            ax_tgb.set_xlim(-0.6, max_days_count - 0.4)
            ax_tgb.set_ylim(0, None)
            ax_tgb.spines['top'].set_visible(False)
            ax_tgb.spines['right'].set_visible(False)
            fig_tgb.subplots_adjust(left=0.07, right=0.74, top=0.92, bottom=0.18)

            handles_tgb, labels_tgb = ax_tgb.get_legend_handles_labels()
            if whisker_label:
                handles_tgb.append(Line2D([0], [0], color='#1e293b', marker='|', linestyle='-', markersize=8, markeredgewidth=1.5, label=whisker_label))
                labels_tgb.append(whisker_label)
            ax_tgb.legend(handles=handles_tgb, labels=labels_tgb, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=9.0)
            st.pyplot(fig_tgb)

            buf_tgb = io.BytesIO()
            fig_tgb.savefig(buf_tgb, format="png", dpi=300, bbox_inches='tight')
            multi_plot_images['day_by_day_grouped_bar_treatment_consumption.png'] = buf_tgb.getvalue()
            multi_cons_plots['02b_multi_day_by_day_grouped_bar_treatment_consumption.png'] = buf_tgb.getvalue()
            st.download_button("📥 Download Day-by-Day Treatment Consumption Chart (PNG)", data=buf_tgb.getvalue(),
                               file_name="day_by_day_grouped_bar_treatment_consumption.png", mime="image/png", key="dl_multi_tcons_bars")
            plt.close(fig_tgb)
        else:
            st.info("ℹ️ No Treatment Consumption ('TCons') columns detected in active CSV files.")

    with tab_gb_dual:
        if has_any_tcons:
            fig_dual_gb, (ax_dgb1, ax_dgb2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=130)
            ax_dgb1.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', axis='y', zorder=1)
            ax_dgb2.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', axis='y', zorder=1)

            for idx, b in enumerate(batches_with_cons):
                m_cons = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
                m_tcons = b.get('daily_alive_mean_tcons', b.get('daily_mean_tcons')) if use_alive_only else b.get('daily_mean_tcons')
                err_cons = get_cohort_dispersion(b, is_tcons=False)
                err_tcons = get_cohort_dispersion(b, is_tcons=True)

                p_cons = [m_cons[d] if d < len(m_cons) else 0.0 for d in range(max_days_count)]
                p_tcons = [m_tcons[d] if d < len(m_tcons) else 0.0 for d in range(max_days_count)]
                p_err_cons = [err_cons[d] if d < len(err_cons) else 0.0 for d in range(max_days_count)] if err_cons is not None else None
                p_err_tcons = [err_tcons[d] if d < len(err_tcons) else 0.0 for d in range(max_days_count)] if err_tcons is not None else None

                bar_pos = day_indices - (total_bar_width / 2.0) + (idx + 0.5) * single_bar_width
                b_lbl = get_c_label(b)

                ax_dgb1.bar(
                    bar_pos, p_cons, width=single_bar_width * 0.90,
                    yerr=p_err_cons, capsize=2.0, error_kw=dict(elinewidth=0.85, ecolor='#1e293b', capthick=0.85),
                    color=b['color'], edgecolor='black', linewidth=1.0, label=b_lbl, zorder=3
                )
                ax_dgb2.bar(
                    bar_pos, p_tcons, width=single_bar_width * 0.90,
                    yerr=p_err_tcons, capsize=2.0, error_kw=dict(elinewidth=0.85, ecolor='#1e293b', capthick=0.85),
                    color=b['color'], edgecolor='black', linewidth=1.0, label=b_lbl, zorder=3
                )

            ax_dgb1.set_title("Sucrose Consumption (Cons)", fontsize=12.5, fontweight='bold', pad=10)
            ax_dgb1.set_xlabel("Observation Day", fontsize=11.5, fontweight='bold')
            ax_dgb1.set_ylabel("Sucrose Intake (µL / bee)", fontsize=11.5, fontweight='bold')
            ax_dgb1.spines['top'].set_visible(False)
            ax_dgb1.spines['right'].set_visible(False)
            ax_dgb1.set_xticks(day_indices)
            ax_dgb1.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=9.5, fontweight='bold')
            plt.setp(ax_dgb1.xaxis.get_majorticklabels(), rotation=45, ha='right', rotation_mode='anchor')

            ax_dgb2.set_title("Treatment Solution Consumption (TCons)", fontsize=12.5, fontweight='bold', pad=10)
            ax_dgb2.set_xlabel("Observation Day", fontsize=11.5, fontweight='bold')
            ax_dgb2.set_ylabel("Treatment Intake (µL / bee)", fontsize=11.5, fontweight='bold')
            ax_dgb2.spines['top'].set_visible(False)
            ax_dgb2.spines['right'].set_visible(False)
            ax_dgb2.set_xticks(day_indices)
            ax_dgb2.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=9.5, fontweight='bold')
            plt.setp(ax_dgb2.xaxis.get_majorticklabels(), rotation=45, ha='right', rotation_mode='anchor')

            fig_dual_gb.subplots_adjust(left=0.06, right=0.76, top=0.90, bottom=0.22, wspace=0.28)
            handles_dual, labels_dual = ax_dgb2.get_legend_handles_labels()
            if whisker_label:
                handles_dual.append(Line2D([0], [0], color='#1e293b', marker='|', linestyle='-', markersize=8, markeredgewidth=1.5, label=whisker_label))
                labels_dual.append(whisker_label)
            ax_dgb2.legend(handles=handles_dual, labels=labels_dual, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
            st.pyplot(fig_dual_gb)

            buf_dual_gb = io.BytesIO()
            fig_dual_gb.savefig(buf_dual_gb, format="png", dpi=300, bbox_inches='tight')
            multi_plot_images['dual_day_by_day_consumption_bars.png'] = buf_dual_gb.getvalue()
            st.download_button("📥 Download Dual Grouped Bar Chart (PNG)", data=buf_dual_gb.getvalue(), file_name="dual_day_by_day_consumption_bars.png", mime="image/png", key="dl_dual_cons_bars")
            plt.close(fig_dual_gb)
        else:
            st.info("ℹ️ No Treatment Consumption ('TCons') columns detected in active CSV files.")

    st.markdown("---")

    col_m1, col_m2 = st.columns(2)

    # =========================================================================
    # PLOT 5.3: MULTI-COHORT KAPLAN-MEIER FEEDING CESSATION STEP CURVES
    # =========================================================================
    with col_m1:
        st.subheader("5.3 Kaplan–Meier Feeding Persistence Curves")
        st.caption("Product-limit step curves for Feeding Cessation (Anorexia Endpoint). Event = Permanent cessation of sucrose feeding ($C \\le 0$).")

        fig_km_multi_feed, ax_km_mf = plt.subplots(figsize=(8.0, 5.5), dpi=130)
        ax_km_mf.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

        kmf_feed_runner = KaplanMeierFitter()
        all_durations_feed = []
        all_groups_feed = []
        all_events_feed = []
        ft50_summary = []

        for b in batches_with_cons:
            b_bees = b.get('individual_bees')
            if b_bees is not None and not b_bees.empty and 'feeding_cessation_duration' in b_bees.columns:
                dur_feed = b_bees['feeding_cessation_duration'].values
                ev_feed = b_bees['feeding_cessation_event'].values
            else:
                dur_feed = np.array([float(b['times_numeric'][-1])] * b['num_bees'])
                ev_feed = np.zeros(b['num_bees'], dtype=int)

            b_lbl = get_c_label(b)
            all_durations_feed.extend(dur_feed)
            all_groups_feed.extend([b_lbl] * len(dur_feed))
            all_events_feed.extend(ev_feed)

            kmf_feed_runner.fit(dur_feed, event_observed=ev_feed, label=b_lbl)
            kmf_feed_runner.plot_survival_function(ax=ax_km_mf, color=b['color'], ci_show=True, ci_alpha=0.10, linewidth=2.2)

            # Mark censored bees (active feeders at end of bioassay)
            cens_f = dur_feed[ev_feed == 0]
            if len(cens_f) > 0:
                cens_s = kmf_feed_runner.survival_function_at_times(cens_f).values
                ax_km_mf.plot(cens_f, cens_s, '+', color=b['color'], markersize=8, markeredgewidth=2)

            med_ft = kmf_feed_runner.median_survival_time_
            med_ft_str = f"{int(round(med_ft))}d" if np.isfinite(med_ft) and med_ft > 0 else "> Max Obs"
            ft50_summary.append({
                "Dataset / Key": b_lbl,
                "File Name": b.get('filename', b['name']),
                "Cohort": b.get('cohort_name', b['name']),
                "Code": b['code_name'],
                "Median Feeding Time (FT50)": med_ft_str,
                "Ceased Feeding": int(np.sum(ev_feed)),
                "Still Feeding": int(np.sum(ev_feed == 0))
            })

        # Mantel-Cox Log-Rank Test for Feeding Cessation
        lr_feed_p = np.nan
        if len(set(all_groups_feed)) > 1 and sum(all_events_feed) > 0:
            try:
                lr_res = multivariate_logrank_test(all_durations_feed, all_groups_feed, all_events_feed)
                lr_feed_p = lr_res.p_value
            except Exception:
                pass

        ax_km_mf.axhline(0.5, color='#475569', linestyle=':', linewidth=1.3, label='50% Threshold (FT50)')
        ax_km_mf.set_xlabel('Elapsed Observation Time (Days)', fontsize=11.5, fontweight='bold', labelpad=7)
        ax_km_mf.set_ylabel('Feeding Probability Ŝ_feed(t)', fontsize=11.5, fontweight='bold', labelpad=7)
        ax_km_mf.set_ylim(-0.02, 1.05)
        ax_km_mf.set_xlim(0.8, max_days_count + 0.5)
        ax_km_mf.spines['top'].set_visible(False)
        ax_km_mf.spines['right'].set_visible(False)

        if np.isfinite(lr_feed_p):
            p_text = f"p < 0.001" if lr_feed_p < 0.001 else f"p = {lr_feed_p:.4f}"
            ax_km_mf.text(0.04, 0.12, f"Log-Rank (Feeding): {p_text}", transform=ax_km_mf.transAxes,
                          fontsize=9.5, fontweight='bold', bbox=dict(facecolor='white', edgecolor='#cbd5e1', alpha=0.9))

        ax_km_mf.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_km_multi_feed.tight_layout()
        st.pyplot(fig_km_multi_feed)

        buf_km_mf = io.BytesIO()
        fig_km_multi_feed.savefig(buf_km_mf, format="png", dpi=300, bbox_inches='tight')
        multi_plot_images['multi_cohort_kaplan_meier_feeding_cessation.png'] = buf_km_mf.getvalue()
        multi_cons_plots['03_multi_kaplan_meier_feeding_cessation_curves.png'] = buf_km_mf.getvalue()
        st.download_button("📥 Download Feeding KM Curves (PNG)", data=buf_km_mf.getvalue(),
                           file_name="multi_cohort_kaplan_meier_feeding_cessation.png", mime="image/png", key="dl_multi_km_feed")
        plt.close(fig_km_multi_feed)

    # =========================================================================
    # PLOT 5.4: CUMULATIVE MEAN SUCROSE INTAKE OVER DAYS
    # =========================================================================
    with col_m2:
        st.subheader("5.4 Cumulative Mean Sucrose Intake Over Days")
        st.caption("Cumulative average sucrose dose ingested per bee (µL) over the observation window across cohorts.")

        fig_cum_intake, ax_ci = plt.subplots(figsize=(8.0, 5.5), dpi=130)
        ax_ci.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

        for b in batches_with_cons:
            cum_series = b.get('cumulative_mean_cons', np.array([]))
            if len(cum_series) == 0:
                continue
            x_pts = np.arange(1, len(cum_series) + 1)
            b_lbl = get_c_label(b)
            ax_ci.plot(
                x_pts, cum_series,
                color=b['color'], marker=b['marker'], linestyle=b['linestyle'],
                linewidth=line_width, markersize=marker_size, markeredgecolor='black',
                label=f"{b_lbl} ({cum_series[-1]:.1f} µL)", zorder=3
            )

        ax_ci.set_xlabel('Observation Day', fontsize=11.5, fontweight='bold', labelpad=7)
        ax_ci.set_ylabel('Cumulative Sucrose Intake (µL / bee)', fontsize=11.5, fontweight='bold', labelpad=7)
        ax_ci.set_xticks(np.arange(1, max_days_count + 1))
        ax_ci.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=10, fontweight='bold')
        ax_ci.set_xlim(0.8, max_days_count + 0.5)
        ax_ci.set_ylim(0, None)
        ax_ci.spines['top'].set_visible(False)
        ax_ci.spines['right'].set_visible(False)
        ax_ci.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_cum_intake.tight_layout()
        st.pyplot(fig_cum_intake)

        buf_ci = io.BytesIO()
        fig_cum_intake.savefig(buf_ci, format="png", dpi=300, bbox_inches='tight')
        multi_plot_images['cumulative_mean_sucrose_intake.png'] = buf_ci.getvalue()
        multi_cons_plots['04_multi_cumulative_mean_sucrose_intake.png'] = buf_ci.getvalue()
        st.download_button("📥 Download Cumulative Intake Chart (PNG)", data=buf_ci.getvalue(),
                           file_name="cumulative_mean_sucrose_intake.png", mime="image/png", key="dl_multi_cum_intake")
        plt.close(fig_cum_intake)

    st.markdown("<br>", unsafe_allow_html=True)
    col_m3, col_m4 = st.columns(2)

    # =========================================================================
    # PLOT 5.5: COHORT × DAY SUCROSE INTAKE HEATMAP MATRIX
    # =========================================================================
    with col_m3:
        st.subheader("5.5 Cohort × Day Sucrose Intake Heatmap Matrix")
        st.caption("2D Heatmap matrix of average daily sucrose consumption (µL/bee) across all cohorts and days.")

        fig_heat_multi, ax_hm_m = plt.subplots(figsize=(8.2, 5.2), dpi=130)
        cohort_labels_rev = [get_c_label(b) for b in reversed(batches_with_cons)]
        heat_matrix = []

        for b in reversed(batches_with_cons):
            m_s = b.get('daily_alive_mean_cons', b.get('daily_mean_cons')) if use_alive_only else b.get('daily_mean_cons')
            row = [m_s[d] if d < len(m_s) else 0.0 for d in range(max_days_count)]
            heat_matrix.append(row)

        heat_arr = np.array(heat_matrix)
        vmax_val = max(np.max(heat_arr) if heat_arr.size > 0 else 1.0, 1.0)
        norm_hm = plt.Normalize(vmin=0, vmax=vmax_val)
        cmap_hm = plt.cm.YlGnBu

        for i in range(len(cohort_labels_rev)):
            for j in range(max_days_count):
                val = heat_arr[i, j]
                bg_c = cmap_hm(norm_hm(val)) if val > 0 else '#f1f5f9'
                txt_c = 'white' if norm_hm(val) > 0.55 else '#0f172a'
                ax_hm_m.add_patch(plt.Rectangle((j, i), 0.90, 0.85, color=bg_c, ec='white', lw=1.5, zorder=2))
                ax_hm_m.text(j + 0.45, i + 0.425, f"{val:.1f}", ha='center', va='center', color=txt_c, fontweight='bold', fontsize=9.0, zorder=3)

        ax_hm_m.set_xlim(-0.1, float(max_days_count))
        ax_hm_m.set_ylim(-0.1, len(cohort_labels_rev))
        ax_hm_m.set_xticks(np.arange(max_days_count) + 0.45)
        ax_hm_m.set_xticklabels([day_labels_ref[i] if i < len(day_labels_ref) else f"Day {i+1}" for i in range(max_days_count)], rotation=45, ha='right', fontsize=9.5, fontweight='bold')
        ax_hm_m.set_yticks(np.arange(len(cohort_labels_rev)) + 0.425)
        ax_hm_m.set_yticklabels(cohort_labels_rev, fontsize=10, fontweight='bold')
        ax_hm_m.spines['top'].set_visible(False)
        ax_hm_m.spines['right'].set_visible(False)
        ax_hm_m.spines['left'].set_visible(False)
        ax_hm_m.spines['bottom'].set_visible(False)
        ax_hm_m.tick_params(left=False, bottom=False)

        sm_hm = plt.cm.ScalarMappable(cmap=cmap_hm, norm=norm_hm)
        sm_hm.set_array([])
        cbar_hm = fig_heat_multi.colorbar(sm_hm, ax=ax_hm_m, orientation='horizontal', fraction=0.046, pad=0.18)
        cbar_hm.set_label('Mean Daily Sucrose Consumption (µL / bee)', fontsize=9.5, fontweight='bold')
        fig_heat_multi.tight_layout()
        st.pyplot(fig_heat_multi)

        buf_hm_m = io.BytesIO()
        fig_heat_multi.savefig(buf_hm_m, format="png", dpi=300, bbox_inches='tight')
        multi_plot_images['cohort_day_consumption_heatmap.png'] = buf_hm_m.getvalue()
        multi_cons_plots['05_multi_cohort_day_consumption_heatmap.png'] = buf_hm_m.getvalue()
        st.download_button("📥 Download Heatmap Matrix (PNG)", data=buf_hm_m.getvalue(),
                           file_name="cohort_day_consumption_heatmap.png", mime="image/png", key="dl_multi_hm")
        plt.close(fig_heat_multi)

    # =========================================================================
    # PLOT 5.6: TOTAL INTAKE VS SURVIVAL TIME JOINT SCATTER BY COHORT
    # =========================================================================
    with col_m4:
        st.subheader("5.6 Total Sucrose Intake vs. Survival Longevity")
        st.caption("Subject-level bioassay scatter: evaluates whether individual bee mortality was mediated by antifeedant starvation or direct chemical toxicity.")

        fig_scatter_longev, ax_sl = plt.subplots(figsize=(8.2, 5.2), dpi=130)
        ax_sl.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)

        all_tot_cons = []
        all_durations_tot = []
        scatter_legend_handles = []

        for b in batches_with_cons:
            b_bees = b.get('individual_bees')
            if b_bees is not None and not b_bees.empty and 'total_consumption' in b_bees.columns:
                t_cons = b_bees['total_consumption'].values
                t_dur = b_bees['duration'].values
                all_tot_cons.extend(t_cons)
                all_durations_tot.extend(t_dur)

                ax_sl.scatter(
                    t_cons, t_dur,
                    color=b['color'], marker=b['marker'], s=55,
                    edgecolors='black', linewidth=1.1, alpha=0.85, zorder=3
                )

                b_lbl = get_c_label(b)
                scatter_legend_handles.append(
                    Line2D([0], [0], marker=b['marker'], color='w', markerfacecolor=b['color'],
                           markeredgecolor='black', markersize=7.5, label=b_lbl)
                )

        # Global regression line with 95% Confidence Interval ribbon
        if len(all_tot_cons) > 3 and np.std(all_tot_cons) > 1e-4:
            from scipy.stats import linregress
            res_tot = linregress(all_tot_cons, all_durations_tot)
            x_line = np.linspace(min(all_tot_cons), max(all_tot_cons), 100)
            y_line = res_tot.intercept + res_tot.slope * x_line
            ax_sl.plot(x_line, y_line, color='#0f172a', linestyle='--', linewidth=1.8, zorder=3)

            n_tot_pts = len(all_tot_cons)
            df_scatter = max(1, n_tot_pts - 2)
            se_slope_tot = res_tot.stderr if hasattr(res_tot, 'stderr') and res_tot.stderr is not None else 0.0

            # 95% Confidence Interval band around regression line
            x_arr = np.array(all_tot_cons, dtype=float)
            y_arr = np.array(all_durations_tot, dtype=float)
            y_pred_arr = res_tot.intercept + res_tot.slope * x_arr
            s_err_tot = np.sqrt(np.sum((y_arr - y_pred_arr)**2) / df_scatter)
            x_bar_tot = np.mean(x_arr)
            ss_x_tot = np.sum((x_arr - x_bar_tot)**2)
            if ss_x_tot > 1e-9:
                se_line = s_err_tot * np.sqrt(1.0 / n_tot_pts + (x_line - x_bar_tot)**2 / ss_x_tot)
            else:
                se_line = np.full_like(x_line, max(0.1, s_err_tot))
            ci_line = 1.96 * se_line
            ax_sl.fill_between(x_line, y_line - ci_line, y_line + ci_line, color='#0f172a', alpha=0.10, zorder=2)

            scatter_legend_handles.append(
                Line2D([0], [0], color='#0f172a', linestyle='--', linewidth=1.8,
                       label=f"Fit (r={res_tot.rvalue:.3f}, SE={se_slope_tot:.3f}, df={df_scatter}, p={res_tot.pvalue:.3g})")
            )

        ax_sl.set_xlabel('Total Sucrose Consumed (µL)', fontsize=11.5, fontweight='bold', labelpad=7)
        ax_sl.set_ylabel('Survival Duration (Days)', fontsize=11.5, fontweight='bold', labelpad=7)
        ax_sl.spines['top'].set_visible(False)
        ax_sl.spines['right'].set_visible(False)
        ax_sl.legend(handles=scatter_legend_handles, loc='upper left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_scatter_longev.tight_layout()
        st.pyplot(fig_scatter_longev)

        buf_sl = io.BytesIO()
        fig_scatter_longev.savefig(buf_sl, format="png", dpi=300, bbox_inches='tight')
        multi_plot_images['total_intake_vs_longevity_scatter.png'] = buf_sl.getvalue()
        multi_cons_plots['06_multi_total_intake_vs_longevity_scatter.png'] = buf_sl.getvalue()
        st.download_button("📥 Download Intake vs Longevity Scatter (PNG)", data=buf_sl.getvalue(),
                           file_name="total_intake_vs_longevity_scatter.png", mime="image/png", key="dl_multi_scatter")
        plt.close(fig_scatter_longev)

    # =========================================================================
    # PLOT 5.7: TEMPERATURE-FACETED INDIVIDUAL BEE CONSUMPTION BOXPLOT
    # =========================================================================
    st.markdown("---")
    st.subheader("5.7 Temperature-Faceted Individual Bee Consumption Boxplot")
    st.caption(
        "Multi-panel publication boxplot faceted by **Temperature** (e.g., 20°C, 25°C / Room Temp, 30°C, 35°C) "
        "with **Pesticide Treatments & Controls** on the X-axis and **Food Consumption (µL / bee)** on the Y-axis. "
        "Each overlaid jittered dot represents **one individual bee**."
    )

    from modules.core.consumption_boxplot import (
        extract_individual_bee_consumption_df,
        generate_faceted_bee_consumption_boxplot,
    )

    col_fb1, col_fb2, col_fb3, col_fb4 = st.columns([1.2, 1.3, 1.3, 1.0])
    with col_fb1:
        fb_panel_mode_lbl = st.selectbox(
            "Temperature Panels (Facets):",
            [
                "Auto Temperature Bins (20/25/30/35°C)",
                "Exact Rounded Temp (°C)",
                "TempTreatment Metadata",
                "Single Combined Panel",
            ],
            index=0,
            key="fb_panel_mode",
        )
        fb_panel_mode = {
            "Auto Temperature Bins (20/25/30/35°C)": "auto_bins",
            "Exact Rounded Temp (°C)": "exact_rounded",
            "TempTreatment Metadata": "temp_treatment",
            "Single Combined Panel": "single_panel",
        }[fb_panel_mode_lbl]

    with col_fb2:
        y_metric_opts = [
            "Mean Daily Sucrose (µL / bee / day)",
            "Total Sucrose Intake (µL / bee)",
        ]
        if has_any_tcons:
            y_metric_opts.extend([
                "Mean Daily Treatment TCons (µL / bee / day)",
                "Total Treatment TCons (µL / bee)",
            ])
        fb_y_metric = st.selectbox("Y-Axis Consumption Metric:", y_metric_opts, index=0, key="fb_y_metric")

    with col_fb3:
        hue_opts = [
            "Treatment / Cohort (1 Box per Treatment)",
            "Survival Outcome (Survived vs. Deceased)",
        ]
        if has_any_tcons:
            hue_opts.append("Intake Type (Sucrose Cons vs. TCons)")
        fb_hue_mode = st.selectbox("Legend Grouping (Dodged Series):", hue_opts, index=0, key="fb_hue_mode")

    with col_fb4:
        fb_show_ref = st.checkbox("Show Control Baseline Line", value=True, key="fb_show_ref")

    df_fb = extract_individual_bee_consumption_df(
        batches_with_cons,
        label_mode=cohort_label_mode,
        temp_mode=fb_panel_mode,
    )

    if not df_fb.empty:
        if fb_y_metric == "Total Sucrose Intake (µL / bee)":
            y_col_fb, y_lbl_fb = "total_cons", "Total Food Consumption (µL / bee)"
        elif fb_y_metric == "Mean Daily Treatment TCons (µL / bee / day)":
            y_col_fb, y_lbl_fb = "mean_tcons", "Treatment Consumption (µL / bee / day)"
        elif fb_y_metric == "Total Treatment TCons (µL / bee)":
            y_col_fb, y_lbl_fb = "total_tcons", "Total Treatment Consumption (µL / bee)"
        else:
            y_col_fb, y_lbl_fb = "mean_cons", "Food Consumption (µL / bee / day)"

        df_fb_plot = df_fb.copy()
        hue_col_fb = None
        if fb_hue_mode == "Survival Outcome (Survived vs. Deceased)":
            hue_col_fb = "status_label"
        elif fb_hue_mode == "Intake Type (Sucrose Cons vs. TCons)" and has_any_tcons:
            use_total = "Total" in fb_y_metric
            c_col = "total_cons" if use_total else "mean_cons"
            tc_col = "total_tcons" if use_total else "mean_tcons"
            df_c_part = df_fb_plot.copy()
            df_c_part["intake_val"] = df_c_part[c_col]
            df_c_part["intake_type"] = "Sucrose (Cons)"
            df_tc_part = df_fb_plot.copy()
            df_tc_part["intake_val"] = df_tc_part[tc_col]
            df_tc_part["intake_type"] = "Treatment (TCons)"
            df_fb_plot = pd.concat([df_c_part, df_tc_part], ignore_index=True)
            y_col_fb = "intake_val"
            y_lbl_fb = "Total Food / Treatment Intake (µL / bee)" if use_total else "Food / Treatment Intake (µL / bee / day)"
            hue_col_fb = "intake_type"

        # Compute control baseline mean if toggled
        ref_val_fb = None
        ref_lbl_fb = None
        if fb_show_ref:
            ctrl_mask = df_fb_plot["treatment"].str.lower().str.contains("sucrose|control|ctrl", na=False)
            if ctrl_mask.any():
                ref_val_fb = float(df_fb_plot.loc[ctrl_mask, y_col_fb].mean())
                ref_lbl_fb = f"Control Mean ({ref_val_fb:.1f} µL)"
            else:
                ref_val_fb = float(df_fb_plot[y_col_fb].mean())
                ref_lbl_fb = f"Grand Mean ({ref_val_fb:.1f} µL)"

        fig_fb = generate_faceted_bee_consumption_boxplot(
            df_fb_plot,
            y_col=y_col_fb,
            y_label=y_lbl_fb,
            x_col="treatment",
            panel_col="temp_panel",
            hue_col=hue_col_fb,
            show_ref_line=fb_show_ref,
            ref_line_val=ref_val_fb,
            ref_line_label=ref_lbl_fb,
            dpi=130,
        )
        st.pyplot(fig_fb)

        buf_fb = io.BytesIO()
        fig_fb.savefig(buf_fb, format="png", dpi=300, bbox_inches="tight")
        fb_bytes = buf_fb.getvalue()
        multi_plot_images["temperature_faceted_bee_consumption_boxplot.png"] = fb_bytes
        multi_cons_plots["07_multi_temperature_faceted_consumption_boxplot.png"] = fb_bytes
        plt.close(fig_fb)

        col_fb_dl1, col_fb_dl2 = st.columns([1.4, 2.6])
        with col_fb_dl1:
            st.download_button(
                "📥 Download Temperature-Faceted Boxplot (PNG)",
                data=fb_bytes,
                file_name="temperature_faceted_bee_consumption_boxplot.png",
                mime="image/png",
                key="dl_temp_faceted_cons_boxplot",
            )
        with col_fb_dl2:
            st.download_button(
                "📊 Download Individual Bee Consumption Data (CSV)",
                data=df_fb_plot.to_csv(index=False).encode("utf-8"),
                file_name="individual_bee_temperature_consumption.csv",
                mime="text/csv",
                key="dl_temp_faceted_cons_csv",
            )
    else:
        st.info("ℹ️ Individual bee consumption records are not available in the active cohorts.")

    # =========================================================================
    # MULTI-COHORT CONSUMPTION SUMMARY TABLE & CSV EXPORT
    # =========================================================================
    st.markdown("---")
    st.subheader("📋 Multi-Cohort Sucrose Consumption Summary Table")

    summary_cons_rows = []
    for b in batches_with_cons:
        m_daily = b.get('daily_mean_cons', np.array([]))
        cum_val = b.get('cumulative_mean_cons', np.array([]))
        b_bees = b.get('individual_bees')

        n_b = b['num_bees']
        mean_intake_str = f"{np.mean(m_daily):.2f} µL" if len(m_daily) > 0 else "N/A"
        cum_intake_str = f"{cum_val[-1]:.1f} µL" if len(cum_val) > 0 else "N/A"

        # Peak day
        if len(m_daily) > 0:
            p_idx = int(np.argmax(m_daily))
            p_day = day_labels_ref[p_idx] if p_idx < len(day_labels_ref) else f"Day {p_idx+1}"
            peak_str = f"{p_day} ({m_daily[p_idx]:.1f} µL)"
        else:
            peak_str = "N/A"

        # FT50
        b_lbl = get_c_label(b)
        b_fname = b.get('filename', b['name'])
        ft_info = next((item for item in ft50_summary if item.get('Dataset / Key') == b_lbl or item.get('File Name') == b_fname or item.get('Cohort') == b['name']), None)
        ft50_str = ft_info['Median Feeding Time (FT50)'] if ft_info else "N/A"
        cess_count = ft_info['Ceased Feeding'] if ft_info else 0
        cess_rate = f"{(cess_count / n_b * 100.0):.1f}%" if n_b > 0 else "0.0%"

        summary_cons_rows.append({
            "Dataset / Key": b_lbl,
            "File Name": b_fname,
            "Cohort Name": b.get('cohort_name', b['name']),
            "Code Name": b['code_name'],
            "Sample Size (N)": n_b,
            "Observation Days": b['num_days'],
            "Mean Daily Intake (µL/bee/day)": mean_intake_str,
            "Cumulative Intake / Bee": cum_intake_str,
            "Peak Consumption Day": peak_str,
            "Median Feeding Time (FT50)": ft50_str,
            "Feeding Cessation Rate (%)": cess_rate
        })

    summary_cons_df = pd.DataFrame(summary_cons_rows)
    st.dataframe(summary_cons_df, use_container_width=True)

    csv_cons_str = summary_cons_df.to_csv(index=False)
    multi_cons_plots['multi_cohort_sucrose_consumption_summary.csv'] = csv_cons_str.encode('utf-8')

    # Generate Combined Multi-Cohort Consumption ZIP Archive
    multi_zip_buf = io.BytesIO()
    with zipfile.ZipFile(multi_zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn, data in multi_cons_plots.items():
            zf.writestr(fn, data)
    multi_cons_zip_bytes = multi_zip_buf.getvalue()

    # Populate top placeholder
    multi_cons_zip_placeholder.download_button(
        label="📦 Download All Combined Consumption Plots (ZIP)",
        data=multi_cons_zip_bytes,
        file_name="combined_multi_cohort_consumption_plots.zip",
        mime="application/zip",
        key="dl_multi_cons_zip_top",
        help="Download all 6 multi-cohort comparative consumption figures (300 DPI PNG) and summary data in a single ZIP file."
    )

    col_m_dl1, col_m_dl2 = st.columns([1.6, 2.4])
    with col_m_dl1:
        st.download_button(
            "📊 Download Multi-Cohort Sucrose Consumption Summary (CSV)",
            data=csv_cons_str,
            file_name="multi_cohort_sucrose_consumption_summary.csv",
            mime="text/csv",
            key="dl_multi_cons_summary_csv"
        )
    with col_m_dl2:
        st.download_button(
            "📦 Download All Combined Consumption Plots (ZIP Archive)",
            data=multi_cons_zip_bytes,
            file_name="combined_multi_cohort_consumption_plots.zip",
            mime="application/zip",
            key="dl_multi_cons_zip_bottom",
            help="Download all 6 multi-cohort consumption comparative figures and summary metrics as a ZIP archive."
        )
