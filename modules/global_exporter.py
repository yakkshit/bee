"""
Global Exporter Module for Bee Analytics Studio.
Provides unified, one-click global download capabilities across the entire application:
- For every uploaded file: complete single-file plot bundle (Probit, Abbott mortality, Kaplan-Meier, Publication 4-panel, Lethal time profile, and CSV data)
- Multi-cohort comparison plots (Comparative Probit, Faceted Grid, Mortality, Survival, LT50 bars, and Summary CSVs)
- Comprehensive Studio Master Bundle (All Multi plots + All Single plots for each file)
Renderable in both the header quick-actions bar, the sidebar, and Tab 2.
"""
import io
import os
import re
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt

from modules.single_batch.computation import compute_single_batch_data
from modules.core.cohort_manager import get_default_4_cohort_dataframes, extract_key_from_df


def generate_single_file_plot_dict(df, cohort_label="Batch", settings=None, dpi=140) -> dict:
    """
    Renders the complete set of publication-grade single-file figures in-memory
    for an individual dataset DataFrame.

    Returns:
        dict of {filename: png_bytes}
    """
    figs_dict = {}
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return figs_dict

    try:
        abbott_c = float(settings.get('abbott_c', 0.0)) if settings else 0.0
    except Exception:
        abbott_c = 0.0

    c = compute_single_batch_data(df, abbott_c=abbott_c)

    clean_safe_lbl = re.sub(r'[\/\\:\*\?"<>\|]', '_', str(cohort_label))
    days = c.get('elapsed_days', [])
    num_days = c.get('num_days', len(days))
    if num_days == 0:
        return figs_dict

    # 1. Probit Regression Plot
    try:
        fig_p, ax_p = plt.subplots(figsize=(7.5, 5.2), dpi=dpi)
        ax_p.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
        log_t = np.array(c.get('log_time', []), dtype=float)
        prob_y = np.array(c.get('probit_y', []), dtype=float)
        a_val = float(c.get('probit_a', 0.0))
        b_val = float(c.get('probit_b', 0.0))
        r_val = float(c.get('probit_r', 0.0))
        r2_val = r_val ** 2
        n_pts = len(log_t)
        df_regr = max(1, n_pts - 2)

        if n_pts > 0:
            ax_p.scatter(log_t, prob_y, color='#0284c7', edgecolor='black', s=60, linewidth=1.1, zorder=4, label='Observed Probit')
            x_min = min(log_t) - 0.05 if len(log_t) else -0.25
            x_max = max(log_t) + 0.08 if len(log_t) else 1.25
            x_fit = np.linspace(min(-0.25, x_min), max(1.25, x_max), 100)
            y_fit = a_val + b_val * x_fit
            ax_p.plot(x_fit, y_fit, color='#0284c7', linewidth=2.2, zorder=3, label='Probit Fit')
            if n_pts > 2:
                y_pred = a_val + b_val * log_t
                resids = prob_y - y_pred
                s_err = np.sqrt(np.sum(resids**2) / df_regr)
                x_bar = np.mean(log_t)
                ss_x = np.sum((log_t - x_bar)**2)
                se_band = s_err * np.sqrt(1.0 / n_pts + (x_fit - x_bar)**2 / ss_x) if ss_x > 1e-9 else np.full_like(x_fit, 0.1)
                ax_p.fill_between(x_fit, y_fit - 1.96 * se_band, y_fit + 1.96 * se_band, color='#0284c7', alpha=0.15, zorder=2, label='95% CI Ribbon')

        ax_p.axhline(5.0, color='#64748b', linestyle='--', linewidth=1.4, zorder=2, label='LT50 Reference (P=5.0)')
        lt50_str = "Not Reached"
        if b_val > 1e-3:
            log_lt50 = (5.0 - a_val) / b_val
            lt50_days = 10.0**log_lt50
            if np.isfinite(lt50_days) and lt50_days > 0:
                lt50_str = f"{lt50_days:.1f} Days"
                ax_p.axvline(log_lt50, color='#dc2626', linestyle=':', linewidth=1.2, zorder=2)
                ax_p.plot([log_lt50], [5.0], marker='*', color='#dc2626', markersize=11, markeredgecolor='black', zorder=5)

        ax_p.set_title(f"Probit Regression Analysis: {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
        ax_p.set_xlabel("Log10(Observation Time / Days)", fontsize=11, fontweight='bold', labelpad=7)
        ax_p.set_ylabel("Probit Value (P)", fontsize=11, fontweight='bold', labelpad=7)
        ax_p.set_ylim(2.5, 9.2)
        ax_p.text(0.04, 0.95, f"Y = {a_val:.2f} + {b_val:.2f}x\nR² = {r2_val:.3f} | df = {df_regr}\nLT50: {lt50_str}",
                  transform=ax_p.transAxes, ha='left', va='top', fontsize=8.5, fontweight='bold',
                  bbox=dict(facecolor='white', edgecolor='#cbd5e1', alpha=0.90, boxstyle='round,pad=0.3'))
        ax_p.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_p.tight_layout()
        buf_p = io.BytesIO()
        fig_p.savefig(buf_p, format='png', dpi=dpi)
        plt.close(fig_p)
        figs_dict['01_probit_regression.png'] = buf_p.getvalue()
    except Exception:
        pass

    # 2. Abbott Corrected Mortality Curve
    try:
        fig_m, ax_m = plt.subplots(figsize=(7.5, 5.2), dpi=dpi)
        ax_m.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
        m_pts = np.array(c.get('abbott_corrected_pct', []), dtype=float)
        se_pts = np.array(c.get('mortality_se', np.zeros_like(m_pts)), dtype=float)
        if len(days) > 0 and len(m_pts) == len(days):
            ci_l = np.clip(m_pts - 1.96 * se_pts, 0, 100)
            ci_u = np.clip(m_pts + 1.96 * se_pts, 0, 100)
            ax_m.fill_between(days, ci_l, ci_u, color='#0284c7', alpha=0.15, zorder=2, label='95% Confidence Interval')
            ax_m.errorbar(days, m_pts, yerr=se_pts, fmt='o', color='#0284c7', ecolor='#0284c7',
                          elinewidth=1.4, capsize=3.5, capthick=1.2, markersize=7, markeredgecolor='black',
                          label='Abbott Corrected (Mean ± SE)', zorder=4)
            ax_m.plot(days, m_pts, color='#0284c7', linewidth=2.2, zorder=3)
        ax_m.axhline(50.0, color='#64748b', linestyle=':', linewidth=1.4, label='50% Threshold')
        ax_m.set_title(f"Abbott Corrected Mortality: {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
        ax_m.set_xlabel("Observation Time / Days", fontsize=11, fontweight='bold', labelpad=7)
        ax_m.set_ylabel("Corrected Mortality / % (Mean ± SE)", fontsize=11, fontweight='bold', labelpad=7)
        ax_m.set_ylim(-2, 105)
        ax_m.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_m.tight_layout()
        buf_m = io.BytesIO()
        fig_m.savefig(buf_m, format='png', dpi=dpi)
        plt.close(fig_m)
        figs_dict['02_abbott_mortality_curve.png'] = buf_m.getvalue()

        # 2b. Clean Mortality Curve (Alternative View without SE Whiskers)
        fig_mc, ax_mc = plt.subplots(figsize=(7.5, 5.2), dpi=dpi)
        ax_mc.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
        if len(days) > 0 and len(m_pts) == len(days):
            ax_mc.plot(days, m_pts, color='#0284c7', marker='o', linewidth=2.2, markersize=7, markeredgecolor='black', label=f'{cohort_label} (Clean Line)', zorder=3)
        ax_mc.axhline(50.0, color='#64748b', linestyle=':', linewidth=1.4, label='50% Mortality Threshold')
        ax_mc.set_title(f"Abbott Mortality (Clean Alternative View): {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
        ax_mc.set_xlabel("Observation Time / Days", fontsize=11, fontweight='bold', labelpad=7)
        ax_mc.set_ylabel("Abbott Corrected Mortality / %", fontsize=11, fontweight='bold', labelpad=7)
        ax_mc.set_ylim(-2, 105)
        ax_mc.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_mc.tight_layout()
        buf_mc = io.BytesIO()
        fig_mc.savefig(buf_mc, format='png', dpi=dpi)
        plt.close(fig_mc)
        figs_dict['02b_abbott_mortality_clean_alternative.png'] = buf_mc.getvalue()
    except Exception:
        pass

    # 3. Kaplan-Meier Survival Analysis
    try:
        fig_km, ax_km = plt.subplots(figsize=(7.5, 5.2), dpi=dpi)
        ax_km.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
        kmf = c.get('kmf')
        durations = np.array(c.get('durations', []))
        events = np.array(c.get('events', []))
        if kmf is not None and hasattr(kmf, 'survival_function_'):
            km_timeline = kmf.survival_function_.index
            km_vals = kmf.survival_function_['KM_estimate'].values
            ci_df = kmf.confidence_interval_survival_function_
            ax_km.step(km_timeline, km_vals, where='post', color='#0284c7', linewidth=2.4, label='Kaplan-Meier Estimate', zorder=3)
            ax_km.fill_between(km_timeline, ci_df.iloc[:, 0], ci_df.iloc[:, 1], step='post', color='#0284c7', alpha=0.15, label='95% Greenwood CI', zorder=2)
            cens_days = durations[events == 0]
            if len(cens_days) > 0:
                cens_surv = [kmf.survival_function_at_times(d).values[0] for d in cens_days]
                ax_km.plot(cens_days, cens_surv, '+', color='#0f172a', markersize=9, markeredgewidth=2, label=f'Censored (n={len(cens_days)})', zorder=4)
        ax_km.axhline(0.5, color='#64748b', linestyle=':', linewidth=1.4, label='50% Threshold')
        df_km = max(1, len(durations) - 1)
        ax_km.text(0.96, 0.95, f"N = {len(durations)} | df = {df_km}\nSE: Greenwood formula\n95% CI: log-log bounds",
                   transform=ax_km.transAxes, ha='right', va='top', fontsize=8.5, fontweight='bold',
                   bbox=dict(facecolor='white', edgecolor='#cbd5e1', alpha=0.90))
        ax_km.set_title(f"Kaplan-Meier Survival Analysis: {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
        ax_km.set_xlabel("Observation Time / Days", fontsize=11, fontweight='bold', labelpad=7)
        ax_km.set_ylabel("Survival Probability", fontsize=11, fontweight='bold', labelpad=7)
        ax_km.set_ylim(-0.02, 1.05)
        ax_km.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_km.tight_layout()
        buf_km = io.BytesIO()
        fig_km.savefig(buf_km, format='png', dpi=dpi)
        plt.close(fig_km)
        figs_dict['03_kaplan_meier_survival.png'] = buf_km.getvalue()

        # 3b. Clean Kaplan-Meier Curve (Alternative View without 95% CI Ribbons)
        fig_km_c, ax_km_c = plt.subplots(figsize=(7.5, 5.2), dpi=dpi)
        ax_km_c.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
        if kmf is not None and hasattr(kmf, 'survival_function_'):
            km_timeline = kmf.survival_function_.index
            km_vals = kmf.survival_function_['KM_estimate'].values
            ax_km_c.step(km_timeline, km_vals, where='post', color='#0284c7', linewidth=2.4, label=f'{cohort_label} (Clean KM)', zorder=3)
            cens_days = durations[events == 0]
            if len(cens_days) > 0:
                cens_surv = [kmf.survival_function_at_times(d).values[0] for d in cens_days]
                ax_km_c.plot(cens_days, cens_surv, '+', color='#0f172a', markersize=9, markeredgewidth=2, label=f'Censored (n={len(cens_days)})', zorder=4)
        ax_km_c.axhline(0.5, color='#64748b', linestyle=':', linewidth=1.4, label='50% Threshold')
        ax_km_c.set_title(f"Kaplan-Meier Survival (Clean Alternative View): {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
        ax_km_c.set_xlabel("Observation Time / Days", fontsize=11, fontweight='bold', labelpad=7)
        ax_km_c.set_ylabel("Survival Probability Ŝ(t)", fontsize=11, fontweight='bold', labelpad=7)
        ax_km_c.set_ylim(-0.02, 1.05)
        ax_km_c.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
        fig_km_c.tight_layout()
        buf_km_c = io.BytesIO()
        fig_km_c.savefig(buf_km_c, format='png', dpi=dpi)
        plt.close(fig_km_c)
        figs_dict['03b_kaplan_meier_clean_alternative.png'] = buf_km_c.getvalue()
    except Exception:
        pass

    # 4. Publication Composite 4-Panel Figure
    try:
        fig_pub = plt.figure(figsize=(13, 10), dpi=dpi)
        gs = fig_pub.add_gridspec(2, 2, hspace=0.32, wspace=0.26)

        # Panel A: Abbott Mortality
        ax_a = fig_pub.add_subplot(gs[0, 0])
        ax_a.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1')
        if len(days) > 0 and len(m_pts) == len(days):
            ax_a.errorbar(days, m_pts, yerr=se_pts, fmt='o-', color='#dc2626', ecolor='#dc2626', capsize=3.0, elinewidth=1.2, markersize=6)
        ax_a.axhline(50.0, color='#64748b', linestyle=':', linewidth=1.2)
        ax_a.set_title("A: Abbott Corrected Mortality", fontsize=11.5, fontweight='bold')
        ax_a.set_xlabel("Time / Days", fontsize=10, fontweight='bold')
        ax_a.set_ylabel("Mortality / % (Mean ± SE)", fontsize=10, fontweight='bold')
        ax_a.set_ylim(-2, 105)

        # Panel B: Probit Regression
        ax_b = fig_pub.add_subplot(gs[0, 1])
        ax_b.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1')
        if len(log_t) > 0:
            ax_b.scatter(log_t, prob_y, color='#0284c7', s=45, edgecolor='black', zorder=4)
            x_f = np.linspace(min(-0.25, min(log_t)-0.05), max(1.25, max(log_t)+0.05), 50)
            ax_b.plot(x_f, a_val + b_val * x_f, color='#0284c7', linewidth=2.0, zorder=3)
        ax_b.axhline(5.0, color='#64748b', linestyle='--', linewidth=1.2)
        ax_b.set_title(f"B: Probit Fit (Y = {a_val:.2f} + {b_val:.2f}x, R²={r2_val:.3f})", fontsize=11.5, fontweight='bold')
        ax_b.set_xlabel("Log10(Time / Days)", fontsize=10, fontweight='bold')
        ax_b.set_ylabel("Probit Value (P)", fontsize=10, fontweight='bold')
        ax_b.set_ylim(2.5, 9.2)

        # Panel C: Kaplan-Meier Survival
        ax_c = fig_pub.add_subplot(gs[1, 0])
        ax_c.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1')
        if kmf is not None and hasattr(kmf, 'survival_function_'):
            kmf.plot_survival_function(ax=ax_c, color='#059669', ci_show=True, ci_alpha=0.15, linewidth=2.2)
        ax_c.axhline(0.5, color='#64748b', linestyle=':', linewidth=1.2)
        ax_c.set_title("C: Kaplan-Meier Survival", fontsize=11.5, fontweight='bold')
        ax_c.set_xlabel("Time / Days", fontsize=10, fontweight='bold')
        ax_c.set_ylabel("Survival Probability", fontsize=10, fontweight='bold')
        ax_c.set_ylim(-0.02, 1.05)

        # Panel D: Environmental Temperature or Feeding
        ax_d = fig_pub.add_subplot(gs[1, 1])
        ax_d.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1')
        temps = c.get('temps', [])
        if any(temps):
            ax_d.plot(days, temps, 'o-', color='#d97706', linewidth=2.0, markersize=5.5)
            ax_d.set_title("D: Incubator Temperature Profile", fontsize=11.5, fontweight='bold')
            ax_d.set_xlabel("Time / Days", fontsize=10, fontweight='bold')
            ax_d.set_ylabel("Temperature / °C", fontsize=10, fontweight='bold')
        else:
            surv_pts = c.get('survival_pct', [])
            ax_d.plot(days, surv_pts, 's-', color='#7c3aed', linewidth=2.0, markersize=5.5)
            ax_d.set_title("D: Empirical Survival Rate", fontsize=11.5, fontweight='bold')
            ax_d.set_xlabel("Time / Days", fontsize=10, fontweight='bold')
            ax_d.set_ylabel("Survival / %", fontsize=10, fontweight='bold')

        fig_pub.suptitle(f"Publication 4-Panel Summary: {cohort_label}", fontsize=14, fontweight='bold', y=0.98)
        fig_pub.tight_layout(rect=[0, 0, 1, 0.96])
        buf_pub = io.BytesIO()
        fig_pub.savefig(buf_pub, format='png', dpi=dpi)
        plt.close(fig_pub)
        figs_dict['04_publication_4panel_figure.png'] = buf_pub.getvalue()
    except Exception:
        pass

    # 5. Lethal Times Profile Bar Chart
    try:
        from modules.parser import calculate_lt_percentiles
        lt_recs = calculate_lt_percentiles(
            intercept_a=a_val, slope_b=b_val, start_time=1.0,
            times_numeric=days, mortality_pct=m_pts,
            percentiles=[10, 20, 30, 50, 90]
        )
        if lt_recs:
            fig_lt, ax_lt = plt.subplots(figsize=(7.5, 4.8), dpi=dpi)
            ax_lt.grid(True, linestyle='--', alpha=0.35, axis='x', color='#cbd5e1')
            lbls = [r['label'] for r in lt_recs]
            vals = [r['effective_elapsed_int'] if np.isfinite(r.get('effective_elapsed_int', np.nan)) else 0.0 for r in lt_recs]
            y_pos = np.arange(len(lbls))
            for i, r in enumerate(lt_recs):
                v = vals[i]
                if v > 0:
                    ax_lt.plot([0, v], [i, i], color='#0284c7', linewidth=2.5, zorder=2)
                    ax_lt.plot(v, i, marker='o', markersize=9, color='#0284c7', markeredgecolor='black', zorder=3)
                    ax_lt.text(v + 0.25, i, f"{int(round(v))} Days ({r['status']})", va='center', ha='left', fontsize=9.5, fontweight='bold')
                else:
                    ax_lt.plot([0, 0.4], [i, i], color='#94a3b8', linestyle=':', linewidth=1.5, zorder=2)
                    ax_lt.text(0.55, i, "Not Reached in Trial", va='center', ha='left', fontsize=9.0, fontstyle='italic', color='#64748b')
            ax_lt.set_yticks(y_pos)
            ax_lt.set_yticklabels(lbls, fontsize=10.5, fontweight='bold')
            ax_lt.set_xlabel("Elapsed Time / Days", fontsize=11, fontweight='bold')
            ax_lt.set_title(f"Lethal Time (LTₓ) Profile: {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
            max_v = max([v for v in vals if np.isfinite(v)], default=5.0)
            ax_lt.set_xlim(-0.2, max_v + 3.5)
            fig_lt.tight_layout()
            buf_lt = io.BytesIO()
            fig_lt.savefig(buf_lt, format='png', dpi=dpi)
            plt.close(fig_lt)
            figs_dict['05_lethal_times_profile.png'] = buf_lt.getvalue()
    except Exception:
        pass

    # 6. Daily Status Distribution Histogram (with Goodness-of-Fit p-value)
    try:
        dead_cts = c.get('dead_counts', [])
        alive_cts = c.get('alive_counts', [])
        if len(dead_cts) > 0:
            fig_hs, ax_hs = plt.subplots(figsize=(7.5, 5.0), dpi=dpi)
            ax_hs.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', axis='y', zorder=1)
            x_p = np.arange(len(dead_cts))
            bw = 0.35
            ax_hs.bar(x_p - bw/2, alive_cts, bw, label='Alive', color='#10b981', edgecolor='black', linewidth=0.8, zorder=3)
            ax_hs.bar(x_p + bw/2, dead_cts, bw, label='Dead', color='#ef4444', edgecolor='black', linewidth=0.8, zorder=3)
            import scipy.stats as sp_stats
            chi_badge = ""
            try:
                if sum(dead_cts) > 0 and len(dead_cts) > 1:
                    chi_r = sp_stats.chisquare(dead_cts)
                    p_chi = chi_r.pvalue
                    p_str = "< 0.001" if p_chi < 0.001 else f"= {p_chi:.4f}"
                    chi_badge = f"Mortality Uniformity χ² = {chi_r.statistic:.2f}, p {p_str}"
                else:
                    chi_badge = "0 Mortality (p = 1.000)"
            except Exception:
                chi_badge = ""
            if chi_badge:
                ax_hs.text(0.04, 0.90, f"Hypothesis Test:\n{chi_badge}", transform=ax_hs.transAxes,
                           fontsize=8.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#cbd5e1', alpha=0.92))
            ax_hs.set_xticks(x_p)
            ax_hs.set_xticklabels([f"Day {i+1}" for i in x_p], rotation=45, ha='right', fontsize=9.0)
            ax_hs.set_title(f"Daily Status Distribution ({chi_badge}): {cohort_label}", fontsize=11.5, fontweight='bold', pad=10)
            ax_hs.set_xlabel("Observation Day", fontsize=11, fontweight='bold')
            ax_hs.set_ylabel("Bee Count", fontsize=11, fontweight='bold')
            ax_hs.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
            ax_hs.spines['top'].set_visible(False)
            ax_hs.spines['right'].set_visible(False)
            fig_hs.tight_layout()
            buf_hs = io.BytesIO()
            fig_hs.savefig(buf_hs, format='png', dpi=dpi)
            plt.close(fig_hs)
            figs_dict['06_daily_status_distribution_histogram.png'] = buf_hs.getvalue()
    except Exception:
        pass

    # 7. Bee Lifespan Distribution Histogram (with Shapiro-Wilk Normality p-value)
    try:
        if len(durations) > 0:
            fig_hl, ax_hl = plt.subplots(figsize=(7.5, 5.0), dpi=dpi)
            ax_hl.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
            import scipy.stats as sp_stats
            max_d_life = max(durations) if len(durations) > 0 else 14
            bins_life = np.arange(0.5, max_d_life + 1.5, 1.0)
            ax_hl.hist(durations, bins=bins_life, color='#0284c7', edgecolor='black', linewidth=1.1, alpha=0.75, zorder=3, label='Bee Lifespan Counts')

            badge_life = ""
            try:
                if len(durations) >= 3 and len(set(durations)) > 1:
                    sw_res = sp_stats.shapiro(durations)
                    sw_w, sw_p = sw_res.statistic, sw_res.pvalue
                    sw_p_str = "< 0.001" if sw_p < 0.001 else f"= {sw_p:.4f}"
                    norm_status = "Non-Normal (Weibull Hazard)" if sw_p < 0.05 else "Normal (Gaussian)"
                    badge_life = f"Shapiro-Wilk Normality:\nW = {sw_w:.3f}, p {sw_p_str}\n({norm_status})"
                elif len(durations) >= 3:
                    badge_life = f"Uniform Lifespan\nN = {len(durations)} bees"
                else:
                    badge_life = f"N = {len(durations)} bees"
            except Exception:
                badge_life = f"N = {len(durations)} bees"

            mean_dur = float(np.mean(durations))
            med_dur = float(np.median(durations))
            ax_hl.axvline(mean_dur, color='#dc2626', linestyle='--', linewidth=1.8, label=f'Mean = {mean_dur:.1f}d')
            ax_hl.axvline(med_dur, color='#10b981', linestyle=':', linewidth=1.8, label=f'Median = {med_dur:.1f}d')

            if badge_life:
                ax_hl.text(0.96, 0.94, badge_life, transform=ax_hl.transAxes, ha='right', va='top',
                           fontsize=8.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#cbd5e1', alpha=0.92))
            ax_hl.set_title(f"Bee Lifespan Distribution Histogram: {cohort_label}", fontsize=12, fontweight='bold', pad=12)
            ax_hl.set_xlabel("Lifespan / Observation Duration (Days)", fontsize=11, fontweight='bold')
            ax_hl.set_ylabel("Number of Bees", fontsize=11, fontweight='bold')
            ax_hl.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
            ax_hl.spines['top'].set_visible(False)
            ax_hl.spines['right'].set_visible(False)
            fig_hl.tight_layout()
            buf_hl = io.BytesIO()
            fig_hl.savefig(buf_hl, format='png', dpi=dpi)
            plt.close(fig_hl)
            figs_dict['07_bee_lifespan_distribution_histogram.png'] = buf_hl.getvalue()
    except Exception:
        pass

    # 8. Daily Sucrose Consumption (if consumption columns exist)
    try:
        if c.get('has_consumption') and c.get('daily_mean_cons'):
            fig_c, ax_c = plt.subplots(figsize=(7.5, 4.8), dpi=dpi)
            ax_c.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1')
            mean_cons = np.array(c['daily_mean_cons'], dtype=float)
            sem_cons = np.array(c.get('daily_sem_cons', np.zeros_like(mean_cons)), dtype=float)
            x_days = np.arange(1, len(mean_cons) + 1)
            ax_c.fill_between(x_days, np.clip(mean_cons - sem_cons, 0, None), mean_cons + sem_cons, color='#d97706', alpha=0.15)
            ax_c.errorbar(x_days, mean_cons, yerr=sem_cons, fmt='o-', color='#d97706', ecolor='#d97706', capsize=3.0, elinewidth=1.2, markersize=6.5, markeredgecolor='black')
            ax_c.set_title(f"Daily Sucrose Intake: {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
            ax_c.set_xlabel("Observation Day", fontsize=11, fontweight='bold')
            ax_c.set_ylabel("Sucrose Consumption (µL / bee / day)", fontsize=11, fontweight='bold')
            fig_c.tight_layout()
            buf_c = io.BytesIO()
            fig_c.savefig(buf_c, format='png', dpi=dpi)
            plt.close(fig_c)
            figs_dict['08_daily_sucrose_consumption.png'] = buf_c.getvalue()
    except Exception:
        pass

    # 9. Feeding Persistence Kaplan-Meier Step Curve (if feeding cessation data exists)
    try:
        from lifelines import KaplanMeierFitter
        if c.get('has_consumption') and 'feeding_cessation_durations' in c:
            f_dur = c['feeding_cessation_durations']
            f_ev = c.get('feeding_cessation_events', np.ones_like(f_dur))
            if len(f_dur) > 0:
                fig_kmf, ax_kmf = plt.subplots(figsize=(7.5, 4.8), dpi=dpi)
                ax_kmf.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1')
                kmf_fd = KaplanMeierFitter()
                kmf_fd.fit(f_dur, event_observed=f_ev, label='Feeding Persistence')
                kmf_fd.plot_survival_function(ax=ax_kmf, color='#059669', ci_show=True, ci_alpha=0.15, linewidth=2.2)
                ax_kmf.axhline(0.5, color='#475569', linestyle=':', linewidth=1.2, label='50% Threshold (FT50)')
                ax_kmf.set_title(f"Feeding Persistence KM Curve: {cohort_label}", fontsize=12.5, fontweight='bold', pad=12)
                ax_kmf.set_xlabel("Elapsed Time / Days", fontsize=11, fontweight='bold')
                ax_kmf.set_ylabel("Feeding Probability Ŝ_feed(t)", fontsize=11, fontweight='bold')
                ax_kmf.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#cbd5e1', fontsize=8.5)
                fig_kmf.tight_layout()
                buf_kmf = io.BytesIO()
                fig_kmf.savefig(buf_kmf, format='png', dpi=dpi)
                plt.close(fig_kmf)
                figs_dict['09_feeding_persistence_km.png'] = buf_kmf.getvalue()
    except Exception:
        pass

    # 10. Raw CSV data
    figs_dict[f"data_{clean_safe_lbl}.csv"] = df.to_csv(index=False).encode('utf-8')

    return figs_dict


def get_all_active_batches(uploaded_file_dict=None):
    """
    Returns an ordered dictionary of {filename: (cohort_display_label, dataframe)}
    for all currently active datasets (from session upload, Tab 1, or defaults).
    """
    import os
    batches = {}
    uploaded_dict = uploaded_file_dict if uploaded_file_dict is not None else st.session_state.get('uploaded_file_dict', {})
    if uploaded_dict:
        for fname, file_data in uploaded_dict.items():
            if isinstance(file_data, tuple):
                c_name, c_df = file_data
            elif isinstance(file_data, dict):
                c_name = file_data.get('name', fname)
                c_df = file_data.get('df')
            else:
                c_name = str(fname)
                c_df = file_data

            if isinstance(c_df, (bytes, bytearray)):
                from modules.tab_multi import load_and_standardize_uploaded_file
                c_df = load_and_standardize_uploaded_file(c_df, fname)
            elif hasattr(c_df, 'read'):
                from modules.tab_multi import load_and_standardize_uploaded_file
                c_df = load_and_standardize_uploaded_file(c_df.read(), fname)

            key_val = extract_key_from_df(c_df)
            clean_fn = str(fname).replace('\\', '/').split('/')[-1]
            s_base = re.sub(r"\.(csv|tsv|txt|xlsx)$", "", clean_fn, flags=re.IGNORECASE)
            lbl = key_val if key_val else s_base
            batches[fname] = (lbl, c_df)
    else:
        # Fallback to active observation sheet in Tab 1
        active_df = st.session_state.get('df')
        if active_df is not None and isinstance(active_df, pd.DataFrame) and not active_df.empty:
            active_name = st.session_state.get('active_sheet_key', 'Active_Observation_Sheet')
            batches['single_active_batch.csv'] = (active_name, active_df)
        else:
            # Fallback to the 4 standard agreed default cohorts
            for c_name, c_df in get_default_4_cohort_dataframes().items():
                safe_fn = c_name.replace(' ', '_').replace('%', 'pct').replace('µL', 'uL') + '.csv'
                batches[safe_fn] = (c_name, c_df)

    return batches


def _compute_export_fingerprint(batches, settings, multi_images=None):
    """Lightweight deterministic fingerprint for caching ZIP archives across reruns."""
    parts = []
    for fname, (lbl, df) in batches.items():
        shape_str = f"{df.shape[0]}x{df.shape[1]}" if isinstance(df, pd.DataFrame) else "none"
        parts.append((str(fname), str(lbl), shape_str))
    sett_tup = tuple(sorted((str(k), str(v)) for k, v in (settings or {}).items()))
    mi_keys = tuple(sorted(multi_images.keys())) if multi_images else ()
    return hash((tuple(parts), sett_tup, mi_keys))


def get_single_plots_zip(settings=None, uploaded_file_dict=None) -> bytes:
    """
    Builds a ZIP package containing the complete suite of single-file plots
    for EVERY uploaded/active dataset (each structured in its own folder).
    Cached in session_state to avoid re-rendering 100+ figures on every rerun.
    """
    if settings is None:
        settings = st.session_state.get('studio_settings', {})
    batches = get_all_active_batches(uploaded_file_dict=uploaded_file_dict)
    if not batches:
        return b""

    fp = _compute_export_fingerprint(batches, settings)
    cache = st.session_state.get('_zip_cache_single', {})
    if uploaded_file_dict is None and cache.get('fp') == fp and cache.get('bytes'):
        return cache['bytes']

    buf = io.BytesIO()
    total_figs = 0
    single_dicts_cache = {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, (fname, (lbl, df)) in enumerate(batches.items()):
            clean_name = re.sub(r'[/\\:*?"<>|]', '_', str(fname).replace('.csv', ''))
            folder_tag = f"dataset_{idx+1}_{clean_name}"
            single_figs = generate_single_file_plot_dict(df, cohort_label=lbl, settings=settings)
            single_dicts_cache[fname] = single_figs
            for fig_name, fig_bytes in single_figs.items():
                zf.writestr(f"single_file_plots/{folder_tag}/{fig_name}", fig_bytes)
                if fig_name.endswith('.png'):
                    total_figs += 1

        manifest = (
            "Bee Analytics Studio — All Single-File Plots Package\n"
            "==============================================================\n\n"
            f"• Number of Datasets: {len(batches)}\n"
            f"• Total Single-File Figures: {total_figs} plots\n"
            "• Resolution: Publication-grade 140–300 DPI\n"
            "• Structure: Each dataset contains its own Probit regression, Abbott mortality,\n"
            "  Kaplan-Meier survival, 4-panel publication composite, and lethal time spectrum.\n"
        )
        zf.writestr("MANIFEST.txt", manifest.encode('utf-8'))

    out_bytes = buf.getvalue()
    if uploaded_file_dict is None:
        st.session_state['_zip_cache_single'] = {'fp': fp, 'bytes': out_bytes, 'dicts': single_dicts_cache}
    return out_bytes


def get_multi_plots_zip() -> bytes:
    """Retrieves or builds the ZIP package containing all multi-CSV comparison plots."""
    multi_images = st.session_state.get('multi_plot_images', {})
    if not multi_images:
        return b""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, data in multi_images.items():
            zf.writestr(fname, data)
        # Include summary dataframe if available
        summary_df = st.session_state.get('multi_summary_df')
        if summary_df is not None and isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
            zf.writestr("multi_csv_probit_summary.csv", summary_df.to_csv(index=False).encode('utf-8'))
    return buf.getvalue()


def get_complete_master_zip(settings=None, uploaded_file_dict=None, multi_images=None) -> bytes:
    """
    Builds the comprehensive master ZIP archive bundling:
    1. multi_cohort_comparison/ : All comparative Multi-CSV plots & summary CSV
    2. single_file_plots/ : A dedicated folder for EVERY uploaded file with all its individual plots
    3. Complete manifest summary.
    """
    if settings is None:
        settings = st.session_state.get('studio_settings', {})
    if multi_images is None:
        multi_images = st.session_state.get('multi_plot_images', {})
    batches = get_all_active_batches(uploaded_file_dict=uploaded_file_dict)

    if not multi_images and not batches:
        return b""

    fp = _compute_export_fingerprint(batches, settings, multi_images)
    cache_m = st.session_state.get('_zip_cache_master', {})
    if uploaded_file_dict is None and cache_m.get('fp') == fp and cache_m.get('bytes'):
        return cache_m['bytes']

    single_cache = st.session_state.get('_zip_cache_single', {})
    cached_single_dicts = single_cache.get('dicts', {}) if (uploaded_file_dict is None and single_cache.get('fp') == _compute_export_fingerprint(batches, settings)) else {}

    buf = io.BytesIO()
    total_single_figs = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. Multi-Cohort Comparison Folder
        for fname, data in multi_images.items():
            zf.writestr(f"multi_cohort_comparison/{fname}", data)
        summary_df = st.session_state.get('multi_summary_df')
        if summary_df is not None and isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
            zf.writestr("multi_cohort_comparison/multi_csv_probit_summary.csv", summary_df.to_csv(index=False).encode('utf-8'))

        # 1b. Multiple Testing Correction Suite (Bonferroni, Holm, BH FDR, BY FDR, Šidák)
        cohort_bees = {}
        try:
            from modules.core.multi_testing import compute_multiple_corrections, generate_multi_testing_plot
            from modules.core.bee_extractor import extract_individual_bee_survival
            from lifelines.statistics import logrank_test
            from itertools import combinations
            import scipy.stats as sp_stats

            for fname, (lbl, c_df) in batches.items():
                b_df = extract_individual_bee_survival(c_df, batch_name=lbl)
                if b_df is not None and not b_df.empty:
                    cohort_bees[lbl] = b_df

            if len(cohort_bees) >= 2:
                p_dict = {}
                for c1, c2 in combinations(cohort_bees.keys(), 2):
                    d1, d2 = cohort_bees[c1], cohort_bees[c2]
                    if np.sum(d1['event']) == 0 and np.sum(d2['event']) == 0:
                        p_dict[f"{c1} vs {c2}"] = 1.0
                    else:
                        try:
                            res = logrank_test(d1['duration'], d2['duration'], event_observed_A=d1['event'], event_observed_B=d2['event'])
                            p_dict[f"{c1} vs {c2}"] = float(res.p_value)
                        except Exception:
                            p_dict[f"{c1} vs {c2}"] = 1.0
                if p_dict:
                    df_mt = compute_multiple_corrections(p_dict)
                    zf.writestr("multi_cohort_comparison/multi_testing_correction_fdr_summary.csv", df_mt.to_csv(index=False).encode('utf-8'))

                    fig_mt = generate_multi_testing_plot(df_mt, dpi=140)
                    buf_mt = io.BytesIO()
                    fig_mt.savefig(buf_mt, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_mt)
                    zf.writestr("multi_cohort_comparison/15_multiple_testing_correction_pvalues.png", buf_mt.getvalue())

                    from modules.core.multi_testing import generate_pvalue_histogram
                    fig_phist = generate_pvalue_histogram(p_dict, dpi=140)
                    buf_phist = io.BytesIO()
                    fig_phist.savefig(buf_phist, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_phist)
                    zf.writestr("multi_cohort_comparison/17_pvalue_distribution_histogram.png", buf_phist.getvalue())
        except Exception:
            pass

        # 1c. Cross-Cohort Lifespan Distribution Histogram (with Kruskal-Wallis & ANOVA p-values)
        try:
            if cohort_bees and len(cohort_bees) >= 2:
                import scipy.stats as sp_stats
                cohort_durs = {lbl: df['duration'].values for lbl, df in cohort_bees.items() if 'duration' in df.columns}
                valid_durs = list(cohort_durs.values())
                if len(valid_durs) >= 2:
                    fig_chl, ax_chl = plt.subplots(figsize=(9.2, 5.2), dpi=140)
                    ax_chl.grid(True, linestyle='--', alpha=0.35, color='#cbd5e1', zorder=1)
                    kw_res = sp_stats.kruskal(*valid_durs)
                    an_res = sp_stats.f_oneway(*valid_durs)
                    kw_p_s = '< 0.0001' if kw_res.pvalue < 0.0001 else f'= {kw_res.pvalue:.4f}'
                    an_p_s = '< 0.0001' if an_res.pvalue < 0.0001 else f'= {an_res.pvalue:.4f}'

                    palette = ['#2563eb', '#0d9488', '#f59e0b', '#dc2626', '#8b5cf6', '#ec4899', '#06b6d4']
                    max_d_c = max([max(d) for d in valid_durs if len(d) > 0], default=14)
                    bins_c = np.arange(0.5, max_d_c + 1.5, 1.0)
                    for idx_c, (lbl, d_vals) in enumerate(cohort_durs.items()):
                        c_col = palette[idx_c % len(palette)]
                        ax_chl.hist(d_vals, bins=bins_c, alpha=0.45, color=c_col, edgecolor='black', linewidth=1.1, label=lbl, zorder=3)

                    badge_c = f"Distribution Tests:\n• Kruskal-Wallis: H = {kw_res.statistic:.2f}, p {kw_p_s}\n• One-Way ANOVA: F = {an_res.statistic:.2f}, p {an_p_s}\n• Starvation Rule: Day 0 Excluded"
                    ax_chl.text(0.97, 0.94, badge_c, transform=ax_chl.transAxes, ha='right', va='top', fontsize=8.8, fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#cbd5e1', alpha=0.92))
                    ax_chl.set_title(f"Cross-Cohort Lifespan Distribution Histogram (Kruskal-Wallis p {kw_p_s} | ANOVA p {an_p_s})", fontsize=11.5, fontweight='bold', pad=12)
                    ax_chl.set_xlabel('Lifespan / Observation Duration (Days)', fontsize=11, fontweight='bold')
                    ax_chl.set_ylabel('Bee Count', fontsize=11, fontweight='bold')
                    ax_chl.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.8)
                    ax_chl.spines['top'].set_visible(False)
                    ax_chl.spines['right'].set_visible(False)
                    fig_chl.tight_layout()
                    buf_chl = io.BytesIO()
                    fig_chl.savefig(buf_chl, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_chl)
                    zf.writestr("multi_cohort_comparison/16_cross_cohort_lifespan_histogram.png", buf_chl.getvalue())
        except Exception:
            pass

        # 1d. Temperature-Faceted Individual Bee Consumption Boxplot & Point-Range Plot (Professor's Multi-Panel Design)
        try:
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
            parsed_for_box = []
            for fname, (lbl, c_df) in batches.items():
                p_res = parse_batch_df(c_df)
                p_item = dict(p_res)
                p_item['name'] = lbl
                p_item['filename'] = fname
                if p_item.get('has_consumption', False):
                    parsed_for_box.append(p_item)
            if parsed_for_box:
                df_fb_exp = extract_individual_bee_consumption_df(parsed_for_box, temp_mode="auto_bins")
                if not df_fb_exp.empty:
                    ctrl_m = df_fb_exp["treatment"].str.lower().str.contains("sucrose|control|ctrl", na=False)
                    ref_v = float(df_fb_exp.loc[ctrl_m, "mean_cons"].mean()) if ctrl_m.any() else float(df_fb_exp["mean_cons"].mean())
                    fig_fb_exp = generate_faceted_bee_consumption_boxplot(
                        df_fb_exp,
                        y_col="mean_cons",
                        y_label="Food Consumption (µL / bee / day)",
                        x_col="treatment",
                        panel_col="temp_panel",
                        hue_col=None,
                        show_ref_line=True,
                        ref_line_val=ref_v,
                        ref_line_label=f"Control Mean ({ref_v:.1f} µL)",
                        dpi=140,
                    )
                    buf_fb_exp = io.BytesIO()
                    fig_fb_exp.savefig(buf_fb_exp, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_fb_exp)
                    zf.writestr("multi_cohort_comparison/18_temperature_faceted_bee_consumption_boxplot.png", buf_fb_exp.getvalue())

                    fig_fb_alt = generate_grouped_treatment_side_by_side_boxplot(
                        df_fb_exp,
                        y_col="mean_cons",
                        y_label="Food Consumption (µL / bee / day)",
                        group_col="treatment_group",
                        temp_col="temp_panel",
                        show_ref_line=True,
                        ref_line_val=ref_v,
                        ref_line_label=f"Control Mean ({ref_v:.1f} µL)",
                        dpi=140,
                    )
                    buf_fb_alt = io.BytesIO()
                    fig_fb_alt.savefig(buf_fb_alt, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_fb_alt)
                    zf.writestr("multi_cohort_comparison/18b_side_by_side_treatment_temperature_boxplot.png", buf_fb_alt.getvalue())

                    fig_pr_exp = generate_temp_pesticide_pointrange_plot(
                        df_fb_exp,
                        y_col="mean_cons",
                        y_label="Mean Food Consumption (µL / bee / day)",
                        x_col="temp_panel",
                        hue_col="treatment_group",
                        err_mode="SEM",
                        connect_lines=True,
                        dpi=140,
                    )
                    buf_pr_exp = io.BytesIO()
                    fig_pr_exp.savefig(buf_pr_exp, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_pr_exp)
                    zf.writestr("multi_cohort_comparison/19_temperature_pesticide_mean_consumption_pointrange.png", buf_pr_exp.getvalue())

                    for enc_key, enc_fn in [
                        ("treat_color_temp_symbol", "19b_pointrange_treat_color_temp_symbol.png"),
                        ("temp_color_treat_symbol", "19c_pointrange_temp_color_treat_symbol.png"),
                    ]:
                        fig_enc = generate_dual_encoded_pointrange_plot(
                            df_fb_exp,
                            y_col="mean_cons",
                            y_label="Mean Food Consumption (µL / bee / day)",
                            group_col="treatment_group",
                            temp_col="temp_panel",
                            err_mode="SEM",
                            encoding_mode=enc_key,
                            connect_within_treatment=True,
                            dpi=140,
                        )
                        buf_enc = io.BytesIO()
                        fig_enc.savefig(buf_enc, format='png', dpi=140, bbox_inches='tight')
                        plt.close(fig_enc)
                        zf.writestr(f"multi_cohort_comparison/{enc_fn}", buf_enc.getvalue())

                    fig_vn_exp = generate_temp_faceted_violin_plot(
                        df_fb_exp,
                        y_col="mean_cons",
                        y_label="Food Consumption (µL / bee / day)",
                        x_col="treatment",
                        panel_col="temp_panel",
                        show_sig_brackets=True,
                        dpi=140,
                    )
                    buf_vn_exp = io.BytesIO()
                    fig_vn_exp.savefig(buf_vn_exp, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_vn_exp)
                    zf.writestr("multi_cohort_comparison/20_temperature_faceted_violin_consumption.png", buf_vn_exp.getvalue())

                    fig_vn_alt = generate_grouped_treatment_side_by_side_violin_plot(
                        df_fb_exp,
                        y_col="mean_cons",
                        y_label="Food Consumption (µL / bee / day)",
                        group_col="treatment_group",
                        temp_col="temp_panel",
                        show_sig_brackets=True,
                        dpi=140,
                    )
                    buf_vn_alt = io.BytesIO()
                    fig_vn_alt.savefig(buf_vn_alt, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_vn_alt)
                    zf.writestr("multi_cohort_comparison/20b_side_by_side_treatment_violin_plot.png", buf_vn_alt.getvalue())

                    fig_hm_exp = generate_bee_treatment_temp_heatmap(
                        df_fb_exp,
                        y_col="mean_cons",
                        cbar_label="Amount of food consumed (µL / bee / day)",
                        show_values=False,
                        dpi=140,
                    )
                    buf_hm_exp = io.BytesIO()
                    fig_hm_exp.savefig(buf_hm_exp, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_hm_exp)
                    zf.writestr("multi_cohort_comparison/21_bee_treatment_temperature_heatmap.png", buf_hm_exp.getvalue())

                    fig_hm_alt = generate_bee_treatment_multicolor_heatmap(
                        df_fb_exp,
                        y_col="mean_cons",
                        unit_label="µL / bee / day",
                        show_values=False,
                        dpi=140,
                    )
                    buf_hm_alt = io.BytesIO()
                    fig_hm_alt.savefig(buf_hm_alt, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_hm_alt)
                    zf.writestr("multi_cohort_comparison/21b_bee_treatment_multicolor_heatmap.png", buf_hm_alt.getvalue())

                df_tr_exp = extract_daily_bee_trajectories(parsed_for_box, temp_mode="auto_bins", alive_only=True)
                if not df_tr_exp.empty:
                    fig_tr_exp = generate_temp_faceted_daily_trajectories_plot(
                        df_tr_exp,
                        y_label="Food Consumption (µL / bee)",
                        show_dots=True,
                        show_sem_bands=True,
                        dpi=140,
                    )
                    buf_tr_exp = io.BytesIO()
                    fig_tr_exp.savefig(buf_tr_exp, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_tr_exp)
                    zf.writestr("multi_cohort_comparison/22_temperature_faceted_daily_trajectories.png", buf_tr_exp.getvalue())

                    fig_tr_alt = generate_treatment_faceted_daily_trajectories_plot(
                        df_tr_exp,
                        y_label="Food Consumption (µL / bee)",
                        show_dots=True,
                        show_sem_bands=True,
                        dpi=140,
                    )
                    buf_tr_alt = io.BytesIO()
                    fig_tr_alt.savefig(buf_tr_alt, format='png', dpi=140, bbox_inches='tight')
                    plt.close(fig_tr_alt)
                    zf.writestr("multi_cohort_comparison/22b_treatment_faceted_daily_trajectories.png", buf_tr_alt.getvalue())
        except Exception:
            pass

        # 2. Single File Plots Folders (for EVERY active uploaded dataset - reuse cached dicts if available)
        for idx, (fname, (lbl, df)) in enumerate(batches.items()):
            clean_name = re.sub(r'[/\\:*?"<>|]', '_', str(fname).replace('.csv', ''))
            folder_tag = f"dataset_{idx+1}_{clean_name}"
            single_figs = cached_single_dicts.get(fname) or generate_single_file_plot_dict(df, cohort_label=lbl, settings=settings)
            for fig_name, fig_bytes in single_figs.items():
                zf.writestr(f"single_file_plots/{folder_tag}/{fig_name}", fig_bytes)
                if fig_name.endswith('.png'):
                    total_single_figs += 1

        # 3. Readme Manifest summary text inside the ZIP
        manifest_text = (
            "Bee Analytics Studio — Complete Master Plot & Data Archive\n"
            "==============================================================\n\n"
            f"• Number of Uploaded/Active Datasets: {len(batches)}\n"
            f"• Single-File Analysis Figures: {total_single_figs} plots across {len(batches)} dataset folders\n"
            f"• Multi-Cohort Comparison Figures & Summaries: {len(multi_images) + 2} files\n"
            "• Resolution: Publication-grade 140–300 DPI\n"
            "• Bioassay Protocol: Post-2h Starvation Rule Compliant (Day 0 Baseline Excluded)\n"
            "• Multiple Testing Corrections: Bonferroni, Holm, Benjamini-Hochberg FDR (E[V/R]), BY, Šidák\n"
            "• Distribution Diagnostics: Goodness-of-Fit χ², Shapiro-Wilk, Kruskal-Wallis, One-Way ANOVA p-values\n\n"
            "DIRECTORY STRUCTURE:\n"
            "├── multi_cohort_comparison/     (Cross-cohort Probit, Faceted Grid, Mortality, Survival, LT50 bars,\n"
            "│                                Lifespan Distribution Histogram with p-values, Multiple Testing\n"
            "│                                Correction P-value Plot, and FDR Summary CSV)\n"
            "└── single_file_plots/           (Dedicated subfolder for every single file containing individual Probit,\n"
            "                                 Standard & Clean Abbott mortality, Standard & Clean Kaplan-Meier,\n"
            "                                 Daily Status Histogram with χ² p-value, Lifespan Histogram with\n"
            "                                 Shapiro-Wilk p-value, 4-panel publication composite, LT profile, and raw CSV)\n"
        )
        zf.writestr("MANIFEST_SUMMARY.txt", manifest_text.encode('utf-8'))

    out_master = buf.getvalue()
    if uploaded_file_dict is None:
        st.session_state['_zip_cache_master'] = {'fp': fp, 'bytes': out_master}
    return out_master


def _get_cached_single_zip(batches, settings):
    fp = _compute_export_fingerprint(batches, settings)
    cache = st.session_state.get('_zip_cache_single', {})
    if cache.get('fp') == fp and cache.get('bytes'):
        return cache['bytes']
    return None


def _get_cached_master_zip(batches, settings, multi_images):
    fp = _compute_export_fingerprint(batches, settings, multi_images)
    cache = st.session_state.get('_zip_cache_master', {})
    if cache.get('fp') == fp and cache.get('bytes'):
        return cache['bytes']
    return None


def render_sidebar_global_download(settings=None):
    """Renders the persistent global download center inside the Streamlit sidebar (lazy on-demand ZIP build)."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("<h3 class='sidebar-h3'>📦 Global Download Center</h3>", unsafe_allow_html=True)
    st.sidebar.caption("Download all figures and summaries across all uploaded files.")

    if settings is None:
        settings = st.session_state.get('studio_settings', {})

    batches = get_all_active_batches()
    n_files = len(batches)
    multi_images = st.session_state.get('multi_plot_images', {})
    n_multi = len(multi_images)

    complete_bytes = _get_cached_master_zip(batches, settings, multi_images)
    single_bytes = _get_cached_single_zip(batches, settings)
    multi_bytes = get_multi_plots_zip()

    if complete_bytes:
        st.sidebar.download_button(
            label=f"🌟 Download Master Bundle ({n_files} Datasets)",
            data=complete_bytes,
            file_name="complete_bee_analytics_master_bundle.zip",
            mime="application/zip",
            use_container_width=True,
            key="sb_dl_complete_master"
        )
    elif n_files > 0:
        if st.sidebar.button(f"⚡ Prepare Master Bundle ({n_files} Files)", use_container_width=True, key="sb_prep_master"):
            with st.spinner("Building master ZIP bundle..."):
                get_complete_master_zip(settings=settings)
            st.rerun()

    if single_bytes:
        st.sidebar.download_button(
            label=f"📦 Download Single-File Plots ({n_files} Datasets)",
            data=single_bytes,
            file_name="all_single_file_plots.zip",
            mime="application/zip",
            use_container_width=True,
            key="sb_dl_single_all"
        )
    elif n_files > 0:
        if st.sidebar.button(f"⚡ Prepare Single Plots ({n_files} Files)", use_container_width=True, key="sb_prep_single"):
            with st.spinner("Building single-file plots ZIP..."):
                get_single_plots_zip(settings=settings)
            st.rerun()

    if multi_bytes:
        st.sidebar.download_button(
            label=f"📊 Multi-Cohort Comparison Plots ({n_multi} Figs)",
            data=multi_bytes,
            file_name="all_multi_cohort_plots.zip",
            mime="application/zip",
            use_container_width=True,
            key="sb_dl_multi_all"
        )


def render_header_global_download(settings=None):
    """Renders an interactive quick-download bar directly in the top header (lazy on-demand ZIP build)."""
    if settings is None:
        settings = st.session_state.get('studio_settings', {})

    batches = get_all_active_batches()
    n_files = len(batches)
    multi_images = st.session_state.get('multi_plot_images', {})
    n_multi = len(multi_images)

    if n_files == 0 and n_multi == 0:
        return

    single_bytes = _get_cached_single_zip(batches, settings)
    multi_bytes = get_multi_plots_zip()
    complete_bytes = _get_cached_master_zip(batches, settings, multi_images)

    st.markdown("""
<div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 12px; padding: 10px 18px; margin-bottom: 14px;">
    <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
        <span style="font-weight: 700; color: #b45309; font-size: 13.5px;">⚡ Global One-Click Figure Exports (On-Demand ZIP Archives):</span>
    </div>
</div>
""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        if single_bytes:
            st.download_button(
                label=f"📦 Download Single Plots ({n_files} Datasets)",
                data=single_bytes,
                file_name="all_single_file_plots.zip",
                mime="application/zip",
                use_container_width=True,
                key="hdr_dl_single_all"
            )
        elif n_files > 0:
            if st.button(f"⚡ Prepare Single Plots ZIP ({n_files} Files)", use_container_width=True, key="hdr_prep_single"):
                with st.spinner("Rendering single-file plots ZIP..."):
                    get_single_plots_zip(settings=settings)
                st.rerun()
        else:
            st.button("📦 Single Plots (Upload Files)", disabled=True, use_container_width=True, key="hdr_dl_single_dis")

    with col2:
        if multi_bytes:
            st.download_button(
                label=f"📊 Multi Plots ({n_multi} Figs)",
                data=multi_bytes,
                file_name="all_multi_cohort_plots.zip",
                mime="application/zip",
                use_container_width=True,
                key="hdr_dl_multi_all"
            )
        else:
            st.button("📊 Multi Plots (Open Tab 2)", disabled=True, use_container_width=True, key="hdr_dl_multi_dis")

    with col3:
        if complete_bytes:
            st.download_button(
                label=f"🌟 Download Master Bundle ({n_files} Files)",
                data=complete_bytes,
                file_name="complete_bee_analytics_master_bundle.zip",
                mime="application/zip",
                use_container_width=True,
                key="hdr_dl_master_all"
            )
        elif n_files > 0:
            if st.button(f"🌟 Prepare Master Bundle ({n_files} Files)", use_container_width=True, key="hdr_prep_master"):
                with st.spinner("Building complete master ZIP..."):
                    get_complete_master_zip(settings=settings)
                st.rerun()
        else:
            st.button("🌟 Complete Bundle (Awaiting Plots)", disabled=True, use_container_width=True, key="hdr_dl_master_dis")


