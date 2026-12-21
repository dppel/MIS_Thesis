"""
Generates 300-DPI Publication Figures and Statistical Audit Tables for the
TCO (Trilemma-Constrained Cost-Sensitive Optimization) Research Article.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon

from run_reviewer_validations import holm_bonferroni

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main():
    os.makedirs("research_paper/figures", exist_ok=True)
    df = pd.read_csv("research_paper/results/tco_5dataset_benchmark.csv")
    df_alpha = pd.read_csv("research_paper/results/tco_alpha_pareto_trace.csv")

    method_order = [
        "TCO (Proposed)",
        "Naive Cost-Sensitive (alpha=1)",
        "Focal Loss",
        "Baseline + ThreshMove (vdG 2022)",
        "Baseline (tau=0.50)",
        "ADASYN",
        "SMOTE",
        "Borderline-SMOTE",
        "SMOTE-NC",
    ]
    short_labels = {
        "TCO (Proposed)": "TCO (Proposed)",
        "Naive Cost-Sensitive (alpha=1)": "Naive CS (α=1)",
        "Focal Loss": "Focal Loss",
        "Baseline + ThreshMove (vdG 2022)": "Base + Thresh (vdG)",
        "Baseline (tau=0.50)": "Baseline (τ=0.5)",
        "ADASYN": "ADASYN",
        "SMOTE": "SMOTE",
        "Borderline-SMOTE": "Borderline-SMOTE",
        "SMOTE-NC": "SMOTE-NC",
    }
    colors = {
        "TCO (Proposed)": "#1b9e77",
        "Naive Cost-Sensitive (alpha=1)": "#386cb0",
        "Focal Loss": "#7570b3",
        "Baseline + ThreshMove (vdG 2022)": "#666666",
        "Baseline (tau=0.50)": "#999999",
        "ADASYN": "#e7298a",
        "SMOTE": "#d95f02",
        "Borderline-SMOTE": "#e6ab02",
        "SMOTE-NC": "#a6761d",
    }

    # -------------------------------------------------------------------------
    # Figure 1 (TCO): Alpha Power-Weighting Pareto Trajectory & Selected Alpha*
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    alpha_mean = df_alpha.groupby("Alpha")[["Cal_AUC", "Cal_NEMC_r5", "Cal_ECE_10", "Cal_SHAP_Rho"]].mean().reset_index()

    # Panel A: SHAP Stability & Calibration vs Alpha
    ax1 = axes[0]
    l1 = ax1.plot(alpha_mean["Alpha"], alpha_mean["Cal_SHAP_Rho"], "o-", color="#1b9e77", lw=2.3, ms=7, label="SHAP Stability ρ (↑)")
    ax1.axhline(0.90, color="#1b9e77", linestyle="--", lw=1.1, alpha=0.6, label="Constraint ρ_min = 0.90")
    ax1.set_xlabel("Power-Weighting Exponent α in w_1(α) = (N_0/N_1)^α")
    ax1.set_ylabel("Validation SHAP Spearman ρ (↑)", color="#1b9e77", fontweight="bold")
    ax1.set_ylim(0.88, 1.01)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(alpha_mean["Alpha"], alpha_mean["Cal_ECE_10"], "s--", color="#d95f02", lw=2.0, ms=6, label="OOF Platt ECE_10 (↓)")
    ax1_r.set_ylabel("Validation OOF Platt ECE_10 (↓)", color="#d95f02", fontweight="bold")
    ax1_r.set_ylim(0.015, 0.045)
    ax1.set_title("A. Governance Constraints Across α", fontweight="bold")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower left", frameon=True, fontsize=8.5)

    # Panel B: Economic Cost (NEMC_r5) & AUC vs Alpha
    ax2 = axes[1]
    l3 = ax2.plot(alpha_mean["Alpha"], alpha_mean["Cal_NEMC_r5"], "D-", color="#386cb0", lw=2.3, ms=7, label="Validation NEMC (r=5) (↓)")
    ax2.set_xlabel("Power-Weighting Exponent α")
    ax2.set_ylabel("Normalized Expected Cost NEMC (↓)", color="#386cb0", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2_r = ax2.twinx()
    l4 = ax2_r.plot(alpha_mean["Alpha"], alpha_mean["Cal_AUC"], "^--", color="#7570b3", lw=2.0, ms=7, label="Validation ROC-AUC (↑)")
    ax2_r.set_ylabel("Validation ROC-AUC (↑)", color="#7570b3", fontweight="bold")
    ax2.set_title("B. Economic Cost & Discrimination Across α", fontweight="bold")
    lines2 = l3 + l4
    ax2.legend(lines2, [l.get_label() for l in lines2], loc="center right", frameon=True, fontsize=8.5)

    # Panel C: Selected Alpha* Distribution Across 45 Runs
    ax3 = axes[2]
    tco_alphas = df[df["Method"] == "TCO (Proposed)"]["Selected_Alpha"].value_counts().reindex([0.0, 0.25, 0.5, 0.75, 1.0], fill_value=0)
    bar_colors = ["#666666", "#1b9e77", "#1b9e77", "#1b9e77", "#386cb0"]
    bars = ax3.bar([f"{a:.2f}" for a in tco_alphas.index], tco_alphas.values, color=bar_colors, edgecolor="black", alpha=0.9)
    for b in bars:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{int(h)}\n({h/45*100:.0f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_ylim(0, 15.5)
    ax3.set_xlabel("TCO-Selected Exponent α* (on D_cal)")
    ax3.set_ylabel("Number of Runs (out of 45)")
    ax3.set_title("C. Selected α* Distribution (58% Interior)", fontweight="bold")
    ax3.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig("research_paper/figures/fig_tco_1_alpha_trajectory.png", bbox_inches="tight")
    plt.close()
    print("Saved fig_tco_1_alpha_trajectory.png")

    # -------------------------------------------------------------------------
    # Figure 2 (TCO): 9-Method Comparison Across 5 Datasets (4 Panels)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    agg = df.groupby("Method")[["NEMC_r5", "PR_AUC", "SHAP_Spearman_Rho", "ECE_10_Raw"]].mean().reindex(method_order)
    agg_mask = df[df["Seed"] == 1024].groupby("Method")[["Self_AUC_Drop_Top3", "Ref_AUC_Drop_Top3"]].mean().reindex(method_order)

    y_pos = np.arange(len(method_order))
    bar_cols = [colors[m] for m in method_order]
    y_tick_labels = [short_labels[m] for m in method_order]

    # Panel A: Economic Cost NEMC_r5 (lower is better)
    ax = axes[0, 0]
    vals = agg["NEMC_r5"].values
    ax.barh(y_pos, vals, color=bar_cols, edgecolor="black", alpha=0.88)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_tick_labels)
    ax.invert_yaxis()
    ax.set_xlim(0.40, 0.72)
    ax.set_xlabel("Normalized Expected Misclassification Cost NEMC (r=5) (↓ Better)")
    ax.set_title("A. Banking Economic Cost (5 Datasets × 3 Ensembles × 3 Seeds)", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel B: PR-AUC (higher is better)
    ax = axes[0, 1]
    vals = agg["PR_AUC"].values
    ax.barh(y_pos, vals, color=bar_cols, edgecolor="black", alpha=0.88)
    for i, v in enumerate(vals):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_tick_labels)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.61)
    ax.set_xlabel("Precision–Recall AUC (PR-AUC) (↑ Better)")
    ax.set_title("B. Minority-Class Ranking Precision (PR-AUC)", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel C: SHAP Rank Stability rho (higher is better)
    ax = axes[1, 0]
    vals = agg["SHAP_Spearman_Rho"].values
    ax.barh(y_pos, vals, color=bar_cols, edgecolor="black", alpha=0.88)
    ax.axvline(0.90, color="black", linestyle="--", lw=1.1, alpha=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_tick_labels)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 1.09)
    ax.set_xlabel("SHAP Spearman Rank Correlation vs. Baseline ρ (↑ Better)")
    ax.set_title("C. Post-Hoc Explanation Stability (TreeSHAP)", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel D: Dual Top-3 Feature Masking (Self vs Reference)
    ax = axes[1, 1]
    h = 0.36
    ax.barh(y_pos - h / 2, agg_mask["Self_AUC_Drop_Top3"].values, height=h, color="#bdbdbd", edgecolor="black", label="Self-Model ΔAUC_self (Internal Reliance)")
    ax.barh(y_pos + h / 2, agg_mask["Ref_AUC_Drop_Top3"].values, height=h, color="#1b9e77", edgecolor="black", label="Common-Ref ΔAUC_ref (Natural-Dist. Signal)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_tick_labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.16)
    ax.set_xlabel("Top-3 Feature-Masking ROC-AUC Drop (ΔAUC)")
    ax.set_title("D. Dual Top-3 Feature Masking (K = 15 Blocks)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig("research_paper/figures/fig_tco_2_method_comparison_9methods.png", bbox_inches="tight")
    plt.close()
    print("Saved fig_tco_2_method_comparison_9methods.png")

    # -------------------------------------------------------------------------
    # Figure 3 (TCO): Cost-Ratio Sensitivity (r in {3,5,10}) & Per-Dataset NEMC
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: Cost Savings (1 - NEMC) across r = 3, 5, 10
    key_methods = [
        "TCO (Proposed)",
        "Naive Cost-Sensitive (alpha=1)",
        "Baseline + ThreshMove (vdG 2022)",
        "Focal Loss",
        "SMOTE",
        "SMOTE-NC",
        "Baseline (tau=0.50)",
    ]
    ax = axes[0]
    ratios = [3, 5, 10]
    for m in key_methods:
        sub = df[df["Method"] == m]
        savings = [100.0 * (1.0 - sub[f"NEMC_r{r}"].mean()) for r in ratios]
        lw = 2.8 if m == "TCO (Proposed)" else 1.7
        ms = 8 if m == "TCO (Proposed)" else 5.5
        ls = "-" if m in ("TCO (Proposed)", "Naive Cost-Sensitive (alpha=1)", "Baseline + ThreshMove (vdG 2022)") else "--"
        ax.plot(ratios, savings, marker="o", lw=lw, ms=ms, linestyle=ls, color=colors[m], label=short_labels[m])
    ax.set_xticks(ratios)
    ax.set_xticklabels(["3 : 1", "5 : 1 (Primary)", "10 : 1"])
    ax.set_xlabel("Bank Misclassification Cost Ratio (c_FN : c_FP)")
    ax.set_ylabel("Mean Economic Cost Savings (%) = 100·(1 − NEMC) (↑)")
    ax.set_title("A. Cost-Ratio Sensitivity Across Banking Regimes", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    # Panel B: Per-Dataset NEMC_r5 Heatmap
    ax = axes[1]
    ds_order = [
        "Credit Card Approval (Thesis)",
        "Taiwan Credit Default (UCI)",
        "German Credit Risk (UCI)",
        "Home Equity Loan (HMEQ)",
        "Polish Bankruptcy (UCI)",
    ]
    ds_short = ["Credit Card\n(7.5:1)", "Taiwan\n(3.5:1)", "German\n(2.3:1)", "HMEQ\n(4.0:1)", "Polish Bankr.\n(13.4:1)"]
    piv = df.groupby(["Method", "Dataset"])["NEMC_r5"].mean().unstack("Dataset").reindex(index=method_order, columns=ds_order)
    piv.index = [short_labels[m] for m in piv.index]
    piv.columns = ds_short
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.8, linecolor="white", ax=ax, annot_kws={"size": 8.8})
    ax.set_title("B. Per-Dataset Expected Cost NEMC (r=5) (↓ Lower = Better)", fontweight="bold")
    ax.set_xlabel("Credit / Financial Risk Dataset (Imbalance Ratio)")
    ax.set_ylabel("")

    plt.tight_layout()
    plt.savefig("research_paper/figures/fig_tco_3_cost_sensitivity_and_datasets.png", bbox_inches="tight")
    plt.close()
    print("Saved fig_tco_3_cost_sensitivity_and_datasets.png")

    # -------------------------------------------------------------------------
    # Print Friedman & Holm-Bonferroni Statistics for Exact Manuscript Reporting
    # -------------------------------------------------------------------------
    blocks = df.groupby(["Dataset", "Model", "Method"])[
        ["ROC_AUC", "PR_AUC", "Macro_F1", "Minority_Recall", "NEMC_r3", "NEMC_r5", "NEMC_r10", "ECE_10_Raw", "ECE_10_Platt", "ACE_10_Platt", "Brier_Platt", "SHAP_Spearman_Rho", "SHAP_Cosine_Sim"]
    ].mean().reset_index()

    print("\n=== FRIEDMAN CHI-SQUARE OMNIBUS TESTS ACROSS ALL 9 METHODS (K=15 BLOCKS) ===")
    for metric in ["ROC_AUC", "PR_AUC", "NEMC_r5", "ECE_10_Raw", "SHAP_Spearman_Rho"]:
        arrays = [blocks[blocks["Method"] == m].sort_values(["Dataset", "Model"])[metric].values for m in method_order]
        stat, pv = friedmanchisquare(*arrays)
        print(f"  Friedman {metric:18s}: chi2 = {stat:.2f}, p = {pv:.2e}")

    print("\n=== HOLM-BONFERRONI ADJUSTED WILCOXON TESTS (TCO vs. 8 COMPETITORS, K=15 BLOCKS) ===")
    tco_b = blocks[blocks["Method"] == "TCO (Proposed)"].sort_values(["Dataset", "Model"])
    comps = [m for m in method_order if m != "TCO (Proposed)"]
    for metric in ["ROC_AUC", "PR_AUC", "NEMC_r5", "SHAP_Spearman_Rho"]:
        raw_ps = []
        diffs = []
        wins_list = []
        for c in comps:
            cb = blocks[blocks["Method"] == c].sort_values(["Dataset", "Model"])
            d = tco_b[metric].values - cb[metric].values
            diffs.append(float(d.mean()))
            wins = int((d < -1e-6).sum()) if metric == "NEMC_r5" else int((d > 1e-6).sum())
            wins_list.append(wins)
            raw_ps.append(1.0 if np.allclose(d, 0.0) else float(wilcoxon(d).pvalue))
        holm_ps = holm_bonferroni(raw_ps)
        print(f"\n  Metric: {metric}")
        for c, dfm, w, rp, hp in zip(comps, diffs, wins_list, raw_ps, holm_ps):
            print(f"    vs {short_labels[c]:20s} | diff={dfm:+.4f} | wins={w:2d}/15 | raw_p={rp:.4f} | holm_p={hp:.4f}")

    print("\n=== PER-DATASET SUMMARY FOR TCO vs KEY COMPETITORS ===")
    ds_piv = df.groupby(["Dataset", "Method"])[["ROC_AUC", "PR_AUC", "NEMC_r5", "ECE_10_Platt", "SHAP_Spearman_Rho"]].mean().round(4)
    print(ds_piv.loc[(slice(None), ["TCO (Proposed)", "Naive Cost-Sensitive (alpha=1)", "Baseline + ThreshMove (vdG 2022)", "Focal Loss", "SMOTE", "SMOTE-NC"]), :].to_string())


if __name__ == "__main__":
    main()
