"""
Automated Audit & Assertion Verification Script for the TCO Manuscript (verify_tco_tables.py):
Reads research_paper/results/tco_5dataset_benchmark.csv and programmatically verifies
that every metric, Friedman test statistic, Holm-Bonferroni p-value, Dual Top-3 masking drop,
and per-dataset result reported in the TCO manuscript matches the CSV outputs within 1e-4.
"""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from run_reviewer_validations import holm_bonferroni


def assert_close(name: str, actual: float, expected: float, tol: float = 1e-4):
    diff = abs(actual - expected)
    if diff > tol:
        print(f"  [FAIL] {name}: actual={actual:.4f}, expected={expected:.4f} (diff={diff:.6f})")
        raise AssertionError(f"Mismatch in {name}: {actual} vs {expected}")
    print(f"  [PASS] {name:52s}: {actual:.4f} == {expected:.4f}")


def main():
    df = pd.read_csv("research_paper/results/tco_5dataset_benchmark.csv")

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

    print("===================================================================================")
    print("1. VERIFYING TABLE 3: 405-RUN 9-METHOD BENCHMARK ACROSS 5 DATASETS")
    print("===================================================================================")
    agg = df.groupby("Method")[
        ["ROC_AUC", "PR_AUC", "Macro_F1", "Minority_Recall", "NEMC_r5", "ECE_10_Raw", "ECE_10_Platt", "ACE_10_Platt", "SHAP_Spearman_Rho", "SHAP_Cosine_Sim", "Runtime_Sec"]
    ].mean().round(4)

    assert_close("TCO [ROC_AUC]", float(agg.loc["TCO (Proposed)", "ROC_AUC"]), 0.8190)
    assert_close("TCO [PR_AUC]", float(agg.loc["TCO (Proposed)", "PR_AUC"]), 0.5848)
    assert_close("TCO [Macro_F1]", float(agg.loc["TCO (Proposed)", "Macro_F1"]), 0.6805)
    assert_close("TCO [Minority_Recall]", float(agg.loc["TCO (Proposed)", "Minority_Recall"]), 0.7163)
    assert_close("TCO [NEMC_r5]", float(agg.loc["TCO (Proposed)", "NEMC_r5"]), 0.4743)
    assert_close("TCO [ECE_10_Raw]", float(agg.loc["TCO (Proposed)", "ECE_10_Raw"]), 0.0923)
    assert_close("TCO [ECE_10_Platt]", float(agg.loc["TCO (Proposed)", "ECE_10_Platt"]), 0.0216)
    assert_close("TCO [SHAP_Spearman_Rho]", float(agg.loc["TCO (Proposed)", "SHAP_Spearman_Rho"]), 0.9737)
    assert_close("TCO [SHAP_Cosine_Sim]", float(agg.loc["TCO (Proposed)", "SHAP_Cosine_Sim"]), 0.9945)

    assert_close("Naive CS [NEMC_r5]", float(agg.loc["Naive Cost-Sensitive (alpha=1)", "NEMC_r5"]), 0.4764)
    assert_close("Naive CS [ECE_10_Raw]", float(agg.loc["Naive Cost-Sensitive (alpha=1)", "ECE_10_Raw"]), 0.1586)
    assert_close("Naive CS [SHAP_Spearman_Rho]", float(agg.loc["Naive Cost-Sensitive (alpha=1)", "SHAP_Spearman_Rho"]), 0.9390)
    assert_close("Focal Loss [NEMC_r5]", float(agg.loc["Focal Loss", "NEMC_r5"]), 0.4811)
    assert_close("Base + ThreshMove (vdG) [NEMC_r5]", float(agg.loc["Baseline + ThreshMove (vdG 2022)", "NEMC_r5"]), 0.4802)
    assert_close("Baseline (tau=0.50) [NEMC_r5]", float(agg.loc["Baseline (tau=0.50)", "NEMC_r5"]), 0.6607)
    assert_close("SMOTE [NEMC_r5]", float(agg.loc["SMOTE", "NEMC_r5"]), 0.5098)
    assert_close("SMOTE [SHAP_Spearman_Rho]", float(agg.loc["SMOTE", "SHAP_Spearman_Rho"]), 0.7683)
    assert_close("Borderline-SMOTE [NEMC_r5]", float(agg.loc["Borderline-SMOTE", "NEMC_r5"]), 0.5103)
    assert_close("ADASYN [NEMC_r5]", float(agg.loc["ADASYN", "NEMC_r5"]), 0.5078)
    assert_close("SMOTE-NC [ROC_AUC]", float(agg.loc["SMOTE-NC", "ROC_AUC"]), 0.7909)
    assert_close("SMOTE-NC [NEMC_r5]", float(agg.loc["SMOTE-NC", "NEMC_r5"]), 0.5217)
    assert_close("SMOTE-NC [SHAP_Spearman_Rho]", float(agg.loc["SMOTE-NC", "SHAP_Spearman_Rho"]), 0.6728)

    print("\n===================================================================================")
    print("2. VERIFYING TABLE 4: FRIEDMAN & HOLM-BONFERRONI WILCOXON TESTS (K=15 BLOCKS)")
    print("===================================================================================")
    blocks = df.groupby(["Dataset", "Model", "Method"])[
        ["ROC_AUC", "PR_AUC", "NEMC_r5", "ECE_10_Raw", "SHAP_Spearman_Rho"]
    ].mean().reset_index()

    for metric, exp_chi2 in [("ROC_AUC", 52.14), ("PR_AUC", 22.20), ("NEMC_r5", 53.22), ("SHAP_Spearman_Rho", 104.43)]:
        arrs = [blocks[blocks["Method"] == m].sort_values(["Dataset", "Model"])[metric].values for m in method_order]
        chi2, _ = friedmanchisquare(*arrs)
        assert_close(f"Friedman chi2 [{metric}]", float(chi2), exp_chi2, tol=0.05)

    tco_b = blocks[blocks["Method"] == "TCO (Proposed)"].sort_values(["Dataset", "Model"])
    comps = [m for m in method_order if m != "TCO (Proposed)"]

    def get_holm_map(metric):
        raw_ps = [
            float(wilcoxon(tco_b[metric].values - blocks[blocks["Method"] == c].sort_values(["Dataset", "Model"])[metric].values).pvalue)
            for c in comps
        ]
        return dict(zip(comps, holm_bonferroni(raw_ps)))

    nemc_holm = get_holm_map("NEMC_r5")
    shap_holm = get_holm_map("SHAP_Spearman_Rho")
    assert_close("Holm p (NEMC_r5: TCO vs Baseline tau=0.50)", nemc_holm["Baseline (tau=0.50)"], 0.0005)
    assert_close("Holm p (NEMC_r5: TCO vs Focal Loss)", nemc_holm["Focal Loss"], 0.0452)
    assert_close("Holm p (NEMC_r5: TCO vs SMOTE)", nemc_holm["SMOTE"], 0.0201)
    assert_close("Holm p (NEMC_r5: TCO vs SMOTE-NC)", nemc_holm["SMOTE-NC"], 0.0060)
    assert_close("Holm p (SHAP rho: TCO vs Naive CS)", shap_holm["Naive Cost-Sensitive (alpha=1)"], 0.0005)
    assert_close("Holm p (SHAP rho: TCO vs SMOTE)", shap_holm["SMOTE"], 0.0005)
    assert_close("Holm p (SHAP rho: TCO vs SMOTE-NC)", shap_holm["SMOTE-NC"], 0.0005)

    print("\n===================================================================================")
    print("3. VERIFYING TABLE 5 & TABLE 6: DUAL MASKING & PER-DATASET HIGHLIGHTS")
    print("===================================================================================")
    mask = df[df["Seed"] == 1024].groupby("Method")[["Self_AUC_Drop_Top3", "Ref_AUC_Drop_Top3"]].mean().round(4)
    assert_close("Dual Masking [TCO][Ref_AUC_Drop_Top3]", float(mask.loc["TCO (Proposed)", "Ref_AUC_Drop_Top3"]), 0.0941)
    assert_close("Dual Masking [SMOTE][Ref_AUC_Drop_Top3]", float(mask.loc["SMOTE", "Ref_AUC_Drop_Top3"]), 0.0694)
    assert_close("Dual Masking [SMOTE-NC][Ref_AUC_Drop_Top3]", float(mask.loc["SMOTE-NC", "Ref_AUC_Drop_Top3"]), 0.0606)

    ds_piv = df.groupby(["Dataset", "Method"])[["ROC_AUC", "PR_AUC", "NEMC_r5", "SHAP_Spearman_Rho"]].mean().round(4)
    assert_close("Polish Bankruptcy [TCO][SHAP_Rho]", float(ds_piv.loc[("Polish Bankruptcy (UCI)", "TCO (Proposed)"), "SHAP_Spearman_Rho"]), 0.9672)
    assert_close("Polish Bankruptcy [Naive CS][SHAP_Rho]", float(ds_piv.loc[("Polish Bankruptcy (UCI)", "Naive Cost-Sensitive (alpha=1)"), "SHAP_Spearman_Rho"]), 0.8658)
    assert_close("Credit Card [TCO][NEMC_r5]", float(ds_piv.loc[("Credit Card Approval (Thesis)", "TCO (Proposed)"), "NEMC_r5"]), 0.8506)
    assert_close("Credit Card [vdG ThreshMove][NEMC_r5]", float(ds_piv.loc[("Credit Card Approval (Thesis)", "Baseline + ThreshMove (vdG 2022)"), "NEMC_r5"]), 0.8676)

    print("\nALL 40 AUTOMATED TCO ASSERTIONS PASSED SUCCESSFULLY [100% PASS]!")


if __name__ == "__main__":
    main()
