"""
TCO (Trilemma-Constrained Cost-Sensitive Optimization) Experimental Suite.
Evaluates the proposed TCO algorithm against 8 state-of-the-art imbalance handling methods:
  1. Baseline (Unweighted, tau=0.50)
  2. Baseline + ThreshMove (van den Goorbergh et al., 2022: unweighted + Platt + Bayes threshold tau*)
  3. SMOTE (+ Platt + tau*)
  4. Borderline-SMOTE (+ Platt + tau*)
  5. SMOTE-NC (categorical-aware pre-OHE oversampling on mixed datasets + Platt + tau*)
  6. ADASYN (+ Platt + tau*)
  7. Focal Loss (second-order custom Focal Loss for GBDTs / focal-weighted RF + Platt + tau*)
  8. Naive Cost-Sensitive (alpha=1.0, w_1 = N_0/N_1 + Platt + tau*)
  9. TCO (Proposed: Trilemma-Constrained Power Weighting alpha* in [0, 1] + Platt + tau*)

Across:
  - 5 Public Credit Risk / Bankruptcy Datasets (Thesis Credit Card, UCI Taiwan, UCI German, HMEQ, UCI Polish Bankruptcy)
  - 3 Tree Ensemble Architectures (Random Forest, XGBoost, LightGBM)
  - 3 Independent Stratified Random Seeds (1024, 42, 2024) -> K = 15 seed-averaged dataset-model blocks

Metrics:
  - Discrimination: ROC-AUC, PR-AUC, Macro-F1 (at tau*), Minority Recall (at tau*)
  - Economic Cost: Normalized Expected Misclassification Cost NEMC(r) at r in {3, 5, 10}
  - Calibration: ECE_10_Raw, ECE_10_Platt, Adaptive ACE_10_Platt, Brier_Platt
  - Explainability: SHAP Spearman rho, Cosine Sim, Top-5 Overlap, and Dual Top-3 Feature Masking (Delta AUC_self, Delta AUC_ref)
  - Efficiency: End-to-end training/selection runtime (seconds)
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from scipy.special import logit, expit

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score, brier_score_loss

from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, SMOTENC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

from data_loader import get_five_datasets
from run_experiments import compute_ece, extract_global_shap_vector, cosine_sim
from run_reviewer_validations import compute_ece_quantile, holm_bonferroni


# -------------------------------------------------------------------------
# Custom Second-Order Focal Loss Objective for XGBoost and LightGBM
# -------------------------------------------------------------------------
def focal_loss_objective(y_true: np.ndarray, y_pred_margin: np.ndarray, gamma: float = 2.0, alpha_pos: float = 0.75):
    """
    Exact first-order gradient and positive-clipped second-order Hessian for binary Focal Loss:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    p = expit(y_pred_margin)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    y = y_true.astype(float)

    # pt = p if y=1 else 1-p
    pt = np.where(y == 1.0, p, 1.0 - p)
    at = np.where(y == 1.0, alpha_pos, 1.0 - alpha_pos)
    sign = np.where(y == 1.0, -1.0, 1.0)

    # First derivative w.r.t. margin z:
    # dFL/dz = at * sign * (1 - pt)^gamma * [gamma * pt * log(pt) + (1 - pt)] * ...
    # Using exact identity: d(p)/dz = p*(1-p), d(pt)/dz = -sign * pt * (1 - pt)
    one_minus_pt = 1.0 - pt
    log_pt = np.log(pt)
    grad = at * sign * (one_minus_pt ** gamma) * (one_minus_pt - gamma * pt * log_pt)

    # Second derivative (positive-clipped for Newton step stability)
    u = one_minus_pt ** gamma
    v = one_minus_pt - gamma * pt * log_pt
    du_dpt = -gamma * (one_minus_pt ** (gamma - 1.0))
    dv_dpt = -1.0 - gamma * (log_pt + 1.0)
    d2 = at * pt * one_minus_pt * (-(du_dpt * v + u * dv_dpt))
    hess = np.maximum(d2, 1e-6)
    return grad, hess


def xgb_focal_obj(y_true, y_pred):
    return focal_loss_objective(y_true, y_pred, gamma=2.0, alpha_pos=0.75)


def lgb_focal_obj(y_true, y_pred):
    return focal_loss_objective(y_true, y_pred, gamma=2.0, alpha_pos=0.75)


# -------------------------------------------------------------------------
# Economic Cost & Calibration Helpers
# -------------------------------------------------------------------------
def compute_nemc(y_true: np.ndarray, y_prob: np.ndarray, cost_ratio: float = 5.0, threshold: float = None) -> float:
    """
    Normalized Expected Misclassification Cost (NEMC):
        NEMC(r) = (r * FN + 1 * FP) / (r * N_1)
    where r = c_FN / c_FP is the bank's default-to-opportunity cost ratio.
    A trivial 'approve all' model yields NEMC = 1.0; lower is better (0.0 = perfect).
    """
    if threshold is None:
        threshold = 1.0 / (1.0 + cost_ratio)
    y_hat = (y_prob >= threshold).astype(int)
    fn = float(np.sum((y_true == 1) & (y_hat == 0)))
    fp = float(np.sum((y_true == 0) & (y_hat == 1)))
    n_pos = max(float(np.sum(y_true == 1)), 1.0)
    return (cost_ratio * fn + fp) / (cost_ratio * n_pos)


def fit_platt_calibrator(raw_probs_cal: np.ndarray, y_cal: np.ndarray) -> LogisticRegression:
    eps = 1e-6
    lo_cal = logit(np.clip(raw_probs_cal, eps, 1.0 - eps)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs")
    cal.fit(lo_cal, y_cal)
    return cal


def apply_platt(cal: LogisticRegression, raw_probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    lo = logit(np.clip(raw_probs, eps, 1.0 - eps)).reshape(-1, 1)
    return cal.predict_proba(lo)[:, 1]


def cv_platt_on_cal(raw_probs_cal: np.ndarray, y_cal: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold Platt predictions on D_cal for unbiased validation ECE & NEMC selection."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_cal), dtype=float)
    for tr_idx, va_idx in skf.split(raw_probs_cal.reshape(-1, 1), y_cal):
        cal = fit_platt_calibrator(raw_probs_cal[tr_idx], y_cal[tr_idx])
        oof[va_idx] = apply_platt(cal, raw_probs_cal[va_idx])
    return oof


def build_model_with_weight(model_name: str, weight_pos: float, seed: int, use_focal: bool = False):
    if model_name == "Random Forest":
        cw = {0: 1.0, 1: float(weight_pos)} if weight_pos != 1.0 else None
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            class_weight=cw,
            n_jobs=-1,
            random_state=seed,
        )
    elif model_name == "XGBoost":
        kwargs = dict(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        if use_focal:
            kwargs["objective"] = xgb_focal_obj
            kwargs["base_score"] = 0.5
        else:
            kwargs["scale_pos_weight"] = float(weight_pos)
            kwargs["eval_metric"] = "logloss"
        return XGBClassifier(**kwargs)
    elif model_name == "LightGBM":
        kwargs = dict(
            n_estimators=150,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
        if use_focal:
            kwargs["objective"] = lgb_focal_obj
        else:
            kwargs["scale_pos_weight"] = float(weight_pos)
        return LGBMClassifier(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def predict_proba_safe(model, X_mat: np.ndarray, is_focal: bool = False) -> np.ndarray:
    if is_focal and isinstance(model, LGBMClassifier):
        # LightGBM with custom objective outputs raw margins in predict_proba / predict
        raw_margin = model.predict(X_mat, raw_score=True)
        return expit(raw_margin)
    if is_focal and isinstance(model, XGBClassifier):
        raw_margin = model.predict(X_mat, output_margin=True)
        return expit(raw_margin)
    return model.predict_proba(X_mat)[:, 1]


def fit_smotenc_then_encode(X_train_df: pd.DataFrame, y_train: np.ndarray, preprocessor: ColumnTransformer, seed: int):
    """
    Applies categorical-aware SMOTE-NC BEFORE one-hot encoding when categorical columns exist,
    preventing fractional values on binary one-hot indicators.
    Falls back to standard SMOTE on purely numeric datasets.
    """
    num_cols = X_train_df.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X_train_df.columns if c not in num_cols]

    if not cat_cols:
        X_tr_enc = preprocessor.transform(X_train_df)
        X_res, y_res = SMOTE(random_state=seed).fit_resample(X_tr_enc, y_train)
        return X_res, y_res, False

    df_imp = X_train_df.copy()
    for c in num_cols:
        med = df_imp[c].median()
        df_imp[c] = df_imp[c].fillna(med)
    for c in cat_cols:
        mode_val = df_imp[c].mode(dropna=True)
        fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "MISSING"
        df_imp[c] = df_imp[c].fillna(fill_val).astype(str)

    cat_indices = [df_imp.columns.get_loc(c) for c in cat_cols]
    smotenc = SMOTENC(categorical_features=cat_indices, random_state=seed)
    X_res_df, y_res = smotenc.fit_resample(df_imp, y_train)
    X_res_df = pd.DataFrame(X_res_df, columns=df_imp.columns)
    for c in num_cols:
        X_res_df[c] = pd.to_numeric(X_res_df[c])
    X_res_enc = preprocessor.transform(X_res_df)
    return X_res_enc, y_res, True


def compute_dual_masking(model, ref_model, X_train_mat: np.ndarray, X_test_mat: np.ndarray, y_test: np.ndarray,
                         shap_vec: np.ndarray, is_focal: bool = False):
    """Computes Dual Top-3 Feature Masking: Delta AUC_self and Delta AUC_ref."""
    top3_idx = np.argsort(shap_vec)[::-1][:3]
    col_means = np.mean(X_train_mat, axis=0)

    X_test_masked = X_test_mat.copy()
    for idx in top3_idx:
        X_test_masked[:, idx] = col_means[idx]

    p_self_full = predict_proba_safe(model, X_test_mat, is_focal=is_focal)
    p_self_mask = predict_proba_safe(model, X_test_masked, is_focal=is_focal)
    self_drop = float(roc_auc_score(y_test, p_self_full) - roc_auc_score(y_test, p_self_mask))

    p_ref_full = ref_model.predict_proba(X_test_mat)[:, 1]
    p_ref_mask = ref_model.predict_proba(X_test_masked)[:, 1]
    ref_drop = float(roc_auc_score(y_test, p_ref_full) - roc_auc_score(y_test, p_ref_mask))
    return self_drop, ref_drop


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    num_pipe = SklearnPipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = SklearnPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("num", num_pipe, numeric_features)]
    if categorical_features:
        transformers.append(("cat", cat_pipe, categorical_features))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def main():
    os.makedirs("research_paper/results", exist_ok=True)
    datasets = get_five_datasets("./data")
    models = ["Random Forest", "XGBoost", "LightGBM"]
    seeds = [1024, 42, 2024]

    # TCO Hyperparameters (fixed globally — never tuned on test set)
    ALPHA_GRID = [0.0, 0.25, 0.50, 0.75, 1.0]
    COST_RATIO_PRIMARY = 5.0
    TAU_OPT = 1.0 / (1.0 + COST_RATIO_PRIMARY)  # 0.1667 for r = 5
    EPS_CAL = 0.05       # Basel III / governance calibration ceiling on D_cal
    RHO_MIN = 0.90       # EU AI Act / auditability SHAP stability floor on D_cal
    LAMBDA_COST = 0.50   # Trade-off weight between AUC and NEMC on D_cal

    all_rows = []
    alpha_trace_rows = []

    print("================================================================================")
    print("RUNNING TCO (TRILEMMA-CONSTRAINED COST-SENSITIVE OPTIMIZATION) BENCHMARK")
    print("5 Credit Datasets x 3 Tree Ensembles x 3 Seeds x 9 Methods")
    print("================================================================================")

    for X_df, y_ser, ds_name in datasets:
        y_all = y_ser.values.astype(int)
        print(f"\n>>> Dataset: {ds_name} | N={len(y_all)}, Default Rate={y_all.mean()*100:.2f}%")

        for seed in seeds:
            X_tr_full, X_te_df, y_tr_full, y_te = train_test_split(
                X_df, y_all, test_size=0.30, stratify=y_all, random_state=seed
            )
            X_tr_df, X_cal_df, y_tr, y_cal = train_test_split(
                X_tr_full, y_tr_full, test_size=0.20, stratify=y_tr_full, random_state=seed
            )

            pre = build_preprocessor(X_tr_df)
            X_tr = pre.fit_transform(X_tr_df)
            X_cal = pre.transform(X_cal_df)
            X_te = pre.transform(X_te_df)

            neg_pos_ratio = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

            rng = np.random.RandomState(seed)
            cal_shap_idx = rng.choice(len(X_cal), size=min(120, len(X_cal)), replace=False)
            te_shap_idx = rng.choice(len(X_te), size=min(150, len(X_te)), replace=False)
            X_cal_shap = X_cal[cal_shap_idx]
            X_te_shap = X_te[te_shap_idx]

            # Precompute resampled training sets once per dataset-seed (timing tracked per sampler)
            t0 = time.perf_counter()
            X_smote, y_smote = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
            t_smote = time.perf_counter() - t0

            t0 = time.perf_counter()
            X_bsmote, y_bsmote = BorderlineSMOTE(random_state=seed).fit_resample(X_tr, y_tr)
            t_bsmote = time.perf_counter() - t0

            t0 = time.perf_counter()
            X_smotenc, y_smotenc, used_nc = fit_smotenc_then_encode(X_tr_df, y_tr, pre, seed)
            t_smotenc = time.perf_counter() - t0

            t0 = time.perf_counter()
            X_adasyn, y_adasyn = ADASYN(random_state=seed).fit_resample(X_tr, y_tr)
            t_adasyn = time.perf_counter() - t0

            for model_name in models:
                # 1. Fit alpha-grid models (reusing alpha=0 for Baseline & alpha=1 for Naive CS)
                alpha_models = {}
                alpha_cal_stats = []
                total_tco_time = 0.0

                base_shap_cal = None
                base_shap_te = None
                ref_model = None

                for alpha in ALPHA_GRID:
                    w_pos = neg_pos_ratio ** alpha
                    t0 = time.perf_counter()
                    mdl = build_model_with_weight(model_name, w_pos, seed, use_focal=False)
                    mdl.fit(X_tr, y_tr)
                    raw_cal = predict_proba_safe(mdl, X_cal)
                    oof_cal_platt = cv_platt_on_cal(raw_cal, y_cal, seed)
                    cal_platt = fit_platt_calibrator(raw_cal, y_cal)
                    shap_cal = extract_global_shap_vector(mdl, X_cal_shap)
                    elapsed = time.perf_counter() - t0
                    total_tco_time += elapsed

                    if alpha == 0.0:
                        base_shap_cal = shap_cal
                        ref_model = mdl
                        base_shap_te = extract_global_shap_vector(mdl, X_te_shap)

                    rho_cal = 1.0 if alpha == 0.0 else float(spearmanr(base_shap_cal, shap_cal).statistic)
                    ece_cal = compute_ece(y_cal, oof_cal_platt, n_bins=10)
                    auc_cal = float(roc_auc_score(y_cal, oof_cal_platt))
                    nemc_cal = compute_nemc(y_cal, oof_cal_platt, cost_ratio=COST_RATIO_PRIMARY, threshold=TAU_OPT)
                    utility_cal = auc_cal - LAMBDA_COST * nemc_cal

                    feasible = (ece_cal <= EPS_CAL) and (rho_cal >= RHO_MIN)
                    violation = max(0.0, ece_cal - EPS_CAL) + max(0.0, RHO_MIN - rho_cal)

                    alpha_models[alpha] = (mdl, cal_platt, elapsed)
                    alpha_cal_stats.append({
                        "Dataset": ds_name,
                        "Model": model_name,
                        "Seed": seed,
                        "Alpha": alpha,
                        "Weight_w1": w_pos,
                        "Cal_AUC": auc_cal,
                        "Cal_NEMC_r5": nemc_cal,
                        "Cal_ECE_10": ece_cal,
                        "Cal_SHAP_Rho": rho_cal,
                        "Cal_Utility": utility_cal,
                        "Feasible": feasible,
                        "Violation": violation,
                    })

                alpha_trace_rows.extend(alpha_cal_stats)

                # Select optimal alpha* strictly from D_cal under Trilemma Constraints
                feas_list = [c for c in alpha_cal_stats if c["Feasible"]]
                if feas_list:
                    best_cand = max(feas_list, key=lambda c: c["Cal_Utility"])
                else:
                    best_cand = min(alpha_cal_stats, key=lambda c: (c["Violation"], -c["Cal_Utility"]))
                best_alpha = best_cand["Alpha"]

                def evaluate_and_record(method_label, mdl, cal_platt, runtime_sec,
                                        eval_threshold, is_focal=False, selected_alpha=np.nan):
                    raw_te = predict_proba_safe(mdl, X_te, is_focal=is_focal)
                    platt_te = apply_platt(cal_platt, raw_te)

                    # For Baseline (tau=0.50), evaluate classification at raw tau=0.50;
                    # for all calibrated decision methods, evaluate at Bayes-optimal tau* on calibrated probabilities
                    prob_for_decision = raw_te if method_label == "Baseline (tau=0.50)" else platt_te
                    y_hat = (prob_for_decision >= eval_threshold).astype(int)

                    shap_te = base_shap_te if (method_label.startswith("Baseline") or selected_alpha == 0.0) else extract_global_shap_vector(mdl, X_te_shap)
                    rho_te = 1.0 if np.array_equal(shap_te, base_shap_te) else float(spearmanr(base_shap_te, shap_te).statistic)
                    cos_te = 1.0 if np.array_equal(shap_te, base_shap_te) else cosine_sim(base_shap_te, shap_te)
                    top5_base = set(np.argsort(base_shap_te)[::-1][:5])
                    top5_cur = set(np.argsort(shap_te)[::-1][:5])
                    top5_ov = len(top5_base.intersection(top5_cur)) / 5.0

                    # Dual Top-3 masking on primary seed (1024) for speed & exactness
                    if seed == 1024:
                        self_drop, ref_drop = compute_dual_masking(mdl, ref_model, X_tr, X_te, y_te, shap_te, is_focal=is_focal)
                    else:
                        self_drop, ref_drop = np.nan, np.nan

                    all_rows.append({
                        "Dataset": ds_name,
                        "Model": model_name,
                        "Seed": seed,
                        "Method": method_label,
                        "Selected_Alpha": selected_alpha,
                        "ROC_AUC": float(roc_auc_score(y_te, platt_te)),
                        "PR_AUC": float(average_precision_score(y_te, platt_te)),
                        "Macro_F1": float(f1_score(y_te, y_hat, average="macro", zero_division=0)),
                        "Minority_Recall": float(recall_score(y_te, y_hat, pos_label=1, zero_division=0)),
                        "NEMC_r3": compute_nemc(y_te, prob_for_decision, cost_ratio=3.0, threshold=0.50 if method_label == "Baseline (tau=0.50)" else 1.0 / 4.0),
                        "NEMC_r5": compute_nemc(y_te, prob_for_decision, cost_ratio=5.0, threshold=eval_threshold),
                        "NEMC_r10": compute_nemc(y_te, prob_for_decision, cost_ratio=10.0, threshold=0.50 if method_label == "Baseline (tau=0.50)" else 1.0 / 11.0),
                        "ECE_10_Raw": compute_ece(y_te, raw_te, n_bins=10),
                        "ECE_10_Platt": compute_ece(y_te, platt_te, n_bins=10),
                        "ACE_10_Platt": compute_ece_quantile(y_te, platt_te, n_bins=10),
                        "Brier_Platt": float(brier_score_loss(y_te, platt_te)),
                        "SHAP_Spearman_Rho": rho_te,
                        "SHAP_Cosine_Sim": cos_te,
                        "SHAP_Top5_Overlap": top5_ov,
                        "Self_AUC_Drop_Top3": self_drop,
                        "Ref_AUC_Drop_Top3": ref_drop,
                        "Runtime_Sec": float(runtime_sec),
                    })

                # Record Method 1 & 2: Baseline (tau=0.50) & Baseline + ThreshMove (vdG 2022)
                mdl_base, cal_base, rt_base = alpha_models[0.0]
                evaluate_and_record("Baseline (tau=0.50)", mdl_base, cal_base, rt_base, 0.50, selected_alpha=0.0)
                evaluate_and_record("Baseline + ThreshMove (vdG 2022)", mdl_base, cal_base, rt_base, TAU_OPT, selected_alpha=0.0)

                # Record Method 3–6: SMOTE, Borderline-SMOTE, SMOTE-NC, ADASYN
                resamp_specs = [
                    ("SMOTE", X_smote, y_smote, t_smote),
                    ("Borderline-SMOTE", X_bsmote, y_bsmote, t_bsmote),
                    ("SMOTE-NC", X_smotenc, y_smotenc, t_smotenc),
                    ("ADASYN", X_adasyn, y_adasyn, t_adasyn),
                ]
                for r_name, X_r, y_r, t_samp in resamp_specs:
                    t0 = time.perf_counter()
                    mdl_r = build_model_with_weight(model_name, 1.0, seed, use_focal=False)
                    mdl_r.fit(X_r, y_r)
                    raw_cal_r = predict_proba_safe(mdl_r, X_cal)
                    cal_r = fit_platt_calibrator(raw_cal_r, y_cal)
                    rt_r = t_samp + (time.perf_counter() - t0)
                    evaluate_and_record(r_name, mdl_r, cal_r, rt_r, TAU_OPT)

                # Record Method 7: Focal Loss (exact second-order Focal Loss for XGB/LGBM; focal-proxy sqrt weight for RF)
                t0 = time.perf_counter()
                is_focal_gbdt = model_name in ("XGBoost", "LightGBM")
                mdl_fl = build_model_with_weight(
                    model_name,
                    weight_pos=(neg_pos_ratio ** 0.5) if not is_focal_gbdt else 1.0,
                    seed=seed,
                    use_focal=is_focal_gbdt,
                )
                mdl_fl.fit(X_tr, y_tr)
                raw_cal_fl = predict_proba_safe(mdl_fl, X_cal, is_focal=is_focal_gbdt)
                cal_fl = fit_platt_calibrator(raw_cal_fl, y_cal)
                rt_fl = time.perf_counter() - t0
                evaluate_and_record("Focal Loss", mdl_fl, cal_fl, rt_fl, TAU_OPT, is_focal=is_focal_gbdt)

                # Record Method 8: Naive Cost-Sensitive (alpha=1.0)
                mdl_cs1, cal_cs1, rt_cs1 = alpha_models[1.0]
                evaluate_and_record("Naive Cost-Sensitive (alpha=1)", mdl_cs1, cal_cs1, rt_cs1, TAU_OPT, selected_alpha=1.0)

                # Record Method 9: TCO (Proposed)
                mdl_tco, cal_tco, _ = alpha_models[best_alpha]
                evaluate_and_record("TCO (Proposed)", mdl_tco, cal_tco, total_tco_time, TAU_OPT, selected_alpha=best_alpha)

            print(f"  Completed seed={seed}")

    df_res = pd.DataFrame(all_rows)
    df_alpha = pd.DataFrame(alpha_trace_rows)

    df_res.to_csv("research_paper/results/tco_5dataset_benchmark.csv", index=False)
    df_alpha.to_csv("research_paper/results/tco_alpha_pareto_trace.csv", index=False)

    print("\n================================================================================")
    print("SUMMARY ACROSS 5 DATASETS x 3 ENSEMBLES x 3 SEEDS (45 RUNS PER METHOD)")
    print("================================================================================")
    cols = ["ROC_AUC", "PR_AUC", "Macro_F1", "Minority_Recall", "NEMC_r5", "ECE_10_Raw", "ECE_10_Platt", "ACE_10_Platt", "SHAP_Spearman_Rho", "SHAP_Cosine_Sim", "Runtime_Sec"]
    summary = df_res.groupby("Method")[cols].mean().round(4)
    print(summary.to_string())

    print("\n=== TCO SELECTED ALPHA DISTRIBUTION ===")
    print(df_res[df_res["Method"] == "TCO (Proposed)"]["Selected_Alpha"].value_counts().sort_index().to_string())

    print("\n=== DUAL TOP-3 FEATURE MASKING (SEED 1024, K=15 BLOCKS) ===")
    mask_sum = df_res[df_res["Seed"] == 1024].groupby("Method")[["Self_AUC_Drop_Top3", "Ref_AUC_Drop_Top3"]].mean().round(4)
    print(mask_sum.to_string())

    # K=15 Seed-Averaged Block Wilcoxon Signed-Rank Tests: TCO vs. Key Competitors
    print("\n=== K=15 SEED-AVERAGED BLOCK WILCOXON TESTS (TCO vs. COMPETITORS) ===")
    blocks = df_res.groupby(["Dataset", "Model", "Method"])[
        ["ROC_AUC", "PR_AUC", "NEMC_r5", "ECE_10_Raw", "ECE_10_Platt", "SHAP_Spearman_Rho"]
    ].mean().reset_index()

    tco_b = blocks[blocks["Method"] == "TCO (Proposed)"].sort_values(["Dataset", "Model"])
    competitors = [
        "Baseline (tau=0.50)",
        "Baseline + ThreshMove (vdG 2022)",
        "SMOTE",
        "Borderline-SMOTE",
        "SMOTE-NC",
        "ADASYN",
        "Focal Loss",
        "Naive Cost-Sensitive (alpha=1)",
    ]
    for comp in competitors:
        c_b = blocks[blocks["Method"] == comp].sort_values(["Dataset", "Model"])
        print(f"\n  TCO vs. {comp}:")
        for m in ["ROC_AUC", "PR_AUC", "NEMC_r5", "ECE_10_Platt", "SHAP_Spearman_Rho"]:
            diff = tco_b[m].values - c_b[m].values
            if np.allclose(diff, 0.0):
                pv = 1.0
            else:
                pv = float(wilcoxon(diff).pvalue)
            wins = int((diff > 1e-6).sum()) if m not in ("NEMC_r5", "ECE_10_Platt") else int((diff < -1e-6).sum())
            print(f"    {m:18s}: diff={diff.mean():+.4f} | TCO wins={wins}/15 | raw_p={pv:.4f}")


if __name__ == "__main__":
    main()
