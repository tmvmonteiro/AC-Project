import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from common import RANDOM_STATE, compute_paired_significance, export_artifacts
from task2.features import COACH_CANDIDATE_FEATURES, TARGET_COACH
from task2.train import apply_resampling, compute_classification_metrics, get_coach_classifier_suite

COACH_BASELINE_NAME = "BaseRateBaseline (Reference)"


def compute_coach_statistical_tests(season_df, baseline_name=COACH_BASELINE_NAME):
    sig = compute_paired_significance(
        season_df,
        baseline_name=baseline_name,
        metric_col="pr_auc",
        higher_is_better=True,
        extra_cols={"roc_auc": "none"},
    )
    if sig.empty:
        return sig
    sig = sig.rename(columns={"metric_gain": "pr_auc_gain"})
    cols = [
        "algorithm", "n_seasons", "mean_pr_auc", "baseline_pr_auc", "pr_auc_gain",
        "mean_roc_auc", "wilcoxon_p_value", "t_p_value", "statistically_significant_005",
    ]
    return sig[cols]


def compute_coach_ablation_study(coach_df, selected_features, resampling_method="RandomUndersampling", first_test_year=2000):
    test_years = [y for y in sorted(coach_df["year"].unique()) if y >= first_test_year]
    stages = [
        ("Step 0: BaseRate Baseline", [], "None", "BaseRate", "Historical prior firing probability only"),
        ("Step 1: Naive LogReg (All 11, No Balance)", list(COACH_CANDIDATE_FEATURES), "None", "LogReg", "Majority collapse without resampling"),
        ("Step 2: + Imbalanced Resampling (All 11)", list(COACH_CANDIDATE_FEATURES), resampling_method, "LogReg", "Resampling restores minority class recall"),
        ("Step 3: + Filter & Wrapper Selection", list(selected_features), resampling_method, "LogReg", "Drops noisy lags and stabilizes linear boundary"),
        ("Step 4: + Non-Linear GradientBoosting", list(selected_features), resampling_method, "GB", "Captures non-linear interaction triggers"),
    ]

    rows = []
    prev_pr = None
    for stage_name, feats, res_m, m_type, rationale in stages:
        y_all, p_all = [], []
        for ty in test_years:
            tr, te = coach_df[coach_df["year"] < ty], coach_df[coach_df["year"] == ty]
            y_tr, y_te = tr[TARGET_COACH].to_numpy(), te[TARGET_COACH].to_numpy()
            if m_type == "BaseRate":
                probs = np.full(len(y_te), float(np.mean(y_tr)))
            else:
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(tr[feats]))
                X_te = sc.transform(imp.transform(te[feats]))
                X_fit, y_fit = apply_resampling(X_tr, y_tr, res_m)
                cw = "balanced" if res_m == "ClassWeight" else None
                clf = (
                    LogisticRegression(C=0.1, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)
                    if m_type == "LogReg"
                    else GradientBoostingClassifier(n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE)
                )
                clf.fit(X_fit, y_fit)
                probs = clf.predict_proba(X_te)[:, 1]
            y_all.extend(y_te.tolist())
            p_all.extend(probs.tolist())

        m = compute_classification_metrics(y_all, p_all, threshold=0.5)
        rows.append({
            "ablation_stage": stage_name,
            "n_features": len(feats),
            "threshold_used": 0.5,
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "pr_auc_step_gain": 0.0 if prev_pr is None else m["pr_auc"] - prev_pr,
            "f1": m["f1"],
            "g_mean": m["g_mean"],
            "balanced_acc": m["balanced_acc"],
            "domain_rationale": rationale,
        })
        prev_pr = m["pr_auc"]
    return pd.DataFrame(rows)


def compute_coach_importance_and_whitebox(coach_df, feature_list, resampling_method="RandomUndersampling"):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_raw = imp.fit_transform(coach_df[feature_list])
    X_scaled = sc.fit_transform(X_raw)
    y = coach_df[TARGET_COACH].to_numpy()
    X_fit, y_fit = apply_resampling(X_scaled, y, resampling_method)

    cw = "balanced" if resampling_method == "ClassWeight" else None
    lr = LogisticRegression(C=0.1, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE).fit(X_fit, y_fit)
    rf = RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_leaf=10, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1).fit(X_fit, y_fit)
    gb = GradientBoostingClassifier(n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=RANDOM_STATE).fit(X_fit, y_fit)
    perm = permutation_importance(gb, X_scaled, y, scoring="average_precision", n_repeats=15, random_state=RANDOM_STATE)

    coefs = lr.coef_[0]
    imp_df = pd.DataFrame({
        "feature": feature_list,
        "logreg_standardized_coef": coefs,
        "abs_logreg_importance": np.abs(coefs),
        "gb_importance": gb.feature_importances_,
        "perm_pr_auc_drop": perm.importances_mean,
        "rf_importance": rf.feature_importances_,
        "domain_direction": np.where(coefs >= 0, "Higher -> Higher Firing Risk", "Higher -> Coach Retained"),
    }).sort_values("perm_pr_auc_drop", ascending=False).reset_index(drop=True)

    X_raw_fit, y_raw_fit = apply_resampling(X_raw, y, resampling_method)
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight=cw, random_state=RANDOM_STATE).fit(X_raw_fit, y_raw_fit)

    rules_txt = (
        "=== WHITE-BOX DECISION TREE RULES (COACH CHANGE, Depth=3) ===\n"
        + export_text(dt, feature_names=feature_list, decimals=4)
        + "\n=== WHITE-BOX LOGISTIC REGRESSION (Standardized Log-Odds) ===\n"
        + f"Intercept: {lr.intercept_[0]:+.4f}\n"
        + "\n".join(f"  {r['feature']:25s}: {r['logreg_standardized_coef']:+.5f}" for _, r in imp_df.iterrows())
        + "\n"
    )
    return {"importance_df": imp_df, "rules_text": rules_txt}


def _explain_coach_miss(row, actual):
    pts_lag1 = row.get("PtsPct_Lag1", np.nan)
    gd_lag1 = row.get("GoalDiffPerGame_Lag1", np.nan)
    pts_curr = row.get("PtsPct", np.nan)

    if actual == 1:
        if pd.notna(pts_lag1) and float(pts_lag1) >= 0.56:
            return "Surprise contention collapse: strong prior year raised expectations."
        return "In-season injury shock or locker-room rift triggered unexpected mid-year change."
    if pd.notna(pts_curr) and pd.notna(pts_lag1) and float(pts_curr) > float(pts_lag1) + 0.05:
        return "Fast early-season rebound saved coach from pre-season hot seat."
    if pd.notna(gd_lag1) and float(gd_lag1) < -0.25:
        return "Rebuild / tanking patience: front office tolerated weak roster performance."
    return "Hot-seat coach stabilized early results above firing threshold."


def compute_coach_error_analysis(predictions_df, coach_df, best_algorithm="GradientBoosting", threshold=0.50):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    if sub.empty:
        sub = predictions_df[predictions_df["algorithm"] != "BaseRateBaseline"].copy()

    ctx_cols = [c for c in ["year", "tmID", "PtsPct_Lag1", "GoalDiffPerGame_Lag1", "PtsPct_Trend", "Made_Playoffs_Lag1", "PtsPct"] if c in coach_df.columns]
    sub = sub.merge(coach_df[ctx_cols], on=["year", "tmID"], how="left")
    sub["abs_error"] = np.abs(sub["actual_change"] - sub["predicted_prob"])
    sub["pred_label"] = (sub["predicted_prob"] >= threshold).astype(int)

    sub["outcome_type"] = np.where(
        (sub["actual_change"] == 1) & (sub["pred_label"] == 1), "True Positive (Caught Firing)",
        np.where((sub["actual_change"] == 1) & (sub["pred_label"] == 0), "False Negative (Missed Surprise Firing)",
                 np.where((sub["actual_change"] == 0) & (sub["pred_label"] == 1), "False Positive (Hot Seat Survived)", "True Negative (Stable Retained)")),
    )
    sub["sports_analytics_explanation"] = [_explain_coach_miss(r, int(r["actual_change"])) for _, r in sub.iterrows()]

    misses = sub[sub["actual_change"] != sub["pred_label"]].sort_values("abs_error", ascending=False).head(10)
    keep_cols = [c for c in ["year", "tmID", "actual_change", "predicted_prob", "abs_error", "PtsPct_Lag1", "GoalDiffPerGame_Lag1", "outcome_type", "sports_analytics_explanation"] if c in misses.columns]
    return misses[keep_cols].reset_index(drop=True)


def _assign_risk_tier(probs, threshold):
    return np.where(probs >= threshold + 0.08, "High Risk", np.where(probs >= threshold - 0.05, "Elevated Watch", "Low Risk"))


def compute_coach_risk_calibration(predictions_df, best_algorithm="GradientBoosting", threshold=0.50):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    if sub.empty:
        return pd.DataFrame()

    overall_rate = float(sub["actual_change"].mean())
    sub["risk_tier"] = _assign_risk_tier(sub["predicted_prob"].to_numpy(), threshold)
    rows = []
    for t_name in ["Low Risk", "Elevated Watch", "High Risk"]:
        grp = sub[sub["risk_tier"] == t_name]
        if grp.empty:
            continue
        act_rate = float(grp["actual_change"].mean())
        rows.append({
            "risk_tier": t_name,
            "n_team_seasons": int(len(grp)),
            "actual_firings": int(grp["actual_change"].sum()),
            "mean_pred_prob": float(grp["predicted_prob"].mean()),
            "actual_firing_rate": act_rate,
            "baseline_rate": overall_rate,
            "lift_vs_base_rate": float(act_rate / overall_rate) if overall_rate > 0 else 1.0,
        })
    return pd.DataFrame(rows)


def generate_2010_coach_predictions(coach_df, best_features, results_dir, model_name="GradientBoosting", resampling_method="RandomUndersampling", threshold=0.50):
    train_df = coach_df[coach_df["year"] <= 2009].copy()
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    X_fit, y_fit = apply_resampling(sc.fit_transform(imp.fit_transform(train_df[best_features])), train_df[TARGET_COACH].to_numpy(), resampling_method)

    suite = get_coach_classifier_suite(use_balanced=(resampling_method == "ClassWeight"))
    clf = clone(suite.get(model_name, suite["LogisticRegression"])).fit(X_fit, y_fit)

    teams_2009 = train_df[train_df["year"] == 2009].copy()
    pts_09 = teams_2009["PtsPct"].astype(float)
    pts_08 = teams_2009["PtsPct_Lag1"].fillna(pts_09).astype(float)
    df_2010 = pd.DataFrame({
        "year": 2010,
        "tmID": teams_2009["tmID"].values,
        "franchID": teams_2009["franchID"].values,
        "PtsPct_Lag1": pts_09.values,
        "GoalDiffPerGame_Lag1": teams_2009["GoalDiffPerGame"].values,
        "GA_PerGame_Lag1": teams_2009["GA_PerGame"].values,
        "Made_Playoffs_Lag1": teams_2009["Made_Playoffs"].values,
        "Post_G_Lag1": teams_2009["Post_G"].values,
        "Tenure_Lag1": teams_2009["Tenure"].values,
        "Career_Seasons_Lag1": teams_2009["Career_Seasons"].values,
        "In_Season_Change_Lag1": teams_2009[TARGET_COACH].astype(float).values,
        "Coach_Awards_Prior": teams_2009["Coach_Awards_Prior"].values,
        "PtsPct_Trend": (pts_09 - pts_08).values,
        "PDO_Lag1": teams_2009["PDO"].values,
    })

    probs = clf.predict_proba(sc.transform(imp.transform(df_2010[best_features])))[:, 1]
    df_2010["predicted_change_prob"] = probs
    df_2010["predicted_change"] = (probs >= threshold).astype(int)
    df_2010["risk_tier"] = _assign_risk_tier(probs, threshold)
    df_2010 = df_2010.sort_values("predicted_change_prob", ascending=False).reset_index(drop=True)

    out_cols = ["tmID", "franchID", "predicted_change_prob", "predicted_change", "risk_tier", "PtsPct_Lag1", "Post_G_Lag1"]
    export_artifacts(results_dir, {"predictions_2010_coach_change.csv": df_2010[out_cols]})
    return df_2010


def export_coach_reports(feature_info, resampling_df, bench_results, tuning_info, sig_df, importance_info, error_df, ablation_df, window_df, risk_cal_df, results_dir, verbose=True):
    artifacts = {
        "coach_feature_filter.csv": feature_info["filter_table"],
        "coach_feature_wrapper.csv": feature_info["wrapper_table"],
        "coach_resampling_comparison.csv": resampling_df,
        "coach_algorithm_comparison.csv": bench_results["summary"],
        "coach_season_by_season.csv": bench_results["season_by_season"],
        "coach_oof_predictions.csv": bench_results["predictions"],
        "coach_threshold_tuning.csv": tuning_info["threshold_df"],
        "coach_hyperparameter_tuning.csv": tuning_info["param_df"],
        "coach_statistical_significance.csv": sig_df,
        "coach_feature_importance.csv": importance_info["importance_df"],
        "coach_whitebox_rules.txt": importance_info["rules_text"],
        "coach_error_analysis.csv": error_df,
        "coach_ablation_study.csv": ablation_df,
        "coach_time_windows.csv": window_df,
        "coach_risk_calibration.csv": risk_cal_df,
    }
    if not bench_results["best_hyperparams"].empty:
        artifacts["coach_best_hyperparameters.csv"] = bench_results["best_hyperparams"]
    export_artifacts(results_dir, artifacts)
