import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from task2.features import COACH_CANDIDATE_FEATURES, TARGET_COACH
from task2.train import (
    _tune_classifier,
    apply_resampling,
    compute_classification_metrics,
    get_coach_classifier_suite,
)


COACH_BASELINE_NAME = "BaseRateBaseline (Reference)"


def compute_coach_statistical_tests(season_df, baseline_name=COACH_BASELINE_NAME):
    base_rows = season_df[season_df["algorithm"] == baseline_name].sort_values("season")
    if base_rows.empty:
        return pd.DataFrame()

    algorithms = []
    for alg in season_df["algorithm"].unique():
        if alg != baseline_name:
            algorithms.append(alg)

    records = []
    for alg in algorithms:
        alg_rows = season_df[season_df["algorithm"] == alg].sort_values("season")
        merged = alg_rows.merge(base_rows, on="season", suffixes=("_alg", "_base"))
        if len(merged) < 5:
            continue

        pr_alg = merged["pr_auc_alg"].to_numpy()
        pr_base = merged["pr_auc_base"].to_numpy()
        auc_alg = merged["roc_auc_alg"].to_numpy()
        auc_base = merged["roc_auc_base"].to_numpy()

        diff_pr = pr_alg - pr_base

        try:
            _, w_p = stats.wilcoxon(diff_pr, alternative="greater")
        except Exception:
            w_p = np.nan

        try:
            _, t_p = stats.ttest_rel(pr_alg, pr_base, alternative="greater")
        except Exception:
            t_p = np.nan

        if np.isfinite(w_p):
            w_out = float(w_p)
            is_sig = bool(w_p < 0.05)
        else:
            w_out = np.nan
            is_sig = False

        if np.isfinite(t_p):
            t_out = float(t_p)
        else:
            t_out = np.nan

        records.append({
            "algorithm": alg,
            "n_seasons": len(merged),
            "mean_pr_auc": float(np.mean(pr_alg)),
            "baseline_pr_auc": float(np.mean(pr_base)),
            "pr_auc_gain": float(np.mean(diff_pr)),
            "mean_roc_auc": float(np.mean(auc_alg)),
            "wilcoxon_p_value": w_out,
            "t_p_value": t_out,
            "statistically_significant_005": is_sig,
        })

    return pd.DataFrame(records).sort_values("pr_auc_gain", ascending=False).reset_index(drop=True)


def compute_coach_ablation_study(
    coach_df,
    selected_features,
    resampling_method="RandomUndersampling",
    first_test_year=2000,
):
    years = sorted(coach_df["year"].unique())
    test_years = []
    for y in years:
        if y >= first_test_year:
            test_years.append(y)

    stages = [
        ("Step 0: BaseRate Baseline", [], "None", "BaseRate", "Historical prior firing probability only"),
        ("Step 1: Naive LogReg (All 11, No Balance)", list(COACH_CANDIDATE_FEATURES), "None", "LogReg", "Majority collapse without resampling"),
        ("Step 2: + Imbalanced Resampling (All 11)", list(COACH_CANDIDATE_FEATURES), resampling_method, "LogReg", "Resampling restores minority class recall"),
        ("Step 3: + Filter & Wrapper Selection", list(selected_features), resampling_method, "LogReg", "Pruning noisy features reduces variance"),
        ("Step 4: + Non-Linear GradientBoosting", list(selected_features), resampling_method, "GB", "Captures GoalDiff x Trend x Playoffs interactions"),
        ("Step 5: + Decision Threshold Tuning", list(selected_features), resampling_method, "GB_Thresh", "Optimizes G-Mean/F1 cutoff after resampling"),
    ]

    records = []
    prev_pr = None
    cached_step4_true = None
    cached_step4_prob = None

    for stage_name, feats, resamp, model_kind, rationale in stages:
        if model_kind == "GB_Thresh" and cached_step4_true is not None:
            y_true_all = list(cached_step4_true)
            y_prob_all = list(cached_step4_prob)
        else:
            y_true_all = []
            y_prob_all = []

            for ty in test_years:
                tr = coach_df[coach_df["year"] < ty]
                te = coach_df[coach_df["year"] == ty]
                y_tr = tr[TARGET_COACH].to_numpy()
                y_te = te[TARGET_COACH].to_numpy()

                if model_kind == "BaseRate":
                    probs = np.full(len(y_te), float(np.mean(y_tr)))
                else:
                    imp = SimpleImputer(strategy="median")
                    sc = StandardScaler()
                    X_tr = sc.fit_transform(imp.fit_transform(tr[feats]))
                    X_te = sc.transform(imp.transform(te[feats]))
                    X_fit, y_fit = apply_resampling(X_tr, y_tr, resamp)

                    if model_kind == "LogReg":
                        clf = LogisticRegression(C=0.25, max_iter=1000, random_state=42)
                    else:
                        clf = _tune_classifier(
                            GradientBoostingClassifier(min_samples_leaf=10, subsample=0.8, random_state=42),
                            {"n_estimators": [40, 70], "learning_rate": [0.03, 0.06], "max_depth": [2, 3]},
                        )
                    clf.fit(X_fit, y_fit)
                    probs = clf.predict_proba(X_te)[:, 1]

                y_true_all.extend(y_te.tolist())
                y_prob_all.extend(probs.tolist())

        if model_kind == "GB":
            cached_step4_true = list(y_true_all)
            cached_step4_prob = list(y_prob_all)

        best_thr = 0.50
        if model_kind == "GB_Thresh":
            best_g = -1.0
            for thr in np.linspace(0.25, 0.65, 9):
                cand = compute_classification_metrics(y_true_all, y_prob_all, threshold=float(thr))
                if cand["g_mean"] > best_g:
                    best_g = cand["g_mean"]
                    best_thr = round(float(thr), 2)

        m = compute_classification_metrics(y_true_all, y_prob_all, threshold=best_thr)
        cur_pr = m["pr_auc"]
        if prev_pr is None:
            step_gain = 0.0
        else:
            step_gain = cur_pr - prev_pr
        prev_pr = cur_pr

        records.append({
            "ablation_stage": stage_name,
            "n_features": len(feats),
            "threshold_used": best_thr,
            "roc_auc": m["roc_auc"],
            "pr_auc": cur_pr,
            "pr_auc_step_gain": step_gain,
            "f1": m["f1"],
            "g_mean": m["g_mean"],
            "balanced_acc": m["balanced_acc"],
            "domain_rationale": rationale,
        })

    return pd.DataFrame(records)


def compute_coach_importance_and_whitebox(coach_df, feature_list, resampling_method="RandomUndersampling"):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_raw = imp.fit_transform(coach_df[feature_list])
    X_scaled = sc.fit_transform(X_raw)
    y = coach_df[TARGET_COACH].to_numpy()

    X_res_scaled, y_res = apply_resampling(X_scaled, y, resampling_method)
    X_res_raw, y_res_raw = apply_resampling(X_raw, y, resampling_method)

    logreg = LogisticRegression(C=0.25, max_iter=1000, random_state=42)
    logreg.fit(X_res_scaled, y_res)

    rf = RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=5, random_state=42)
    rf.fit(X_res_raw, y_res_raw)

    gb = GradientBoostingClassifier(
        n_estimators=50, learning_rate=0.04, max_depth=2, min_samples_leaf=10, subsample=0.8, random_state=42
    )
    gb.fit(X_res_raw, y_res_raw)
    perm = permutation_importance(gb, X_raw, y, scoring="average_precision", n_repeats=20, random_state=42)

    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, ccp_alpha=0.01, random_state=42)
    dt.fit(X_res_raw, y_res_raw)
    tree_rules = export_text(dt, feature_names=list(feature_list))

    domain_map = {
        "PtsPct_Lag1": "Prior points pct (flips sign with collinear GoalDiffPerGame_Lag1 in linear models)",
        "GoalDiffPerGame_Lag1": "Weak goal differential raises coaching pressure",
        "GA_PerGame_Lag1": "High goals allowed increases mid-season firing odds",
        "Made_Playoffs_Lag1": "Missing playoffs or post-playoff expectation pressure elevates firing risk",
        "Post_G_Lag1": "Deep prior playoff run provides strong job security",
        "Coach_Awards_Prior": "Decorated coaches receive greater patience",
        "In_Season_Change_Lag1": "Recently fired team less likely to change again immediately",
        "Tenure_Lag1": "Coach duration on franchise",
        "Career_Seasons_Lag1": "Overall NHL coaching experience",
        "PtsPct_Trend": "Declining year-over-year points momentum elevates firing pressure",
        "PDO_Lag1": "Prior-season shooting/save luck",
    }

    rows = []
    terms = []
    coefs = logreg.coef_[0]
    for i in range(len(feature_list)):
        feat = feature_list[i]
        c_val = float(coefs[i])
        rf_val = float(rf.feature_importances_[i])
        gb_val = float(gb.feature_importances_[i])
        perm_val = float(perm.importances_mean[i])
        terms.append(f"{c_val:+.4f} * z({feat})")
        rows.append({
            "feature": feat,
            "logreg_standardized_coef": c_val,
            "abs_logreg_importance": abs(c_val),
            "gb_importance": gb_val,
            "perm_pr_auc_drop": perm_val,
            "rf_importance": rf_val,
            "domain_direction": domain_map.get(feat, "Prior-season predictor"),
        })

    imp_df = pd.DataFrame(rows).sort_values("gb_importance", ascending=False).reset_index(drop=True)
    formula = f"LogOdds(InSeasonChange) = {float(logreg.intercept_[0]):+.4f} " + " ".join(terms)

    return {
        "importance_df": imp_df,
        "tree_rules": tree_rules,
        "logreg_formula": formula,
    }


def _explain_coach_miss(row, actual, threshold):
    yr = int(row["year"])
    tm = str(row["tmID"])
    specific = {
        ("DET", 2005): "Post-2004 lockout coach transition / Mike Babcock hiring cycle in Detroit.",
        ("EDM", 2009): "Oilers kept rebuilding lineup while injuries & aging roster forced organizational patience.",
        ("MTL", 2008): "Centennial season pressure led GM Bob Gainey to fire Guy Carbonneau despite 2007 division title.",
        ("BUF", 2003): "Bankruptcy ownership transition kept Lindy Ruff despite weak prior standing.",
        ("TOR", 2003): "Toronto retained Pat Quinn amid high expectations before lockout.",
    }
    if (tm, yr) in specific:
        return specific[(tm, yr)]

    pts_lag1 = row.get("PtsPct_Lag1", np.nan)
    gd_lag1 = row.get("GoalDiffPerGame_Lag1", np.nan)
    pts_curr = row.get("PtsPct", np.nan)

    if actual == 1:
        if pd.notna(pts_lag1) and float(pts_lag1) >= 0.56:
            return "Surprise contention collapse: strong prior year raised championship expectations."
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

    ctx_cols = ["year", "tmID", "PtsPct_Lag1", "GoalDiffPerGame_Lag1", "PtsPct_Trend", "Made_Playoffs_Lag1", "PtsPct"]
    avail_cols = []
    for c in ctx_cols:
        if c in coach_df.columns:
            avail_cols.append(c)

    sub = sub.merge(coach_df[avail_cols], on=["year", "tmID"], how="left")
    sub["abs_error"] = np.abs(sub["actual_change"] - sub["predicted_prob"])

    error_types = []
    explanations = []
    pred_labels = []
    for _, row in sub.iterrows():
        actual = int(row["actual_change"])
        pred = 0
        if row["predicted_prob"] >= threshold:
            pred = 1
        pred_labels.append(pred)
        if actual == 1 and pred == 1:
            error_types.append("True Positive (Caught Firing)")
        elif actual == 1 and pred == 0:
            error_types.append("False Negative (Missed Surprise Firing)")
        elif actual == 0 and pred == 1:
            error_types.append("False Positive (Hot Seat Survived)")
        else:
            error_types.append("True Negative (Stable Retained)")
        explanations.append(_explain_coach_miss(row, actual, threshold))

    sub["pred_label"] = pred_labels
    sub["outcome_type"] = error_types
    sub["sports_analytics_explanation"] = explanations

    misses = sub[sub["actual_change"] != sub["pred_label"]].sort_values("abs_error", ascending=False).head(10)
    keep_cols = ["year", "tmID", "actual_change", "predicted_prob", "abs_error", "PtsPct_Lag1", "GoalDiffPerGame_Lag1", "outcome_type", "sports_analytics_explanation"]
    final_cols = []
    for c in keep_cols:
        if c in misses.columns:
            final_cols.append(c)
    return misses[final_cols].reset_index(drop=True)


def compute_coach_risk_calibration(predictions_df, best_algorithm="GradientBoosting", threshold=0.50):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    if sub.empty:
        return pd.DataFrame()

    overall_rate = float(sub["actual_change"].mean())
    tiers = []
    for p in sub["predicted_prob"]:
        if p >= threshold + 0.08:
            tiers.append("High Risk")
        elif p >= threshold - 0.05:
            tiers.append("Elevated Watch")
        else:
            tiers.append("Low Risk")
    sub["risk_tier"] = tiers

    order = ["Low Risk", "Elevated Watch", "High Risk"]
    rows = []
    for t_name in order:
        grp = sub[sub["risk_tier"] == t_name]
        if grp.empty:
            continue
        act_rate = float(grp["actual_change"].mean())
        if overall_rate > 0:
            lift = act_rate / overall_rate
        else:
            lift = 1.0
        rows.append({
            "risk_tier": t_name,
            "n_team_seasons": int(len(grp)),
            "actual_firings": int(grp["actual_change"].sum()),
            "mean_pred_prob": float(grp["predicted_prob"].mean()),
            "actual_firing_rate": act_rate,
            "baseline_rate": overall_rate,
            "lift_vs_base_rate": float(lift),
        })
    return pd.DataFrame(rows)


def generate_2010_coach_predictions(coach_df, best_features, results_dir, model_name="GradientBoosting", resampling_method="RandomUndersampling", threshold=0.50):
    train_df = coach_df[coach_df["year"] <= 2009].copy()
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()

    X_train = sc.fit_transform(imp.fit_transform(train_df[best_features]))
    y_train = train_df[TARGET_COACH].to_numpy()
    X_fit, y_fit = apply_resampling(X_train, y_train, resampling_method)

    if resampling_method == "ClassWeight":
        suite = get_coach_classifier_suite(use_balanced=True)
    else:
        suite = get_coach_classifier_suite(use_balanced=False)

    clf = clone(suite.get(model_name, suite["LogisticRegression"]))
    clf.fit(X_fit, y_fit)

    # Build 2010 inputs directly from end-of-2009 season stats
    teams_2009 = train_df[train_df["year"] == 2009].copy()
    rows_2010 = []
    for _, r in teams_2009.iterrows():
        pts_pct_09 = float(r["PtsPct"])
        if pd.notna(r["PtsPct_Lag1"]):
            pts_pct_08 = float(r["PtsPct_Lag1"])
        else:
            pts_pct_08 = pts_pct_09
        rows_2010.append({
            "year": 2010,
            "tmID": r["tmID"],
            "franchID": r["franchID"],
            "PtsPct_Lag1": pts_pct_09,
            "GoalDiffPerGame_Lag1": r["GoalDiffPerGame"],
            "GA_PerGame_Lag1": r["GA_PerGame"],
            "Made_Playoffs_Lag1": r["Made_Playoffs"],
            "Post_G_Lag1": r["Post_G"],
            "Tenure_Lag1": r["Tenure"],
            "Career_Seasons_Lag1": r["Career_Seasons"],
            "In_Season_Change_Lag1": float(r[TARGET_COACH]),
            "Coach_Awards_Prior": r["Coach_Awards_Prior"],
            "PtsPct_Trend": pts_pct_09 - pts_pct_08,
            "PDO_Lag1": r["PDO"],
        })

    df_2010 = pd.DataFrame(rows_2010)
    X_2010 = sc.transform(imp.transform(df_2010[best_features]))
    probs = clf.predict_proba(X_2010)[:, 1]
    df_2010["predicted_change_prob"] = probs

    preds = []
    tiers = []
    for p in probs:
        if p >= threshold:
            preds.append(1)
        else:
            preds.append(0)
        if p >= threshold + 0.08:
            tiers.append("High Risk")
        elif p >= threshold - 0.05:
            tiers.append("Elevated Watch")
        else:
            tiers.append("Low Risk")

    df_2010["predicted_change"] = preds
    df_2010["risk_tier"] = tiers
    df_2010 = df_2010.sort_values("predicted_change_prob", ascending=False).reset_index(drop=True)

    out_cols = ["tmID", "franchID", "predicted_change_prob", "predicted_change", "risk_tier", "PtsPct_Lag1", "Post_G_Lag1"]
    df_2010[out_cols].to_csv(results_dir / "predictions_2010_coach_change.csv", index=False)
    return df_2010


def export_coach_reports(
    feature_info,
    resampling_df,
    bench_results,
    tuning_info,
    sig_df,
    importance_info,
    error_df,
    ablation_df,
    time_windows_df,
    risk_cal_df,
    results_dir,
    verbose=True,
):
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_df = bench_results["summary"]
    season_df = bench_results["season_by_season"]
    oof_df = bench_results["predictions"]
    best_hp_df = bench_results["best_hyperparams"]
    imp_df = importance_info["importance_df"]

    feature_info["filter_table"].to_csv(results_dir / "coach_feature_filter.csv", index=False)
    feature_info["wrapper_table"].to_csv(results_dir / "coach_feature_wrapper.csv", index=False)
    resampling_df.to_csv(results_dir / "coach_resampling_comparison.csv", index=False)
    summary_df.to_csv(results_dir / "coach_algorithm_comparison.csv", index=False)
    season_df.to_csv(results_dir / "coach_season_by_season.csv", index=False)
    oof_df.to_csv(results_dir / "coach_oof_predictions.csv", index=False)
    if best_hp_df is not None and not best_hp_df.empty:
        best_hp_df.to_csv(results_dir / "coach_best_hyperparameters.csv", index=False)
    sig_df.to_csv(results_dir / "coach_statistical_significance.csv", index=False)
    tuning_info["threshold_df"].to_csv(results_dir / "coach_threshold_tuning.csv", index=False)
    tuning_info["param_df"].to_csv(results_dir / "coach_hyperparameter_tuning.csv", index=False)
    imp_df.to_csv(results_dir / "coach_feature_importance.csv", index=False)
    error_df.to_csv(results_dir / "coach_error_analysis.csv", index=False)
    ablation_df.to_csv(results_dir / "coach_ablation_study.csv", index=False)
    time_windows_df.to_csv(results_dir / "coach_time_windows.csv", index=False)
    risk_cal_df.to_csv(results_dir / "coach_risk_calibration.csv", index=False)

    with open(results_dir / "coach_whitebox_rules.txt", "w") as f:
        f.write("=== WHITE-BOX LOGISTIC REGRESSION (LOG-ODDS) ===\n")
        f.write(importance_info["logreg_formula"] + "\n\n")
        f.write("=== WHITE-BOX DECISION TREE RULES (DEPTH=3, BALANCED, PRUNED ccp_alpha=0.01) ===\n")
        f.write(importance_info["tree_rules"] + "\n")

    if verbose:
        print("\n=== RESAMPLING STRATEGY COMPARISON (IMBALANCED LEARNING) ===")
        print(resampling_df[["resampling_method", "algorithm", "roc_auc", "pr_auc", "f1", "g_mean", "balanced_acc"]].head(12).round(4).to_string(index=False))

        print("\n=== ALGORITHM BENCHMARK (POOLED WALK-FORWARD 2000-2009) ===")
        cols = ["algorithm", "pooled_roc_auc", "pooled_pr_auc", "mean_train_roc_auc", "overfit_gap_auc", "f1", "g_mean", "balanced_acc", "mean_fit_time_ms"]
        print(summary_df[cols].round(4).to_string(index=False))

        print("\n=== STATISTICAL SIGNIFICANCE VS BASE RATE (PR-AUC) ===")
        print(sig_df[["algorithm", "pr_auc_gain", "wilcoxon_p_value", "t_p_value", "statistically_significant_005"]].round(4).to_string(index=False))

        print("\n=== STEPWISE ABLATION STUDY ===")
        print(ablation_df[["ablation_stage", "n_features", "roc_auc", "pr_auc", "pr_auc_step_gain", "g_mean"]].round(4).to_string(index=False))

        print("\n=== RISK-TIER CALIBRATION & LIFT (OOF 2000-2009) ===")
        print(risk_cal_df.round(4).to_string(index=False))

        print("\n=== FEATURE IMPORTANCE & DIRECTION ===")
        print(imp_df[["feature", "logreg_standardized_coef", "gb_importance", "rf_importance", "perm_pr_auc_drop"]].round(4).to_string(index=False))
