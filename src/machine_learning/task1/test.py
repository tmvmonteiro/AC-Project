import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

from common import RANDOM_STATE, compute_paired_significance, export_artifacts
from task1.features import TARGET_COLUMN
from task1.train import BASELINE_NAME, DEFAULT_WINDOW_SIZE, compute_metrics


def compute_statistical_tests(season_df, baseline_name=BASELINE_NAME):
    sig = compute_paired_significance(
        season_df,
        baseline_name=baseline_name,
        metric_col="spearman",
        higher_is_better=True,
        extra_cols={"rank_mae": "reduction"},
    )
    if sig.empty:
        return sig
    sig = sig.rename(columns={"metric_gain": "spearman_gain"})
    cols = [
        "algorithm", "n_seasons", "mean_spearman", "baseline_spearman", "spearman_gain",
        "mean_rank_mae", "baseline_rank_mae", "rank_mae_reduction",
        "wilcoxon_p_value", "t_p_value", "statistically_significant_005",
    ]
    return sig[cols]


def compute_feature_importance_and_whitebox(ranking_data, feature_list):
    X = ranking_data[feature_list].copy()
    y = ranking_data[TARGET_COLUMN].to_numpy()

    ridge_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", RidgeCV(alphas=np.logspace(-2, 4, 40))),
    ])
    ridge_pipe.fit(X, y)
    coefs = ridge_pipe.named_steps["m"].coef_

    rf_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("m", RandomForestRegressor(n_estimators=150, max_depth=3, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_pipe.fit(X, y)
    rf_imp = rf_pipe.named_steps["m"].feature_importances_

    imp_df = pd.DataFrame({
        "feature": feature_list,
        "ridge_standardized_coef": coefs,
        "ridge_abs_importance": np.abs(coefs),
        "rf_feature_importance": rf_imp,
        "domain_direction": np.where(coefs >= 0, "Positive (Higher -> Better Rank)", "Negative (Higher -> Worse Rank)"),
    }).sort_values("ridge_abs_importance", ascending=False).reset_index(drop=True)

    dt_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("m", DecisionTreeRegressor(max_depth=2, min_samples_leaf=15, random_state=RANDOM_STATE)),
    ])
    dt_pipe.fit(X, y)
    rules_text = (
        "=== WHITE-BOX DECISION TREE RULES (Depth=2) ===\n"
        + export_text(dt_pipe.named_steps["m"], feature_names=feature_list, decimals=4)
        + "\n=== WHITE-BOX RIDGE LINEAR EQUATION (Standardized) ===\n"
        + f"Intercept (League Mean PtsPct): {ridge_pipe.named_steps['m'].intercept_:.4f}\n"
        + "\n".join(f"  {r['feature']:25s}: {r['ridge_standardized_coef']:+.5f}" for _, r in imp_df.iterrows())
        + "\n"
    )
    return imp_df, rules_text


def compute_error_outlier_analysis(predictions_df, best_algorithm="RidgeCV"):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    sub["rank_error_spots"] = np.abs(sub["actual_rank"] - sub["predicted_rank"])
    outliers = sub.sort_values("rank_error_spots", ascending=False).head(8).copy()

    records = []
    for _, row in outliers.iterrows():
        diff = int(row["predicted_rank"]) - int(row["actual_rank"])
        if diff > 0:
            direction = "Underestimated (Finished Better)"
            expl = f"Team outperformed prior-year projection by {abs(diff)} standings spots."
        else:
            direction = "Overestimated (Finished Worse)"
            expl = f"Team underperformed prior-year projection by {abs(diff)} standings spots."

        records.append({
            "season": int(row["season"]),
            "tmID": row["tmID"],
            "predicted_rank": int(row["predicted_rank"]),
            "actual_rank": int(row["actual_rank"]),
            "rank_discrepancy_spots": int(row["rank_error_spots"]),
            "miss_direction": direction,
            "sports_analytics_explanation": expl,
        })
    return pd.DataFrame(records)


def compute_ablation_study(ranking_data, window_size=DEFAULT_WINDOW_SIZE):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]

    stages = [
        ("Step 0: Baseline (PtsPct_Lag1 only)", ["PtsPct_Lag1"], "Naive carryover from T-1 standing"),
        ("Step 1: + Goal Differential & Defense", ["PtsPct_Lag1", "GoalDiffPerGame_Lag1", "GA_PerGame_Lag1"], "Separates scoring talent from OT/SO luck"),
        ("Step 2: + Special Teams & Pythagorean Talent", ["PtsPct_Lag1", "GoalDiffPerGame_Lag1", "GA_PerGame_Lag1", "SpecialTeams_Index_Lag1", "Pyth_PtsPct_Lag1"], "Adds PP%/PK% efficiency and goal-ratio skill"),
        ("Step 3: + PDO Regression Dampener", ["PtsPct_Lag1", "GoalDiffPerGame_Lag1", "GA_PerGame_Lag1", "SpecialTeams_Index_Lag1", "Pyth_PtsPct_Lag1", "PDO_Lag1"], "Accounts for unsustainable SH%+SV% luck"),
    ]

    records = []
    prev_sp = None
    for name, feats, rationale in stages:
        sps, rmaes, rmses, cvs = [], [], [], []
        for ty in test_years:
            tr = ranking_data[ranking_data["year"] < ty]
            te = ranking_data[ranking_data["year"] == ty]
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", RidgeCV(alphas=np.logspace(-2, 4, 25))),
            ])
            pipe.fit(tr[feats], tr[TARGET_COLUMN].to_numpy())
            m = compute_metrics(te[TARGET_COLUMN].to_numpy(), pipe.predict(te[feats]))
            sps.append(m["spearman"])
            rmaes.append(m["rank_mae"])
            rmses.append(m["rmse"])
            cvs.append(m["cv_pct"])

        mean_sp = float(np.mean(sps))
        records.append({
            "ablation_stage": name,
            "n_features": len(feats),
            "features_used": ", ".join(feats),
            "mean_spearman": mean_sp,
            "spearman_step_gain": 0.0 if prev_sp is None else mean_sp - prev_sp,
            "mean_rank_mae": float(np.mean(rmaes)),
            "mean_rmse": float(np.mean(rmses)),
            "mean_cv_pct": float(np.mean(cvs)),
            "domain_rationale": rationale,
        })
        prev_sp = mean_sp
    return pd.DataFrame(records)


def export_reports(combo_df, bench_results, tuning_df, sig_df, imp_df, rules_txt, outliers_df, ablation_df, results_dir):
    artifacts = {
        "ranking_feature_combinations.csv": combo_df,
        "ranking_algorithm_comparison.csv": bench_results["summary"],
        "ranking_season_by_season.csv": bench_results["season_by_season"],
        "ranking_hyperparameter_tuning.csv": tuning_df,
        "ranking_statistical_significance.csv": sig_df,
        "ranking_feature_importance.csv": imp_df,
        "ranking_whitebox_rules.txt": rules_txt,
        "ranking_error_analysis.csv": outliers_df,
        "ranking_ablation_study.csv": ablation_df,
    }
    if not bench_results["best_hyperparams"].empty:
        artifacts["ranking_best_hyperparameters.csv"] = bench_results["best_hyperparams"]
    export_artifacts(results_dir, artifacts)
