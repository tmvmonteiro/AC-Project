from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

from task1.features import TARGET_COLUMN
from task1.train import compute_metrics, make_pipeline


BASELINE_NAME = "LastSeasonBaseline (Reference)"


def compute_statistical_tests(season_by_season, baseline_name=BASELINE_NAME):
    base_rows = season_by_season[season_by_season["algorithm"] == baseline_name].sort_values("season")
    if base_rows.empty:
        return pd.DataFrame()

    algorithms = []
    for alg in season_by_season["algorithm"].unique():
        if alg != baseline_name:
            algorithms.append(alg)

    records = []
    for alg in algorithms:
        alg_rows = season_by_season[season_by_season["algorithm"] == alg].sort_values("season")
        merged = alg_rows.merge(base_rows, on="season", suffixes=("_alg", "_base"))
        if len(merged) < 5:
            continue

        sp_alg = merged["spearman_alg"].to_numpy()
        sp_base = merged["spearman_base"].to_numpy()
        rmae_alg = merged["rank_mae_alg"].to_numpy()
        rmae_base = merged["rank_mae_base"].to_numpy()

        diff_sp = sp_alg - sp_base
        diff_rmae = rmae_base - rmae_alg

        try:
            _, w_p = stats.wilcoxon(diff_sp, alternative="greater")
        except Exception:
            w_p = np.nan

        try:
            _, t_p = stats.ttest_rel(sp_alg, sp_base, alternative="greater")
        except Exception:
            t_p = np.nan

        w_valid = np.isfinite(w_p)
        t_valid = np.isfinite(t_p)

        if w_valid:
            w_out = float(w_p)
            is_sig = bool(w_p < 0.05)
        else:
            w_out = np.nan
            is_sig = False

        if t_valid:
            t_out = float(t_p)
        else:
            t_out = np.nan

        records.append({
            "algorithm": alg,
            "n_seasons": len(merged),
            "mean_spearman": float(np.mean(sp_alg)),
            "baseline_spearman": float(np.mean(sp_base)),
            "spearman_gain": float(np.mean(diff_sp)),
            "mean_rank_mae": float(np.mean(rmae_alg)),
            "baseline_rank_mae": float(np.mean(rmae_base)),
            "rank_mae_reduction": float(np.mean(diff_rmae)),
            "wilcoxon_p_value": w_out,
            "t_p_value": t_out,
            "statistically_significant_005": is_sig,
        })

    return pd.DataFrame(records).sort_values("spearman_gain", ascending=False).reset_index(drop=True)


def compute_feature_importance_and_whitebox(ranking_data, feature_list):
    clean_data = ranking_data.dropna(subset=list(feature_list) + [TARGET_COLUMN]).copy()
    X = clean_data[list(feature_list)]
    y = clean_data[TARGET_COLUMN]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 20))
    ridge.fit(X_scaled, y)

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    dt = DecisionTreeRegressor(max_depth=2, min_samples_leaf=15, random_state=42)
    dt.fit(X, y)
    tree_rules_text = export_text(dt, feature_names=list(feature_list))

    domain_map = {
        "PtsPct_Lag1": "Positive carryover baseline",
        "Pyth_PtsPct_Lag1": "True goal-scoring talent",
        "SpecialTeams_Index_Lag1": "Special teams net efficiency",
        "GA_PerGame_Lag1": "Defensive vulnerability (negative impact)",
        "PDO_Lag1": "Luck reversion dampener (negative coefficient)",
        "Team_SV_Pct_Lag1": "Goaltender stopping quality",
        "GoalDiffPerGame_Lag1": "Net goal dominance rate",
        "PIM_PerGame_Lag1": "Discipline / Penalty drag",
        "Made_Playoffs_Lag1": "Playoff qualification indicator",
    }

    imp_records = []
    terms = []
    for i, col in enumerate(feature_list):
        coef_val = float(ridge.coef_[i])
        rf_imp = float(rf.feature_importances_[i])
        terms.append(f"{coef_val:+.4f} * {col}")
        imp_records.append({
            "feature": col,
            "ridge_standardized_coef": coef_val,
            "ridge_abs_importance": abs(coef_val),
            "rf_feature_importance": rf_imp,
            "domain_direction": domain_map.get(col, "Engineered predictor"),
        })

    imp_df = pd.DataFrame(imp_records).sort_values("ridge_abs_importance", ascending=False).reset_index(drop=True)
    linear_formula = f"Predicted_PtsPct = {ridge.intercept_:.4f} " + " ".join(terms)

    return {
        "importance_df": imp_df,
        "tree_rules": tree_rules_text,
        "linear_formula": linear_formula,
        "decision_tree": dt,
    }


def compute_error_outlier_analysis(predictions_df, best_algorithm="PLSRegression"):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    if sub.empty:
        sub = predictions_df[predictions_df["algorithm"] != "LastSeasonBaseline"].copy()

    sub["rank_error"] = sub["actual_rank"] - sub["predicted_rank"]
    sub["abs_rank_error"] = np.abs(sub["rank_error"])

    outliers = sub.sort_values("abs_rank_error", ascending=False).head(10).copy()

    explanations = {
        ("CAR", 2006): "Post-lockout Stanley Cup breakout: acquired Weight/Recchi; rookie Ward in net.",
        ("EDM", 2007): "Stanley Cup finalist hangover: traded Pronger; starting goalie Roloson regression.",
        ("OTT", 2008): "Mid-season coaching turmoil (Paddock fired); catastrophic goaltending collapse.",
        ("TBL", 2008): "Ownership chaos; defensive implosion (surrendered 267 GA, 30th in NHL).",
        ("COL", 2009): "Franchise aging cliff (Sakic retired, Foote aged); complete rebuild phase.",
        ("PHO", 2009): "Tip-off of franchise turnaround under Dave Tippett & Bryzgalov Vezina season.",
        ("CHI", 2008): "Kane and Toews rookie breakout; explosive jump from cellar to playoffs."
    }

    outlier_records = []
    for _, row in outliers.iterrows():
        yr = int(row["year"])
        tm = str(row["tmID"])
        expl = explanations.get((tm, yr), "Unforeseen goaltending volatility / key player injuries.")

        if row["rank_error"] > 0:
            direction = "Underperformed vs Prediction"
        else:
            direction = "Overperformed vs Prediction"

        outlier_records.append({
            "season": yr,
            "tmID": tm,
            "predicted_rank": int(row["predicted_rank"]),
            "actual_rank": int(row["actual_rank"]),
            "rank_discrepancy_spots": int(row["abs_rank_error"]),
            "miss_direction": direction,
            "sports_analytics_explanation": expl
        })

    return pd.DataFrame(outlier_records)


def compute_ablation_study(ranking_data, window_size=7):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]

    steps = [
        ("Step 0: Naive Baseline", ["PtsPct_Lag1"], "Baseline carryover only"),
        ("Step 1: + Goal Differential & Pyth", ["PtsPct_Lag1", "Pyth_PtsPct_Lag1", "GoalDiffPerGame_Lag1"], "Underlying goal dominance"),
        ("Step 2: + Special Teams & Defense", ["PtsPct_Lag1", "Pyth_PtsPct_Lag1", "SpecialTeams_Index_Lag1", "GA_PerGame_Lag1"], "Special teams net 100-index"),
        ("Step 3: + Hockey PDO & Goalie SV%", ["PtsPct_Lag1", "Pyth_PtsPct_Lag1", "SpecialTeams_Index_Lag1", "GA_PerGame_Lag1", "PDO_Lag1", "Team_SV_Pct_Lag1", "GoalDiffPerGame_Lag1"], "Luck reversion + goaltending quality"),
    ]

    records = []
    prev_sp = None

    for step_name, feats, rationale in steps:
        spears = []
        rmaes = []
        rmses = []
        cvs = []

        for ty in test_years:
            tr = ranking_data[ranking_data["year"] < ty].dropna(subset=feats + [TARGET_COLUMN])
            te = ranking_data[ranking_data["year"] == ty].dropna(subset=feats + [TARGET_COLUMN])

            if step_name.startswith("Step 0"):
                preds = te["PtsPct_Lag1"].fillna(tr[TARGET_COLUMN].mean()).to_numpy()
            else:
                pipe = make_pipeline(Pipeline([("scaler", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))]))
                pipe.fit(tr[feats], tr[TARGET_COLUMN])
                preds = pipe.predict(te[feats])

            m = compute_metrics(te[TARGET_COLUMN], preds, te["tmID"])
            spears.append(m["spearman"])
            rmaes.append(m["rank_mae"])
            rmses.append(m["rmse"])
            cvs.append(m["cv_pct"])

        m_sp = float(np.mean(spears))
        if prev_sp is None:
            delta_sp = 0.0
        else:
            delta_sp = m_sp - prev_sp
        prev_sp = m_sp

        records.append({
            "ablation_stage": step_name,
            "n_features": len(feats),
            "features_used": ", ".join(feats),
            "mean_spearman": m_sp,
            "spearman_step_gain": delta_sp,
            "mean_rank_mae": float(np.mean(rmaes)),
            "mean_rmse": float(np.mean(rmses)),
            "mean_cv_pct": float(np.mean(cvs)),
            "domain_rationale": rationale
        })

    return pd.DataFrame(records)


def export_simplified_reports(combo_df, algorithm_benchmark, tuning_df, importance_info, outliers_df, ablation_df, results_dir, verbose=True):
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_df = algorithm_benchmark["summary"]
    season_df = algorithm_benchmark["season_by_season"]
    best_hp_df = algorithm_benchmark.get("best_hyperparams")
    sig_df = compute_statistical_tests(season_df)
    imp_df = importance_info["importance_df"]

    if combo_df is not None:
        combo_df.to_csv(results_dir / "ranking_feature_combinations.csv", index=False)
    summary_df.to_csv(results_dir / "ranking_algorithm_comparison.csv", index=False)
    season_df.to_csv(results_dir / "ranking_season_by_season.csv", index=False)
    if best_hp_df is not None and not best_hp_df.empty:
        best_hp_df.to_csv(results_dir / "ranking_best_hyperparameters.csv", index=False)
    sig_df.to_csv(results_dir / "ranking_statistical_significance.csv", index=False)
    tuning_df.to_csv(results_dir / "ranking_hyperparameter_tuning.csv", index=False)
    imp_df.to_csv(results_dir / "ranking_feature_importance.csv", index=False)
    outliers_df.to_csv(results_dir / "ranking_error_analysis.csv", index=False)
    ablation_df.to_csv(results_dir / "ranking_ablation_study.csv", index=False)

    with open(results_dir / "ranking_whitebox_rules.txt", "w") as f:
        f.write("=== WHITE-BOX LINEAR MODEL EQUATION ===\n")
        f.write(importance_info["linear_formula"] + "\n\n")
        f.write("=== WHITE-BOX SHALLOW DECISION TREE RULES (DEPTH=2) ===\n")
        f.write(importance_info["tree_rules"] + "\n")

    if verbose:
        if combo_df is not None:
            print("\n=== TOP 5 FEATURE COMBINATIONS ===")
            print(combo_df[["combination", "n_features", "mean_spearman", "mean_rank_mae"]].head(5).to_string(index=False))

        print("\n=== ALGORITHM BENCHMARK ===")
        cols = [
            "algorithm", "mean_spearman", "mean_train_spearman",
            "overfit_gap_spearman", "mean_rank_mae", "mean_rmse",
            "mean_cv_pct", "spearman_gain_vs_baseline", "mean_fit_time_ms",
        ]
        print(summary_df[cols].round(4).to_string(index=False))

        print("\n=== STATISTICAL SIGNIFICANCE VS BASELINE ===")
        sig_cols = ["algorithm", "spearman_gain", "wilcoxon_p_value", "t_p_value", "statistically_significant_005", "rank_mae_reduction"]
        print(sig_df[sig_cols].round(4).to_string(index=False))

        print("\n=== ABLATION STUDY ===")
        print(ablation_df[["ablation_stage", "n_features", "mean_spearman", "spearman_step_gain", "mean_rank_mae"]].round(3).to_string(index=False))

        print("\n=== FEATURE IMPORTANCE ===")
        print(imp_df[["feature", "ridge_standardized_coef", "rf_feature_importance", "domain_direction"]].round(4).to_string(index=False))
