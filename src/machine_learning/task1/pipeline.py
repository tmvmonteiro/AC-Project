from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from task1.features import CANDIDATE_FEATURES, TARGET_COLUMN, build_ranking_dataset
from task1.test import (
    compute_ablation_study,
    compute_error_outlier_analysis,
    compute_feature_importance_and_whitebox,
    compute_statistical_tests,
    export_reports,
)
from task1.train import (
    DEFAULT_WINDOW_SIZE,
    evaluate_feature_combinations_grid,
    evaluate_hyperparameter_sensitivity,
    evaluate_time_windows,
    get_model_suite,
    walk_forward_algorithm_benchmark,
)

DEFAULT_START_YEAR = 1983


def generate_2010_predictions(ranking_data, best_features, results_dir, model_name="RidgeCV"):
    train_df = ranking_data[ranking_data["year"] <= 2009].copy()
    suite = get_model_suite()
    estimator, _ = suite.get(model_name, suite["RidgeCV"])

    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", estimator),
    ])
    pipe.fit(train_df[best_features], train_df[TARGET_COLUMN].to_numpy())

    teams_2009 = train_df[train_df["year"] == 2009].copy()
    df_2010 = pd.DataFrame({
        "tmID": teams_2009["tmID"].values,
        "franchID": teams_2009["franchID"].values,
        "PtsPct_Lag1": teams_2009["PtsPct"].values,
        "Pyth_PtsPct_Lag1": teams_2009["Pyth_PtsPct"].values,
        "SpecialTeams_Index_Lag1": teams_2009["SpecialTeams_Index"].values,
        "GA_PerGame_Lag1": teams_2009["GA_PerGame"].values,
        "PDO_Lag1": teams_2009["PDO"].values,
        "Team_SV_Pct_Lag1": teams_2009["Team_SV_Pct"].values,
        "PIM_PerGame_Lag1": teams_2009["PIM_PerGame"].values,
        "Top3_Pts_Lag1": teams_2009["Top3_Pts"].values,
        "GoalDiffPerGame_Lag1": teams_2009["GoalDiffPerGame"].values,
        "Made_Playoffs_Lag1": teams_2009["Made_Playoffs"].values,
    })

    df_2010["predicted_PtsPct"] = np.clip(pipe.predict(df_2010[best_features]), 0.15, 0.85)
    df_2010["predicted_Points"] = np.round(df_2010["predicted_PtsPct"] * 164).astype(int)
    df_2010 = df_2010.sort_values("predicted_PtsPct", ascending=False).reset_index(drop=True)
    df_2010["predicted_rank"] = np.arange(1, len(df_2010) + 1)

    out_cols = ["predicted_rank", "tmID", "franchID", "predicted_Points", "predicted_PtsPct"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    df_2010[out_cols].to_csv(Path(results_dir) / "predictions_2010_ranking.csv", index=False)
    return df_2010


def run_task1(cleaned_datasets, results_dir, run_best=False, run_windows=False):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TASK 1 (a): TEAM REGULAR SEASON RANKING PREDICTOR")
    print("=" * 65)

    ranking_data = build_ranking_dataset(cleaned_datasets, start_year=DEFAULT_START_YEAR)
    combo_df, best_features = evaluate_feature_combinations_grid(ranking_data, window_size=DEFAULT_WINDOW_SIZE)

    if run_windows:
        win_df = evaluate_time_windows(cleaned_datasets, best_features)
        win_df.to_csv(results_dir / "ranking_time_windows.csv", index=False)
        print(win_df.head(10).to_string(index=False))
        return 0

    if run_best:
        df_2010 = generate_2010_predictions(ranking_data, best_features, results_dir, model_name="RidgeCV")
        print(df_2010[["predicted_rank", "tmID", "predicted_Points", "predicted_PtsPct"]].head(10).to_string(index=False))
        return 0

    bench_results = walk_forward_algorithm_benchmark(ranking_data, best_features, window_size=DEFAULT_WINDOW_SIZE)
    tuning_df = evaluate_hyperparameter_sensitivity(ranking_data, best_features, window_size=DEFAULT_WINDOW_SIZE)
    sig_df = compute_statistical_tests(bench_results["season_by_season"])
    imp_df, rules_txt = compute_feature_importance_and_whitebox(ranking_data, best_features)

    best_alg = bench_results["summary"].iloc[0]["algorithm"]
    if best_alg.startswith("LastSeasonBaseline"):
        best_alg = "RidgeCV"
    outliers_df = compute_error_outlier_analysis(bench_results["predictions"], best_algorithm=best_alg)
    ablation_df = compute_ablation_study(ranking_data, window_size=DEFAULT_WINDOW_SIZE)
    win_df = evaluate_time_windows(cleaned_datasets, best_features)
    win_df.to_csv(results_dir / "ranking_time_windows.csv", index=False)

    export_reports(combo_df, bench_results, tuning_df, sig_df, imp_df, rules_txt, outliers_df, ablation_df, results_dir)
    df_2010 = generate_2010_predictions(ranking_data, best_features, results_dir, model_name=best_alg)

    print("\n--- Walk-Forward Benchmark Summary ---")
    print(bench_results["summary"][["algorithm", "mean_spearman", "overfit_gap_spearman", "mean_rank_mae", "spearman_gain_vs_baseline"]].to_string(index=False))
    print("\n--- Top 5 Projected 2010 Teams ---")
    print(df_2010[["predicted_rank", "tmID", "predicted_Points", "predicted_PtsPct"]].head(5).to_string(index=False))
    return 0
