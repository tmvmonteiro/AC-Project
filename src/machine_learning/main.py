from pathlib import Path
import sys
import numpy as np
import pandas as pd

from cleaning import clean_datasets
from feature_engineering import TARGET_COLUMN, build_ranking_dataset
from train_ranking import (evaluate_feature_combinations_grid, evaluate_hyperparameter_sensitivity, evaluate_time_windows, get_model_suite, make_pipeline, walk_forward_algorithm_benchmark)
from test_ranking import (compute_ablation_study, compute_error_outlier_analysis, compute_feature_importance_and_whitebox, export_simplified_reports)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_START_YEAR = 1983
DEFAULT_WINDOW_SIZE = 15


def load_data(folder_path):
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {folder}")

    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {folder}")

    datasets = {}
    for file_path in csv_files:
        datasets[file_path.stem] = pd.read_csv(file_path, encoding="utf-8-sig")
    return datasets


def build_2010_input_row(row):
    made_playoffs = float(pd.notna(row.get("playoff")))
    lag1_pts = row["target_PtsPct"]
    pyth_lag1 = row.get("Pyth_PtsPct", row.get("Pyth_PtsPct_Lag1"))

    row_dict = {
        "year": 2010,
        "tmID": row["tmID"],
        "franchID": row["franchID"],
        "PtsPct_Lag1": lag1_pts,
        "Pyth_PtsPct_Lag1": pyth_lag1,
        "SpecialTeams_Index_Lag1": row.get("SpecialTeams_Index", row.get("SpecialTeams_Index_Lag1")),
        "GoalDiffPerGame_Lag1": row.get("GoalDiffPerGame", row.get("GoalDiffPerGame_Lag1")),
        "GA_PerGame_Lag1": row.get("GA_PerGame", row.get("GA_PerGame_Lag1")),
        "PIM_PerGame_Lag1": row.get("PIM_PerGame", row.get("PIM_PerGame_Lag1")),
        "PDO_Lag1": row.get("PDO", row.get("PDO_Lag1")),
        "Team_SV_Pct_Lag1": row.get("Team_SV_Pct", row.get("Team_SV_Pct_Lag1")),
        "Top3_Pts_Lag1": row.get("Top3_Pts", row.get("Top3_Pts_Lag1")),
        "Made_Playoffs_Lag1": made_playoffs,
        "PtsPct_Lag2": row.get("PtsPct_Lag1", lag1_pts),
        "PtsPct_Weighted3Y": row.get("PtsPct_Weighted3Y", lag1_pts),
    }
    row_dict["PtsPct_Trend"] = row_dict["PtsPct_Lag1"] - row_dict["PtsPct_Lag2"]
    row_dict["Pyth_Luck_Lag1"] = row_dict["PtsPct_Lag1"] - row_dict["Pyth_PtsPct_Lag1"]
    return row_dict


def generate_2010_predictions(ranking_data, best_features, results_dir, model_name="PLSRegression"):
    train_df = ranking_data[ranking_data["year"] <= 2009].copy()
    X_train = train_df[best_features].apply(pd.to_numeric, errors="coerce")
    y_train = train_df[TARGET_COLUMN].astype(float)

    models = get_model_suite()
    chosen_estimator = models.get(model_name, models["RidgeCV"])
    model = make_pipeline(chosen_estimator)
    model.fit(X_train, y_train)

    teams_2009 = train_df[train_df["year"] == 2009].copy()
    rows_2010 = []
    for _, row in teams_2009.iterrows():
        rows_2010.append(build_2010_input_row(row))

    df_2010 = pd.DataFrame(rows_2010)
    X_2010 = df_2010[best_features].apply(pd.to_numeric, errors="coerce")

    df_2010["predicted_PtsPct"] = np.asarray(model.predict(X_2010), dtype=float).ravel()
    df_2010["predicted_Points"] = np.round(df_2010["predicted_PtsPct"] * 164).astype(int)
    df_2010["predicted_rank"] = df_2010["predicted_PtsPct"].rank(ascending=False, method="min").astype(int)

    df_2010 = df_2010.sort_values("predicted_rank").reset_index(drop=True)
    out_cols = ["predicted_rank", "tmID", "franchID", "predicted_Points", "predicted_PtsPct"]
    out_file = results_dir / "predictions_2010_ranking.csv"
    df_2010[out_cols].to_csv(out_file, index=False)
    return df_2010


def pick_best_model_name(summary_df):
    for _, row in summary_df.iterrows():
        name = str(row["algorithm"])
        if "Baseline" not in name:
            return name
    return "RidgeCV"


def extract_best_features(combo_df):
    sorted_df = combo_df.sort_values("mean_spearman", ascending=False).reset_index(drop=True)
    best_features = []
    for feat in str(sorted_df.iloc[0]["features"]).split(","):
        best_features.append(feat.strip())
    return best_features


def run_time_windows_mode(cleaned, best_features, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running time-window sweep on features: {best_features}")
    win_df = evaluate_time_windows(cleaned, best_features)

    out_path = results_dir / "ranking_time_windows.csv"
    win_df.to_csv(out_path, index=False)

    best_per_setup = win_df.sort_values("mean_spearman", ascending=False).groupby("setup", sort=False).first().reset_index()
    cols = ["setup", "test_period", "n_test_seasons", "mean_train_rows", "algorithm", "mean_spearman", "baseline_spearman", "spearman_gain", "mean_rank_mae", "wilcoxon_p_value"]
    print("\n=== BEST MODEL PER TIME-WINDOW SETUP ===")
    print(best_per_setup[cols].round(4).to_string(index=False))
    print(f"\nSaved full matrix to: {out_path}")
    return 0


def main():
    data_dir = PROJECT_DIR / "data"
    results_dir = PROJECT_DIR / "results"

    print("Starting Task A: NHL Standings Prediction Pipeline")
    datasets = load_data(data_dir)
    cleaned = clean_datasets(datasets)
    ranking_data = build_ranking_dataset(cleaned, start_year=DEFAULT_START_YEAR, verbose=True)

    run_best = False
    if "--best" in sys.argv:
        run_best = True

    run_windows = False
    if "--windows" in sys.argv:
        run_windows = True

    combo_csv = results_dir / "ranking_feature_combinations.csv"
    if (run_best or run_windows) and combo_csv.exists():
        print(f"Reading optimal features from {combo_csv}")
        saved_combos = pd.read_csv(combo_csv)
        best_features = extract_best_features(saved_combos)
        combo_df = None
    else:
        if run_best or run_windows:
            print(f"{combo_csv} not found, running full feature search first.")
        combo_df = evaluate_feature_combinations_grid(ranking_data, window_size=DEFAULT_WINDOW_SIZE)
        best_features = extract_best_features(combo_df)

    if run_windows:
        return run_time_windows_mode(cleaned, best_features, results_dir)

    print(f"\nBest feature set ({len(best_features)}): {best_features}")

    algo_results = walk_forward_algorithm_benchmark(ranking_data, feature_list=best_features, window_size=DEFAULT_WINDOW_SIZE)
    best_model_name = pick_best_model_name(algo_results["summary"])
    print(f"Top walk-forward model: {best_model_name}")

    tuning_df = evaluate_hyperparameter_sensitivity(ranking_data, feature_list=best_features, window_size=DEFAULT_WINDOW_SIZE)
    importance_info = compute_feature_importance_and_whitebox(ranking_data, feature_list=best_features)
    outliers_df = compute_error_outlier_analysis(algo_results["predictions"], best_algorithm=best_model_name)
    ablation_df = compute_ablation_study(ranking_data, window_size=DEFAULT_WINDOW_SIZE)

    export_simplified_reports(combo_df, algo_results, tuning_df, importance_info, outliers_df, ablation_df, results_dir, verbose=True)

    preds_2010 = generate_2010_predictions(ranking_data, best_features, results_dir, model_name=best_model_name)

    print("\n=== TOP 10 PREDICTED 2010 NHL STANDINGS ===")
    print(preds_2010[["predicted_rank", "tmID", "franchID", "predicted_Points", "predicted_PtsPct"]].head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())