from task3.features import build_pim_dataset, select_pim_features_filter_and_wrapper
from task3.train import (
    evaluate_pim_hyperparameter_sensitivity,
    evaluate_pim_time_windows,
    walk_forward_pim_benchmark,
)
from task3.test import (
    compute_pim_ablation_study,
    compute_pim_importance_and_whitebox,
    compute_pim_statistical_tests,
    compute_pim_subgroup_and_error_analysis,
    export_pim_reports,
    generate_2010_pim_predictions,
)


def _pick_best_pim_model(summary_df):
    for _, row in summary_df.iterrows():
        name = str(row["algorithm"])
        if "Baseline" not in name:
            return name
    return "GradientBoosting"


def run_task3(cleaned, results_dir):
    print("Starting Task 3: NHL Player Penalty Minutes (PIM) Prediction")
    pim_df = build_pim_dataset(cleaned, start_year=1995, include_2010=False, verbose=True)

    feature_info = select_pim_features_filter_and_wrapper(pim_df, first_test_year=2000, top_k_filter=24)
    selected_features = feature_info["selected_features"]
    print(f"Filter + Wrapper selected features ({len(selected_features)}): {selected_features[:8]} ...")

    bench_results = walk_forward_pim_benchmark(pim_df, selected_features, first_test_year=2000)
    best_model_name = _pick_best_pim_model(bench_results["summary"])
    print(f"Top Task 3 walk-forward model: {best_model_name}")

    sig_df = compute_pim_statistical_tests(bench_results["season_by_season"])
    tuning_df = evaluate_pim_hyperparameter_sensitivity(pim_df, selected_features, first_test_year=2000)
    importance_info = compute_pim_importance_and_whitebox(pim_df, selected_features)
    subgroup_df, outliers_df = compute_pim_subgroup_and_error_analysis(
        bench_results["predictions"], pim_df, best_algorithm=best_model_name
    )
    ablation_df = compute_pim_ablation_study(pim_df, first_test_year=2000)
    time_windows_df = evaluate_pim_time_windows(cleaned, selected_features)

    export_pim_reports(
        feature_info,
        bench_results,
        tuning_df,
        sig_df,
        importance_info,
        subgroup_df,
        outliers_df,
        ablation_df,
        time_windows_df,
        results_dir,
        verbose=True,
    )

    preds_2010 = generate_2010_pim_predictions(cleaned, selected_features, results_dir, model_name=best_model_name)
    print("\n=== TOP 15 HIGHEST PROJECTED 2010 NHL PENALTY MINUTES (PIM) ===")
    cols_2010 = ["player_name", "tmID", "pos_group", "predicted_PIM", "PIM_Lag1", "GP_Lag1"]
    print(preds_2010[cols_2010].head(15).to_string(index=False))
    return 0
