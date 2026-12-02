from task2.features import build_coach_change_dataset, select_features_filter_and_wrapper
from task2.train import (
    benchmark_resampling_methods,
    evaluate_coach_time_windows,
    evaluate_threshold_and_param_tuning,
    walk_forward_coach_benchmark,
)
from task2.test import (
    compute_coach_ablation_study,
    compute_coach_error_analysis,
    compute_coach_importance_and_whitebox,
    compute_coach_risk_calibration,
    compute_coach_statistical_tests,
    export_coach_reports,
    generate_2010_coach_predictions,
)


def _pick_best_classifier(summary_df):
    for _, row in summary_df.iterrows():
        name = str(row["algorithm"])
        if "Baseline" not in name:
            return name
    return "LogisticRegression"


def _pick_best_resampling(resampling_df):
    # Require positive G-Mean alongside PR-AUC & ROC-AUC so resampling genuinely prevents majority collapse
    grouped = resampling_df.groupby("resampling_method")[["pr_auc", "roc_auc", "g_mean"]].mean()
    grouped["score"] = 0.4 * grouped["pr_auc"] + 0.3 * grouped["roc_auc"] + 0.3 * grouped["g_mean"]
    ordered = grouped.sort_values("score", ascending=False)
    for m_name in ordered.index:
        if m_name != "None":
            return str(m_name)
    return "SMOTE"


def run_task2(cleaned, results_dir):
    print("Starting Task 2: NHL Mid-Season Coaching Change Prediction")
    coach_df = build_coach_change_dataset(cleaned, start_year=1983, verbose=True)

    feature_info = select_features_filter_and_wrapper(coach_df, first_test_year=2000, top_k_filter=6)
    selected_features = feature_info["selected_features"]
    print(f"Filter + Wrapper selected features ({len(selected_features)}): {selected_features}")

    resampling_df = benchmark_resampling_methods(coach_df, selected_features, first_test_year=2000)
    best_resampling = _pick_best_resampling(resampling_df)
    print(f"Chosen imbalanced resampling strategy: {best_resampling}")

    bench_results = walk_forward_coach_benchmark(coach_df, selected_features, resampling_method=best_resampling, first_test_year=2000)
    best_model_name = _pick_best_classifier(bench_results["summary"])
    print(f"Top Task 2 walk-forward classifier: {best_model_name}")

    sig_df = compute_coach_statistical_tests(bench_results["season_by_season"])
    tuning_info = evaluate_threshold_and_param_tuning(
        coach_df,
        selected_features,
        bench_results["predictions"],
        best_algorithm=best_model_name,
        resampling_method=best_resampling,
        first_test_year=2000,
    )
    best_thresh = tuning_info["best_threshold"]
    print(f"Optimal G-Mean threshold: {best_thresh:.2f}")

    importance_info = compute_coach_importance_and_whitebox(coach_df, selected_features, resampling_method=best_resampling)
    error_df = compute_coach_error_analysis(
        bench_results["predictions"],
        coach_df,
        best_algorithm=best_model_name,
        threshold=best_thresh,
    )
    ablation_df = compute_coach_ablation_study(coach_df, selected_features, resampling_method=best_resampling, first_test_year=2000)
    time_windows_df = evaluate_coach_time_windows(cleaned, selected_features, resampling_method=best_resampling)
    risk_cal_df = compute_coach_risk_calibration(bench_results["predictions"], best_algorithm=best_model_name, threshold=best_thresh)

    export_coach_reports(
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
    )

    preds_2010 = generate_2010_coach_predictions(coach_df, selected_features, results_dir, model_name=best_model_name, resampling_method=best_resampling, threshold=best_thresh)
    print("\n=== TOP 10 HIGHEST COACHING CHANGE RISK FOR 2010 NHL SEASON ===")
    print(preds_2010[["tmID", "franchID", "predicted_change_prob", "predicted_change", "risk_tier", "PtsPct_Lag1", "Post_G_Lag1"]].head(10).to_string(index=False))
    return 0
