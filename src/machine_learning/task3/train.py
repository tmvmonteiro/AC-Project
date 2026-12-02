import json
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from task3.features import TARGET_PIM, build_pim_dataset


RANDOM_STATE = 42
FIRST_TEST_YEAR = 2000


def _tune_pim_grid(estimator, param_grid):
    inner_cv = TimeSeriesSplit(n_splits=3)
    return GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="neg_mean_absolute_error",
    )


def get_pim_direct_suite():
    gb = _tune_pim_grid(
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", GradientBoostingRegressor(n_estimators=80, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE)),
        ]),
        {"m__max_depth": [3, 4]},
    )
    rf = _tune_pim_grid(
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", RandomForestRegressor(n_estimators=50, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE)),
        ]),
        {"m__max_depth": [6, 8]},
    )
    dt = _tune_pim_grid(
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", DecisionTreeRegressor(random_state=RANDOM_STATE)),
        ]),
        {"m__max_depth": [3, 5, 7], "m__min_samples_leaf": [20, 40]},
    )
    ridge = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", RidgeCV(alphas=np.logspace(-1, 4, 20))),
    ])
    knn = _tune_pim_grid(
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", KNeighborsRegressor(weights="distance")),
        ]),
        {"m__n_neighbors": [15, 25, 41]},
    )

    return {
        "GradientBoosting": gb,
        "RandomForest": rf,
        "DecisionTree": dt,
        "RidgeCV": ridge,
        "KNN": knn,
    }


def compute_pim_metrics(y_true, y_pred, pos_group, has_history):
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.clip(np.asarray(y_pred, dtype=float).ravel(), 0.0, None)
    pos = np.asarray(pos_group, dtype=str)
    hist = np.asarray(has_history, dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mean_y = float(np.mean(yt))
    cv_pct = float((rmse / mean_y) * 100.0) if mean_y > 0 else float("nan")
    bias = float(np.mean(yp - yt))

    if len(yt) >= 5 and np.std(yp) > 1e-12 and np.std(yt) > 1e-12:
        spearman = float(stats.spearmanr(yt, yp)[0])
    else:
        spearman = float("nan")

    def _sub_mae(mask):
        if not np.any(mask):
            return float("nan")
        return float(mean_absolute_error(yt[mask], yp[mask]))

    return {
        "mae": mae,
        "rmse": rmse,
        "cv_pct": cv_pct,
        "spearman": spearman,
        "bias": bias,
        "mae_vet_skater": _sub_mae((pos != "G") & (hist == 1)),
        "mae_rookie_skater": _sub_mae((pos != "G") & (hist == 0)),
        "mae_goalie": _sub_mae(pos == "G"),
        "mae_defense": _sub_mae(pos == "D"),
        "mae_forward": _sub_mae(pos == "F"),
    }


def _append_pim_fold(by_season, detailed, season, alg_name, m_train, m_test, te_df, te_preds, fit_ms, predict_ms):
    by_season.append({
        "season": int(season),
        "algorithm": alg_name,
        "train_mae": m_train["mae"],
        "mae": m_test["mae"],
        "overfit_gap_mae": m_test["mae"] - m_train["mae"],
        "rmse": m_test["rmse"],
        "cv_pct": m_test["cv_pct"],
        "train_spearman": m_train["spearman"],
        "spearman": m_test["spearman"],
        "overfit_gap_spearman": m_train["spearman"] - m_test["spearman"],
        "bias": m_test["bias"],
        "mae_vet_skater": m_test["mae_vet_skater"],
        "mae_rookie_skater": m_test["mae_rookie_skater"],
        "mae_goalie": m_test["mae_goalie"],
        "fit_time_ms": fit_ms,
        "predict_time_ms": predict_ms,
    })

    if alg_name in {"Avg2YrBaseline (Reference)", "GradientBoosting", "RandomForest", "DecisionTree", "RidgeCV", "KNN"}:
        pids = te_df["playerID"].to_numpy()
        pos_g = te_df["pos_group"].to_numpy()
        hist_f = te_df["has_history"].to_numpy()
        y_act = te_df[TARGET_PIM].to_numpy()
        tms = te_df["tmID"].to_numpy()
        for i in range(len(te_df)):
            detailed.append({
                "year": int(season),
                "playerID": str(pids[i]),
                "tmID": str(tms[i]),
                "pos_group": str(pos_g[i]),
                "has_history": int(hist_f[i]),
                "algorithm": alg_name,
                "actual_PIM": float(y_act[i]),
                "predicted_PIM": float(te_preds[i]),
            })


def _compute_baseline_predictions(df, fallback_global_mean):
    pos_fb = df["Pos_Prev_Mean"].fillna(fallback_global_mean).to_numpy()
    has_h = (df["has_history"] == 1).to_numpy()
    p_avg2 = np.where(has_h, df["PIM_Avg2"].fillna(df["Pos_Prev_Mean"]).fillna(fallback_global_mean).to_numpy(), pos_fb)

    return {
        "Avg2YrBaseline (Reference)": np.clip(p_avg2, 0.0, None),
    }


def walk_forward_pim_benchmark(pim_df, feature_list, first_test_year=FIRST_TEST_YEAR):
    years = sorted(pim_df["year"].unique())
    test_years = [int(y) for y in years if y >= first_test_year]
    direct_suite = get_pim_direct_suite()

    by_season = []
    detailed = []
    best_hp_rows = []
    final_test_year = max(test_years)

    for ty in test_years:
        tr = pim_df[pim_df["year"] < ty]
        te = pim_df[pim_df["year"] == ty]

        y_tr = tr[TARGET_PIM].to_numpy()
        y_te = te[TARGET_PIM].to_numpy()
        global_mean = float(np.mean(y_tr))

        # 1. Domain reference baselines
        base_tr_map = _compute_baseline_predictions(tr, global_mean)
        base_te_map = _compute_baseline_predictions(te, global_mean)
        for b_name in base_te_map:
            m_tr = compute_pim_metrics(y_tr, base_tr_map[b_name], tr["pos_group"], tr["has_history"])
            m_te = compute_pim_metrics(y_te, base_te_map[b_name], te["pos_group"], te["has_history"])
            _append_pim_fold(by_season, detailed, ty, b_name, m_tr, m_te, te, base_te_map[b_name], 0.0, 0.0)

        # 2. Direct ML algorithms (5 algorithms)
        X_tr = tr[feature_list]
        X_te = te[feature_list]

        for m_name, estimator in direct_suite.items():
            est = clone(estimator)
            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            if ty == final_test_year and hasattr(est, "best_params_"):
                best_hp_rows.append({
                    "algorithm": m_name,
                    "cv_mae": float(-est.best_score_),
                    "best_params_json": json.dumps(est.best_params_),
                    "tuning_window": f"{int(tr['year'].min())}-{int(tr['year'].max())}",
                    "search_time_s": fit_ms / 1000.0,
                })

            tr_p = np.clip(est.predict(X_tr), 0.0, None)
            t1 = time.perf_counter()
            te_p = np.clip(est.predict(X_te), 0.0, None)
            pred_ms = (time.perf_counter() - t1) * 1000.0

            m_tr = compute_pim_metrics(y_tr, tr_p, tr["pos_group"], tr["has_history"])
            m_te = compute_pim_metrics(y_te, te_p, te["pos_group"], te["has_history"])
            _append_pim_fold(by_season, detailed, ty, m_name, m_tr, m_te, te, te_p, fit_ms, pred_ms)

        print(f"  [Task 3 benchmark] Completed season {ty}", flush=True)

    season_df = pd.DataFrame(by_season)
    pred_df = pd.DataFrame(detailed)
    best_hp_df = pd.DataFrame(best_hp_rows).sort_values("cv_mae", ascending=True).reset_index(drop=True) if best_hp_rows else pd.DataFrame()

    grouped = season_df.groupby("algorithm").agg(
        mean_mae=("mae", "mean"),
        mean_train_mae=("train_mae", "mean"),
        overfit_gap_mae=("overfit_gap_mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_cv_pct=("cv_pct", "mean"),
        mean_spearman=("spearman", "mean"),
        mean_train_spearman=("train_spearman", "mean"),
        overfit_gap_spearman=("overfit_gap_spearman", "mean"),
        mean_bias=("bias", "mean"),
        mean_mae_vet=("mae_vet_skater", "mean"),
        mean_mae_rookie=("mae_rookie_skater", "mean"),
        mean_mae_goalie=("mae_goalie", "mean"),
        mean_fit_time_ms=("fit_time_ms", "mean"),
        mean_predict_time_ms=("predict_time_ms", "mean"),
    ).reset_index()

    base_row = grouped[grouped["algorithm"] == "Avg2YrBaseline (Reference)"]
    base_mae = float(base_row["mean_mae"].values[0])
    base_sp = float(base_row["mean_spearman"].values[0])

    grouped["mae_reduction_vs_baseline"] = base_mae - grouped["mean_mae"]
    grouped["spearman_gain_vs_baseline"] = grouped["mean_spearman"] - base_sp

    summary_df = grouped.sort_values("mean_mae", ascending=True).reset_index(drop=True)
    return {
        "summary": summary_df,
        "season_by_season": season_df,
        "predictions": pred_df,
        "best_hyperparams": best_hp_df,
    }


def evaluate_pim_hyperparameter_sensitivity(pim_df, feature_list, first_test_year=FIRST_TEST_YEAR):
    years = sorted(pim_df["year"].unique())
    test_years = [int(y) for y in years if y >= first_test_year]

    grids = {
        "GradientBoosting_max_depth": [2, 3, 4, 5, 6],
        "GradientBoosting_learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12],
        "DecisionTree_max_depth": [2, 3, 5, 7, 10],
        "RandomForest_max_depth": [3, 5, 8, 10, 14, None],
        "Ridge_alpha": [0.1, 1.0, 10.0, 100.0, 500.0, 2000.0],
        "KNN_neighbors": [3, 7, 15, 25, 41, 65],
    }

    records = []
    for param_name, values in grids.items():
        for val in values:
            tr_maes, te_maes, tr_sps, te_sps = [], [], [], []
            for ty in test_years:
                tr = pim_df[pim_df["year"] < ty]
                te = pim_df[pim_df["year"] == ty]
                X_tr, y_tr = tr[feature_list], tr[TARGET_PIM].to_numpy()
                X_te, y_te = te[feature_list], te[TARGET_PIM].to_numpy()

                if param_name == "GradientBoosting_max_depth":
                    est = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", GradientBoostingRegressor(n_estimators=80, max_depth=val, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE)),
                    ])
                elif param_name == "GradientBoosting_learning_rate":
                    est = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=val, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE)),
                    ])
                elif param_name == "DecisionTree_max_depth":
                    est = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", DecisionTreeRegressor(max_depth=val, min_samples_leaf=25, random_state=RANDOM_STATE)),
                    ])
                elif param_name == "RandomForest_max_depth":
                    est = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", RandomForestRegressor(n_estimators=50, max_depth=val, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE)),
                    ])
                elif param_name == "Ridge_alpha":
                    est = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("m", Ridge(alpha=val)),
                    ])
                elif param_name == "KNN_neighbors":
                    est = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("m", KNeighborsRegressor(n_neighbors=val, weights="distance")),
                    ])
                else:
                    continue

                est.fit(X_tr, y_tr)
                p_tr = np.clip(est.predict(X_tr), 0.0, None)
                p_te = np.clip(est.predict(X_te), 0.0, None)

                m_tr = compute_pim_metrics(y_tr, p_tr, tr["pos_group"], tr["has_history"])
                m_te = compute_pim_metrics(y_te, p_te, te["pos_group"], te["has_history"])
                tr_maes.append(m_tr["mae"])
                te_maes.append(m_te["mae"])
                tr_sps.append(m_tr["spearman"])
                te_sps.append(m_te["spearman"])

            records.append({
                "model_parameter": param_name,
                "param_value": str(val),
                "mean_train_mae": float(np.mean(tr_maes)),
                "mean_test_mae": float(np.mean(te_maes)),
                "overfit_gap_mae": float(np.mean(te_maes) - np.mean(tr_maes)),
                "mean_train_spearman": float(np.mean(tr_sps)),
                "mean_test_spearman": float(np.mean(te_sps)),
                "overfit_gap_spearman": float(np.mean(tr_sps) - np.mean(te_sps)),
            })
        print(f"  [Task 3 tuning] Completed sweep: {param_name}", flush=True)

    return pd.DataFrame(records)


def _get_pim_time_window_configs():
    return [
        {"name": "Exp 1995+ (2000-09)", "start_year": 1995, "rolling_window": None, "min_test_year": 2000},
        {"name": "Exp 1990+ (2000-09)", "start_year": 1990, "rolling_window": None, "min_test_year": 2000},
        {"name": "Exp 1983+ (2000-09)", "start_year": 1983, "rolling_window": None, "min_test_year": 2000},
        {"name": "Exp 1995+ (2002-09)", "start_year": 1995, "rolling_window": None, "min_test_year": 2002},
        {"name": "Roll 5y (2002-09)", "start_year": 1990, "rolling_window": 5, "min_test_year": 2002},
        {"name": "Roll 10y (2002-09)", "start_year": 1983, "rolling_window": 10, "min_test_year": 2002},
    ]


def _slice_pim_window(pim_df, test_year, rolling_window):
    tr_df = pim_df[pim_df["year"] < test_year]
    if rolling_window is not None:
        recent_years = sorted(tr_df["year"].unique())[-rolling_window:]
        tr_df = tr_df[tr_df["year"].isin(recent_years)]
    return tr_df


def evaluate_pim_time_windows(cleaned_datasets, feature_list):
    configs = _get_pim_time_window_configs()
    model_names = [
        "GradientBoosting",
        "RandomForest",
        "RidgeCV",
        "DecisionTree",
        "KNN",
    ]

    records = []
    for cfg in configs:
        pim_df = build_pim_dataset(cleaned_datasets, start_year=cfg["start_year"], verbose=False)
        test_years = [int(y) for y in sorted(pim_df["year"].unique()) if y >= cfg["min_test_year"]]
        test_period = f"{min(test_years)}-{max(test_years)}"

        train_counts, base_maes = [], []
        for ty in test_years:
            tr = _slice_pim_window(pim_df, ty, cfg["rolling_window"])
            te = pim_df[pim_df["year"] == ty]
            train_counts.append(len(tr))
            base_preds = _compute_baseline_predictions(te, float(tr[TARGET_PIM].mean()))["Avg2YrBaseline (Reference)"]
            bm = compute_pim_metrics(te[TARGET_PIM], base_preds, te["pos_group"], te["has_history"])
            base_maes.append(bm["mae"])

        mean_train_rows = float(np.mean(train_counts))
        mean_base_mae = float(np.mean(base_maes))

        for m_name in model_names:
            alg_maes, alg_sps, alg_rmses = [], [], []
            for ty in test_years:
                tr = _slice_pim_window(pim_df, ty, cfg["rolling_window"])
                te = pim_df[pim_df["year"] == ty]
                X_tr, X_te = tr[feature_list], te[feature_list]

                if m_name == "GradientBoosting":
                    mod = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE)),
                    ])
                elif m_name == "RandomForest":
                    mod = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE)),
                    ])
                elif m_name == "RidgeCV":
                    mod = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-1, 4, 20)))])
                elif m_name == "DecisionTree":
                    mod = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("m", DecisionTreeRegressor(max_depth=5, min_samples_leaf=25, random_state=RANDOM_STATE)),
                    ])
                else:
                    mod = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("m", KNeighborsRegressor(n_neighbors=25, weights="distance")),
                    ])

                mod.fit(X_tr, tr[TARGET_PIM].to_numpy())
                preds = np.clip(mod.predict(X_te), 0.0, None)

                m_te = compute_pim_metrics(te[TARGET_PIM], preds, te["pos_group"], te["has_history"])
                alg_maes.append(m_te["mae"])
                alg_sps.append(m_te["spearman"])
                alg_rmses.append(m_te["rmse"])

            diff_mae = np.asarray(base_maes) - np.asarray(alg_maes)
            try:
                _, w_p = stats.wilcoxon(diff_mae, alternative="greater")
            except Exception:
                w_p = np.nan
            w_out = float(w_p) if np.isfinite(w_p) else np.nan

            records.append({
                "setup": cfg["name"],
                "start_year": cfg["start_year"],
                "rolling_window": str(cfg["rolling_window"]),
                "test_period": test_period,
                "n_test_seasons": len(test_years),
                "mean_train_rows": mean_train_rows,
                "algorithm": m_name,
                "mean_mae": float(np.mean(alg_maes)),
                "baseline_mae": mean_base_mae,
                "mae_reduction": float(mean_base_mae - np.mean(alg_maes)),
                "mean_rmse": float(np.mean(alg_rmses)),
                "mean_spearman": float(np.mean(alg_sps)),
                "wilcoxon_p_value": w_out,
            })

        print(f"  [Task 3 windows] Completed window: {cfg['name']}", flush=True)

    return pd.DataFrame(records)
