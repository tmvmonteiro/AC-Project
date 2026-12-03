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

from common import RANDOM_STATE, _safe_wilcoxon, format_best_hp_row, slice_temporal_window
from task3.features import TARGET_PIM, build_pim_dataset

FIRST_TEST_YEAR = 2000
PIM_BASELINE_NAME = "Avg2YrBaseline (Reference)"


def _tune_pim_grid(estimator, param_grid):
    return GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )


def get_pim_direct_suite():
    return {
        "GradientBoosting": _tune_pim_grid(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE))]),
            {"m__n_estimators": [60, 80], "m__learning_rate": [0.04, 0.06], "m__max_depth": [3, 4]},
        ),
        "RandomForest": _tune_pim_grid(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=50, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE, n_jobs=-1))]),
            {"m__max_depth": [6, 8, 10], "m__min_samples_leaf": [10, 15]},
        ),
        "DecisionTree": _tune_pim_grid(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
            {"m__max_depth": [3, 5, 7], "m__min_samples_leaf": [20, 35]},
        ),
        "RidgeCV": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-1, 4, 30)))]),
        "KNN": _tune_pim_grid(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", KNeighborsRegressor(weights="distance"))]),
            {"m__n_neighbors": [15, 25, 41]},
        ),
    }


def compute_pim_metrics(y_true, y_pred, pos_group, has_history):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    pos_arr = np.asarray(pos_group)
    hist_arr = np.asarray(has_history)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mean_y = float(np.mean(y_true))
    rho, _ = stats.spearmanr(y_true, y_pred)

    vet_m = (pos_arr != "G") & (hist_arr == 1)
    rookie_m = (pos_arr != "G") & (hist_arr == 0)
    goalie_m = pos_arr == "G"

    return {
        "mae": mae,
        "rmse": rmse,
        "cv_pct": (rmse / mean_y * 100.0) if mean_y > 0 else np.nan,
        "spearman": float(rho) if np.isfinite(rho) else 0.0,
        "bias": float(np.mean(y_pred - y_true)),
        "mae_vet": float(mean_absolute_error(y_true[vet_m], y_pred[vet_m])) if vet_m.any() else np.nan,
        "mae_rookie": float(mean_absolute_error(y_true[rookie_m], y_pred[rookie_m])) if rookie_m.any() else np.nan,
        "mae_goalie": float(mean_absolute_error(y_true[goalie_m], y_pred[goalie_m])) if goalie_m.any() else np.nan,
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
        "mae_vet_skater": m_test["mae_vet"],
        "mae_rookie_skater": m_test["mae_rookie"],
        "mae_goalie": m_test["mae_goalie"],
        "fit_time_ms": fit_ms,
        "predict_time_ms": predict_ms,
    })
    if detailed is None:
        return
    pids = te_df["playerID"].to_numpy()
    tids = te_df["tmID"].to_numpy()
    pgs = te_df["pos_group"].to_numpy()
    hists = te_df["has_history"].to_numpy()
    acts = te_df[TARGET_PIM].to_numpy()
    for i in range(len(te_df)):
        detailed.append({
            "year": int(season),
            "playerID": str(pids[i]),
            "tmID": str(tids[i]),
            "pos_group": str(pgs[i]),
            "has_history": int(hists[i]),
            "algorithm": alg_name,
            "actual_PIM": float(acts[i]),
            "predicted_PIM": float(te_preds[i]),
        })


def _compute_baseline_predictions(df, fallback_global_mean):
    p = df["PIM_Avg2"].copy()
    mask_na = p.isna()
    p[mask_na] = np.where(df.loc[mask_na, "pos_group"] == "G", 3.0, fallback_global_mean)
    return np.clip(p.to_numpy(dtype=float), 0.0, None)


def walk_forward_pim_benchmark(pim_df, feature_list, first_test_year=FIRST_TEST_YEAR):
    test_years = [int(y) for y in sorted(pim_df["year"].unique()) if y >= first_test_year]
    suite = get_pim_direct_suite()
    final_test_year = max(test_years)

    by_season, detailed, best_hp_rows = [], [], []
    for ty in test_years:
        tr = pim_df[pim_df["year"] < ty]
        te = pim_df[pim_df["year"] == ty]
        X_tr, y_tr = tr[feature_list], tr[TARGET_PIM].to_numpy()
        X_te, y_te = te[feature_list], te[TARGET_PIM].to_numpy()

        skater_tr = tr[tr["pos_group"] != "G"][TARGET_PIM]
        skater_mean = float(skater_tr.mean()) if not skater_tr.empty else 35.0
        base_tr_p = _compute_baseline_predictions(tr, skater_mean)
        base_te_p = _compute_baseline_predictions(te, skater_mean)
        _append_pim_fold(
            by_season, detailed, ty, PIM_BASELINE_NAME,
            compute_pim_metrics(y_tr, base_tr_p, tr["pos_group"], tr["has_history"]),
            compute_pim_metrics(y_te, base_te_p, te["pos_group"], te["has_history"]),
            te, base_te_p, 0.0, 0.0,
        )

        for m_name, base_est in suite.items():
            est = clone(base_est)
            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            if ty == final_test_year and hasattr(est, "best_params_"):
                best_hp_rows.append(
                    format_best_hp_row(m_name, "cv_mae", -est.best_score_, est.best_params_, f"{int(tr['year'].min())}-{int(tr['year'].max())}", fit_ms / 1000.0)
                )

            tr_p = np.clip(est.predict(X_tr), 0.0, None)
            t1 = time.perf_counter()
            te_p = np.clip(est.predict(X_te), 0.0, None)
            pred_ms = (time.perf_counter() - t1) * 1000.0

            _append_pim_fold(
                by_season, detailed, ty, m_name,
                compute_pim_metrics(y_tr, tr_p, tr["pos_group"], tr["has_history"]),
                compute_pim_metrics(y_te, te_p, te["pos_group"], te["has_history"]),
                te, te_p, fit_ms, pred_ms,
            )

        print(f"  [Task 3 benchmark] Completed season {ty}", flush=True)

    season_df = pd.DataFrame(by_season)
    pred_df = pd.DataFrame(detailed)
    best_hp_df = pd.DataFrame(best_hp_rows).sort_values("cv_mae").reset_index(drop=True) if best_hp_rows else pd.DataFrame()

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

    base = grouped[grouped["algorithm"] == PIM_BASELINE_NAME].iloc[0]
    grouped["mae_reduction_vs_baseline"] = base["mean_mae"] - grouped["mean_mae"]
    grouped["spearman_gain_vs_baseline"] = grouped["mean_spearman"] - base["mean_spearman"]

    return {
        "summary": grouped.sort_values("mean_mae", ascending=True).reset_index(drop=True),
        "season_by_season": season_df,
        "predictions": pred_df,
        "best_hyperparams": best_hp_df,
    }


def _build_pim_sensitivity_estimator(param_name, val):
    if param_name == "GradientBoosting_max_depth":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(n_estimators=80, max_depth=val, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE))])
    if param_name == "GradientBoosting_learning_rate":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=val, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE))])
    if param_name == "DecisionTree_max_depth":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(max_depth=val, min_samples_leaf=25, random_state=RANDOM_STATE))])
    if param_name == "RandomForest_max_depth":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=50, max_depth=val, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE, n_jobs=-1))])
    if param_name == "Ridge_alpha":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=val))])
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=val, weights="distance"))])


def evaluate_pim_hyperparameter_sensitivity(pim_df, feature_list, first_test_year=FIRST_TEST_YEAR):
    test_years = [int(y) for y in sorted(pim_df["year"].unique()) if y >= first_test_year]
    grids = {
        "GradientBoosting_max_depth": [2, 3, 4, 5, 6],
        "GradientBoosting_learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12],
        "DecisionTree_max_depth": [2, 3, 5, 7, 10],
        "RandomForest_max_depth": [3, 5, 8, 10, 14, None],
        "Ridge_alpha": [0.1, 1.0, 10.0, 100.0, 500.0, 2000.0],
        "KNN_neighbors": [3, 7, 15, 25, 41, 65],
    }

    records = []
    for p_name, vals in grids.items():
        for val in vals:
            tr_maes, te_maes, tr_sps, te_sps = [], [], [], []
            for ty in test_years:
                tr, te = pim_df[pim_df["year"] < ty], pim_df[pim_df["year"] == ty]
                est = _build_pim_sensitivity_estimator(p_name, val)
                est.fit(tr[feature_list], tr[TARGET_PIM].to_numpy())
                m_tr = compute_pim_metrics(tr[TARGET_PIM].to_numpy(), est.predict(tr[feature_list]), tr["pos_group"], tr["has_history"])
                m_te = compute_pim_metrics(te[TARGET_PIM].to_numpy(), est.predict(te[feature_list]), te["pos_group"], te["has_history"])
                tr_maes.append(m_tr["mae"])
                te_maes.append(m_te["mae"])
                tr_sps.append(m_tr["spearman"])
                te_sps.append(m_te["spearman"])

            records.append({
                "model_parameter": p_name,
                "param_value": str(val),
                "mean_train_mae": float(np.mean(tr_maes)),
                "mean_test_mae": float(np.mean(te_maes)),
                "overfit_gap_mae": float(np.mean(te_maes) - np.mean(tr_maes)),
                "mean_train_spearman": float(np.mean(tr_sps)),
                "mean_test_spearman": float(np.mean(te_sps)),
                "overfit_gap_spearman": float(np.mean(tr_sps) - np.mean(te_sps)),
            })
        print(f"  [Task 3 tuning] Completed sweep: {p_name}", flush=True)
    return pd.DataFrame(records)


def evaluate_pim_time_windows(cleaned_datasets, feature_list):
    configs = [
        ("Exp 1995+ (2000-09)", 1995, None),
        ("Exp 1990+ (2000-09)", 1990, None),
        ("Exp 1983+ (2000-09)", 1983, None),
        ("Roll 5y (1995+)", 1995, 5),
        ("Roll 7y (1990+)", 1990, 7),
        ("Roll 10y (1983+)", 1983, 10),
    ]
    probes = {
        "GradientBoosting": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE, n_jobs=-1))]),
        "RidgeCV": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-1, 4, 20)))]),
        "DecisionTree": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(max_depth=5, min_samples_leaf=25, random_state=RANDOM_STATE))]),
    }

    records = []
    for setup_name, start_yr, roll_w in configs:
        df = build_pim_dataset(cleaned_datasets, start_year=start_yr, include_2010=False, verbose=False)
        test_years = [int(y) for y in sorted(df["year"].unique()) if y >= FIRST_TEST_YEAR]
        if len(test_years) < 5:
            continue

        base_maes, train_counts = [], []
        for ty in test_years:
            tr = slice_temporal_window(df, ty, rolling_window=roll_w)
            te = df[df["year"] == ty]
            if len(tr) < 500:
                continue
            train_counts.append(len(tr))
            sk_mean = float(tr[tr["pos_group"] != "G"][TARGET_PIM].mean())
            base_maes.append(compute_pim_metrics(te[TARGET_PIM].to_numpy(), _compute_baseline_predictions(te, sk_mean), te["pos_group"], te["has_history"])["mae"])

        for m_name, base_est in probes.items():
            m_maes, m_rmses, m_sps = [], [], []
            for ty in test_years:
                tr = slice_temporal_window(df, ty, rolling_window=roll_w)
                te = df[df["year"] == ty]
                if len(tr) < 500:
                    continue
                est = clone(base_est)
                est.fit(tr[feature_list], tr[TARGET_PIM].to_numpy())
                m_te = compute_pim_metrics(te[TARGET_PIM].to_numpy(), est.predict(te[feature_list]), te["pos_group"], te["has_history"])
                m_maes.append(m_te["mae"])
                m_rmses.append(m_te["rmse"])
                m_sps.append(m_te["spearman"])

            w_p = _safe_wilcoxon(np.asarray(m_maes) - np.asarray(base_maes), alternative="less")
            mean_mae, mean_base = float(np.mean(m_maes)), float(np.mean(base_maes))
            records.append({
                "setup": setup_name,
                "start_year": start_yr,
                "rolling_window": "Expanding" if roll_w is None else f"{roll_w}y",
                "test_period": f"{min(test_years)}-{max(test_years)}",
                "n_test_seasons": len(m_maes),
                "mean_train_rows": round(float(np.mean(train_counts)), 1),
                "algorithm": m_name,
                "mean_mae": mean_mae,
                "baseline_mae": mean_base,
                "mae_reduction": mean_base - mean_mae,
                "mean_rmse": float(np.mean(m_rmses)),
                "mean_spearman": float(np.mean(m_sps)),
                "wilcoxon_p_value": w_p,
            })

    return pd.DataFrame(records).sort_values(["mae_reduction", "mean_spearman"], ascending=False).reset_index(drop=True)
