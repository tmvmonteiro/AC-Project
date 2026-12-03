import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import (
    RANDOM_STATE,
    compute_paired_significance,
    fit_and_tune,
    format_best_hp_row,
    slice_temporal_window,
)
from task1.features import CANDIDATE_FEATURES, TARGET_COLUMN, build_ranking_dataset, get_all_feature_combinations

DEFAULT_WINDOW_SIZE = 15
BASELINE_NAME = "LastSeasonBaseline (Reference)"


def get_model_suite():
    return {
        "RidgeCV": (
            RidgeCV(alphas=np.logspace(-2, 4, 40)),
            None,
        ),
        "DecisionTree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"max_depth": [2, 3, 4], "min_samples_leaf": [5, 10, 15]},
        ),
        "KNN": (
            KNeighborsRegressor(weights="distance"),
            {"n_neighbors": [7, 11, 15, 21]},
        ),
        "RandomForest": (
            RandomForestRegressor(n_estimators=80, random_state=RANDOM_STATE, n_jobs=-1),
            {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [3, 6]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"n_estimators": [30, 50, 80], "learning_rate": [0.03, 0.05, 0.08], "max_depth": [2, 3]},
        ),
    }


def _rank_series(values):
    return pd.Series(values).rank(ascending=False, method="min").to_numpy()


def compute_metrics(y_true, y_pred, team_ids=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    actual_rank = _rank_series(y_true)
    pred_rank = _rank_series(y_pred)

    rho, _ = stats.spearmanr(y_true, y_pred)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mean_y = float(np.mean(y_true))
    cv_pct = (rmse / mean_y * 100.0) if mean_y > 0 else np.nan

    return {
        "spearman": float(rho) if np.isfinite(rho) else 0.0,
        "rank_mae": float(mean_absolute_error(actual_rank, pred_rank)),
        "mae": mae,
        "rmse": rmse,
        "cv_pct": cv_pct,
        "actual_ranks": actual_rank,
        "pred_ranks": pred_rank,
        "team_ids": team_ids,
        "actual_pts": y_true,
        "pred_pts": y_pred,
    }


def _within_season_rank_mae(df, preds):
    tmp = pd.DataFrame({"year": df["year"].values, "y": df[TARGET_COLUMN].values, "p": preds})
    maes = []
    for _, g in tmp.groupby("year"):
        maes.append(mean_absolute_error(_rank_series(g["y"]), _rank_series(g["p"])))
    return float(np.mean(maes))


def _prep_xy(df, feature_list):
    return df[feature_list].copy(), df[TARGET_COLUMN].to_numpy()


def _make_pipe(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def evaluate_feature_combinations_grid(ranking_data, window_size=DEFAULT_WINDOW_SIZE):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]
    combos = get_all_feature_combinations()

    records = []
    for combo_id, feat_list in combos.items():
        spearmans, rank_maes, maes = [], [], []
        for ty in test_years:
            tr = ranking_data[ranking_data["year"] < ty]
            te = ranking_data[ranking_data["year"] == ty]
            pipe = _make_pipe(RidgeCV(alphas=np.logspace(-2, 4, 25)))
            pipe.fit(tr[feat_list], tr[TARGET_COLUMN].to_numpy())
            m = compute_metrics(te[TARGET_COLUMN].to_numpy(), pipe.predict(te[feat_list]))
            spearmans.append(m["spearman"])
            rank_maes.append(m["rank_mae"])
            maes.append(m["mae"])

        records.append({
            "combination": combo_id,
            "n_features": len(feat_list),
            "features": ", ".join(feat_list),
            "mean_spearman": float(np.mean(spearmans)),
            "mean_rank_mae": float(np.mean(rank_maes)),
            "mean_mae": float(np.mean(maes)),
        })

    combo_df = pd.DataFrame(records).sort_values("mean_spearman", ascending=False).reset_index(drop=True)
    best_row = combo_df.iloc[0]
    best_features = [f.strip() for f in best_row["features"].split(",")]
    return combo_df, best_features


def _append_fold_records(by_season, detailed, season, alg_name, m_train, m_test, fit_ms, predict_ms):
    by_season.append({
        "season": int(season),
        "algorithm": alg_name,
        "train_spearman": m_train["spearman"],
        "spearman": m_test["spearman"],
        "test_spearman": m_test["spearman"],
        "overfit_gap_spearman": m_train["spearman"] - m_test["spearman"],
        "train_rank_mae": m_train["rank_mae"],
        "rank_mae": m_test["rank_mae"],
        "test_rank_mae": m_test["rank_mae"],
        "mae": m_test["mae"],
        "rmse": m_test["rmse"],
        "cv_pct": m_test["cv_pct"],
        "fit_time_ms": fit_ms,
        "predict_time_ms": predict_ms,
    })
    if detailed is None or m_test["team_ids"] is None:
        return
    for i in range(len(m_test["team_ids"])):
        detailed.append({
            "season": int(season),
            "tmID": str(m_test["team_ids"][i]),
            "algorithm": alg_name,
            "actual_PtsPct": float(m_test["actual_pts"][i]),
            "predicted_PtsPct": float(m_test["pred_pts"][i]),
            "actual_rank": int(m_test["actual_ranks"][i]),
            "predicted_rank": int(m_test["pred_ranks"][i]),
        })


def walk_forward_algorithm_benchmark(ranking_data, feature_list, window_size=DEFAULT_WINDOW_SIZE):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]
    last_test_year = test_years[-1]
    suite = get_model_suite()

    by_season_records, detailed_records, best_hp_rows = [], [], []

    for ty in test_years:
        tr = ranking_data[ranking_data["year"] < ty]
        te = ranking_data[ranking_data["year"] == ty]
        X_tr_raw, y_tr = _prep_xy(tr, feature_list)
        X_te_raw, y_te = _prep_xy(te, feature_list)

        # Baseline: previous season PtsPct
        m_tr_base = compute_metrics(y_tr, tr["PtsPct_Lag1"].fillna(y_tr.mean()).to_numpy())
        m_tr_base["rank_mae"] = _within_season_rank_mae(tr, tr["PtsPct_Lag1"].fillna(y_tr.mean()).to_numpy())
        m_te_base = compute_metrics(y_te, te["PtsPct_Lag1"].fillna(y_tr.mean()).to_numpy(), te["tmID"].values)
        _append_fold_records(by_season_records, detailed_records, ty, BASELINE_NAME, m_tr_base, m_te_base, 0.0, 0.0)

        prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        X_tr = prep.fit_transform(X_tr_raw)
        X_te = prep.transform(X_te_raw)

        for m_name, (estimator, param_grid) in suite.items():
            model, best_params, best_score, fit_ms = fit_and_tune(
                estimator,
                param_grid,
                X_tr,
                y_tr,
                cv=TimeSeriesSplit(n_splits=3),
                scoring="neg_root_mean_squared_error",
            )
            if ty == last_test_year and param_grid:
                best_hp_rows.append(
                    format_best_hp_row(
                        m_name,
                        "cv_rmse",
                        -best_score,
                        best_params,
                        f"{int(tr['year'].min())}-{int(tr['year'].max())}",
                        fit_ms / 1000.0,
                    )
                )

            t0 = time.perf_counter()
            preds = model.predict(X_te)
            predict_ms = (time.perf_counter() - t0) * 1000.0

            tr_preds = model.predict(X_tr)
            m_train = compute_metrics(y_tr, tr_preds)
            m_train["rank_mae"] = _within_season_rank_mae(tr, tr_preds)
            m_test = compute_metrics(y_te, preds, te["tmID"].values)
            _append_fold_records(by_season_records, detailed_records, ty, m_name, m_train, m_test, fit_ms, predict_ms)

    season_df = pd.DataFrame(by_season_records)
    pred_df = pd.DataFrame(detailed_records)
    best_hp_df = pd.DataFrame(best_hp_rows).sort_values("cv_rmse").reset_index(drop=True) if best_hp_rows else pd.DataFrame()

    grouped = season_df.groupby("algorithm").agg(
        mean_spearman=("spearman", "mean"),
        mean_train_spearman=("train_spearman", "mean"),
        overfit_gap_spearman=("overfit_gap_spearman", "mean"),
        mean_rank_mae=("rank_mae", "mean"),
        mean_train_rank_mae=("train_rank_mae", "mean"),
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_cv_pct=("cv_pct", "mean"),
        mean_fit_time_ms=("fit_time_ms", "mean"),
        mean_predict_time_ms=("predict_time_ms", "mean"),
    ).reset_index()

    base = grouped[grouped["algorithm"] == BASELINE_NAME].iloc[0]
    grouped["spearman_gain_vs_baseline"] = grouped["mean_spearman"] - base["mean_spearman"]
    grouped["rank_mae_improvement"] = base["mean_rank_mae"] - grouped["mean_rank_mae"]

    return {
        "summary": grouped.sort_values("mean_spearman", ascending=False).reset_index(drop=True),
        "season_by_season": season_df,
        "predictions": pred_df,
        "best_hyperparams": best_hp_df,
    }


def _build_sensitivity_estimator(param_name, val):
    if param_name == "Ridge_alpha":
        return Ridge(alpha=val)
    if param_name == "DecisionTree_max_depth":
        return DecisionTreeRegressor(max_depth=val, min_samples_leaf=10, random_state=RANDOM_STATE)
    if param_name == "KNN_neighbors":
        return KNeighborsRegressor(n_neighbors=val, weights="distance")
    if param_name == "RandomForest_max_depth":
        return RandomForestRegressor(n_estimators=80, max_depth=val, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)
    if param_name == "GradientBoosting_lr":
        return GradientBoostingRegressor(n_estimators=50, learning_rate=val, max_depth=2, random_state=RANDOM_STATE)
    return None


def evaluate_hyperparameter_sensitivity(ranking_data, feature_list, window_size=DEFAULT_WINDOW_SIZE):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]

    tuning_grids = {
        "Ridge_alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0],
        "DecisionTree_max_depth": [2, 3, 4, 5, 6, None],
        "KNN_neighbors": [3, 5, 7, 9, 12, 15, 21],
        "RandomForest_max_depth": [2, 3, 4, 6, 8, None],
        "GradientBoosting_lr": [0.01, 0.03, 0.05, 0.08, 0.12],
    }

    records = []
    for p_name, vals in tuning_grids.items():
        for v in vals:
            tr_sps, te_sps, te_rmaes = [], [], []
            for ty in test_years:
                tr = ranking_data[ranking_data["year"] < ty]
                te = ranking_data[ranking_data["year"] == ty]
                pipe = _make_pipe(_build_sensitivity_estimator(p_name, v))
                pipe.fit(tr[feature_list], tr[TARGET_COLUMN].to_numpy())
                tr_sps.append(compute_metrics(tr[TARGET_COLUMN].to_numpy(), pipe.predict(tr[feature_list]))["spearman"])
                m_te = compute_metrics(te[TARGET_COLUMN].to_numpy(), pipe.predict(te[feature_list]))
                te_sps.append(m_te["spearman"])
                te_rmaes.append(m_te["rank_mae"])

            tr_sp = float(np.mean(tr_sps))
            te_sp = float(np.mean(te_sps))
            records.append({
                "model_parameter": p_name,
                "param_value": str(v),
                "mean_train_spearman": tr_sp,
                "mean_test_spearman": te_sp,
                "overfit_gap": tr_sp - te_sp,
                "mean_test_rank_mae": float(np.mean(te_rmaes)),
            })
    return pd.DataFrame(records)


def evaluate_time_windows(cleaned_datasets, feature_list):
    configs = [
        ("Expanding (1983+ Modern)", 1983, None),
        ("Expanding (1990+)", 1990, None),
        ("Expanding (1995+)", 1995, None),
        ("Rolling 7y (1983+)", 1983, 7),
        ("Rolling 10y (1983+)", 1983, 10),
        ("Rolling 15y (1983+)", 1983, 15),
    ]
    probe_models = {
        "RidgeCV": RidgeCV(alphas=np.logspace(-2, 4, 30)),
        "RandomForest": RandomForestRegressor(n_estimators=80, max_depth=3, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=50, learning_rate=0.04, max_depth=2, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=RANDOM_STATE),
    }

    records = []
    for setup_name, start_yr, roll_w in configs:
        df = build_ranking_dataset(cleaned_datasets, start_year=start_yr, verbose=False)
        test_years = [y for y in sorted(df["year"].unique()) if y >= 2000]
        if len(test_years) < 5:
            continue

        fold_rows = []
        train_counts = []
        for ty in test_years:
            tr = slice_temporal_window(df, ty, rolling_window=roll_w)
            te = df[df["year"] == ty]
            if len(tr) < 30:
                continue
            train_counts.append(len(tr))

            y_tr = tr[TARGET_COLUMN].to_numpy()
            y_te = te[TARGET_COLUMN].to_numpy()
            base_m = compute_metrics(y_te, te["PtsPct_Lag1"].fillna(y_tr.mean()).to_numpy())
            fold_rows.append({"season": ty, "algorithm": BASELINE_NAME, "spearman": base_m["spearman"], "rank_mae": base_m["rank_mae"]})

            for m_name, est in probe_models.items():
                pipe = _make_pipe(clone(est))
                pipe.fit(tr[feature_list], y_tr)
                m_te = compute_metrics(y_te, pipe.predict(te[feature_list]))
                fold_rows.append({"season": ty, "algorithm": m_name, "spearman": m_te["spearman"], "rank_mae": m_te["rank_mae"]})

        fold_df = pd.DataFrame(fold_rows)
        sig_df = compute_paired_significance(fold_df, BASELINE_NAME, "spearman", higher_is_better=True, extra_cols={"rank_mae": "reduction"})
        for _, r in sig_df.iterrows():
            records.append({
                "setup": setup_name,
                "start_year": start_yr,
                "rolling_window": "Expanding" if roll_w is None else f"{roll_w}y",
                "test_period": f"{min(test_years)}-{max(test_years)}",
                "n_test_seasons": int(r["n_seasons"]),
                "mean_train_rows": round(float(np.mean(train_counts)), 1),
                "algorithm": r["algorithm"],
                "mean_spearman": r["mean_spearman"],
                "baseline_spearman": r["baseline_spearman"],
                "spearman_gain": r["metric_gain"],
                "mean_rank_mae": r["mean_rank_mae"],
                "baseline_rank_mae": r["baseline_rank_mae"],
                "wilcoxon_p_value": r["wilcoxon_p_value"],
            })

    return pd.DataFrame(records).sort_values(["spearman_gain", "mean_spearman"], ascending=False).reset_index(drop=True)
