import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor, StackingRegressor, VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVR

from feature_engineering import (TARGET_COLUMN, build_ranking_dataset, get_all_feature_combinations)

DEFAULT_WINDOW_SIZE = 7
RANDOM_STATE = 42


def _tune_grid(estimator, param_grid):
    inner_cv = TimeSeriesSplit(n_splits=3)
    return GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="neg_mean_squared_error",
    )


def get_model_suite():
    linear = Pipeline([("scaler", StandardScaler()), ("m", LinearRegression())])
    ridge = Pipeline([("scaler", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))])
    lasso = Pipeline([("scaler", StandardScaler()), ("m", LassoCV(cv=3, random_state=RANDOM_STATE, max_iter=2000))])
    elastic_net = Pipeline([("scaler", StandardScaler()), ("m", ElasticNetCV(cv=3, random_state=RANDOM_STATE, max_iter=2000))])

    pcr_base = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=3, random_state=RANDOM_STATE)), ("m", LinearRegression())])
    pcr = _tune_grid(
        Pipeline([("scaler", StandardScaler()), ("pca", PCA(random_state=RANDOM_STATE)), ("m", LinearRegression())]),
        {"pca__n_components": [2, 3, 4, 5]},
    )

    pls = _tune_grid(
        Pipeline([("scaler", StandardScaler()), ("m", PLSRegression())]),
        {"m__n_components": [2, 3, 4, 5]},
    )

    mars_base = Pipeline([("scaler", StandardScaler()), ("splines", SplineTransformer(n_knots=3, degree=1, knots="quantile", include_bias=False)), ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))])
    mars = _tune_grid(
        Pipeline([("scaler", StandardScaler()), ("splines", SplineTransformer(degree=1, knots="quantile", include_bias=False)), ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))]),
        {"splines__n_knots": [2, 3, 4, 5]},
    )

    knn = _tune_grid(
        Pipeline([("scaler", StandardScaler()), ("m", KNeighborsRegressor(weights="distance"))]),
        {"m__n_neighbors": [5, 7, 11, 15, 21]},
    )

    svr_base = Pipeline([("scaler", StandardScaler()), ("m", SVR(kernel="linear", C=0.1, epsilon=0.1))])
    svr = _tune_grid(
        Pipeline([("scaler", StandardScaler()), ("m", SVR(kernel="linear"))]),
        {"m__C": [0.05, 0.1, 0.25, 0.5], "m__epsilon": [0.05, 0.1]},
    )

    rf_base = RandomForestRegressor(n_estimators=60, max_depth=4, min_samples_leaf=3, random_state=RANDOM_STATE)
    rf = _tune_grid(
        RandomForestRegressor(n_estimators=80, min_samples_leaf=3, random_state=RANDOM_STATE),
        {"max_depth": [3, 4, 6, None]},
    )

    gb = _tune_grid(
        GradientBoostingRegressor(learning_rate=0.04, loss="squared_error", random_state=RANDOM_STATE),
        {"n_estimators": [50, 80], "max_depth": [2, 3]},
    )

    voting = _tune_grid(
        VotingRegressor(estimators=[("rf", clone(rf_base)), ("svr", clone(svr_base)), ("ridge", clone(ridge))]),
        {"weights": [[0.5, 0.25, 0.25], [0.34, 0.33, 0.33], [0.25, 0.35, 0.40]]},
    )

    stacking = StackingRegressor(
        estimators=[("mars", clone(mars_base)), ("pcr", clone(pcr_base)), ("svr", clone(svr_base)), ("rf", clone(rf_base))],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 20)),
        cv=3,
    )

    return {
        "PLSRegression": pls,
        "RidgeCV": ridge,
        "StackingEnsemble": stacking,
        "SVR (Linear)": svr,
        "VotingEnsemble": voting,
        "LinearRegression": linear,
        "ElasticNetCV": elastic_net,
        "MARS (Splines+Ridge)": mars,
        "PCR (PCA+OLS)": pcr,
        "LassoCV": lasso,
        "RandomForest": rf,
        "GradientBoosting": gb,
        "KNN": knn,
    }


def make_pipeline(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def compute_metrics(actual, predicted, team_ids):
    # .ravel() flattens 2D output arrays returned by models like PLSRegression
    actual_arr = np.asarray(actual, dtype=float).ravel()
    pred_arr = np.asarray(predicted, dtype=float).ravel()

    act_ranks = pd.Series(actual_arr).rank(ascending=False, method="average").to_numpy()
    pred_ranks = pd.Series(pred_arr).rank(ascending=False, method="average").to_numpy()

    if len(act_ranks) < 2 or pd.Series(pred_ranks).nunique() < 2:
        spearman = float("nan")
    else:
        spearman = float(pd.Series(act_ranks).corr(pd.Series(pred_ranks), method="pearson"))

    rank_mae = float(np.mean(np.abs(act_ranks - pred_ranks)))
    mae = float(mean_absolute_error(actual_arr, pred_arr))
    mse = float(mean_squared_error(actual_arr, pred_arr))
    rmse = float(np.sqrt(mse))

    mean_y = float(np.mean(actual_arr))
    if mean_y != 0:
        cv_pct = float((rmse / mean_y) * 100.0)
    else:
        cv_pct = float("nan")

    return {
        "spearman": spearman,
        "rank_mae": rank_mae,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "cv_pct": cv_pct,
        "actuals": actual_arr,
        "predictions": pred_arr,
        "actual_ranks": act_ranks,
        "predicted_ranks": pred_ranks,
        "team_ids": np.asarray(team_ids, dtype=str)
    }


def evaluate_feature_combinations_grid(ranking_data, window_size=DEFAULT_WINDOW_SIZE, model_name="RidgeCV"):
    combinations = get_all_feature_combinations()
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]

    base_estimator = get_model_suite()[model_name]
    rows = []

    for combo_name, feature_list in combinations.items():
        spearmans = []
        rank_maes = []
        maes = []

        for ty in test_years:
            train_df = ranking_data[ranking_data["year"] < ty]
            test_df = ranking_data[ranking_data["year"] == ty]

            pipe = make_pipeline(clone(base_estimator))
            pipe.fit(train_df[feature_list], train_df[TARGET_COLUMN])
            preds = pipe.predict(test_df[feature_list])

            m = compute_metrics(test_df[TARGET_COLUMN], preds, test_df["tmID"])
            spearmans.append(m["spearman"])
            rank_maes.append(m["rank_mae"])
            maes.append(m["mae"])

        rows.append({
            "combination": combo_name,
            "n_features": len(feature_list),
            "features": ", ".join(feature_list),
            "mean_spearman": float(np.mean(spearmans)),
            "mean_rank_mae": float(np.mean(rank_maes)),
            "mean_mae": float(np.mean(maes))
        })

    result_df = pd.DataFrame(rows).sort_values("mean_spearman", ascending=False).reset_index(drop=True)
    return result_df


def append_fold_records(by_season_records, detailed_records, season, alg_name, detailed_name, m_train, m_test, fit_ms, predict_ms):
    by_season_records.append({
        "season": season,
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
        "predict_time_ms": predict_ms
    })

    for i in range(len(m_test["team_ids"])):
        detailed_records.append({
            "year": season,
            "tmID": m_test["team_ids"][i],
            "algorithm": detailed_name,
            "actual_PtsPct": m_test["actuals"][i],
            "predicted_PtsPct": m_test["predictions"][i],
            "actual_rank": m_test["actual_ranks"][i],
            "predicted_rank": m_test["predicted_ranks"][i]
        })


def walk_forward_algorithm_benchmark(ranking_data, feature_list, window_size=DEFAULT_WINDOW_SIZE):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]
    models = get_model_suite()

    detailed_records = []
    by_season_records = []

    for ty in test_years:
        train_df = ranking_data[ranking_data["year"] < ty]
        test_df = ranking_data[ranking_data["year"] == ty]

        y_train = train_df[TARGET_COLUMN].to_numpy()
        y_test = test_df[TARGET_COLUMN].to_numpy()
        team_ids_train = train_df["tmID"].to_numpy()
        team_ids_test = test_df["tmID"].to_numpy()

        b_train_preds = train_df["PtsPct_Lag1"].fillna(train_df[TARGET_COLUMN].mean()).to_numpy()
        b_test_preds = test_df["PtsPct_Lag1"].fillna(train_df[TARGET_COLUMN].mean()).to_numpy()
        b_m_train = compute_metrics(y_train, b_train_preds, team_ids_train)
        b_m_test = compute_metrics(y_test, b_test_preds, team_ids_test)

        append_fold_records(
            by_season_records,
            detailed_records,
            ty,
            "LastSeasonBaseline (Reference)",
            "LastSeasonBaseline",
            b_m_train,
            b_m_test,
            0.0,
            0.0
        )

        for m_name, estimator in models.items():
            pipe = make_pipeline(clone(estimator))

            t0 = time.perf_counter()
            pipe.fit(train_df[feature_list], train_df[TARGET_COLUMN])
            fit_ms = (time.perf_counter() - t0) * 1000.0

            t2 = time.perf_counter()
            preds = pipe.predict(test_df[feature_list])
            predict_ms = (time.perf_counter() - t2) * 1000.0

            train_preds = pipe.predict(train_df[feature_list])
            m_train = compute_metrics(y_train, train_preds, team_ids_train)
            m_test = compute_metrics(y_test, preds, team_ids_test)

            append_fold_records(
                by_season_records,
                detailed_records,
                ty,
                m_name,
                m_name,
                m_train,
                m_test,
                fit_ms,
                predict_ms,
            )

    season_df = pd.DataFrame(by_season_records)
    pred_df = pd.DataFrame(detailed_records)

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
        mean_predict_time_ms=("predict_time_ms", "mean")
    ).reset_index()

    base_row = grouped[grouped["algorithm"] == "LastSeasonBaseline (Reference)"]
    baseline_spearman = base_row["mean_spearman"].values[0]
    baseline_rmae = base_row["mean_rank_mae"].values[0]

    grouped["spearman_gain_vs_baseline"] = grouped["mean_spearman"] - baseline_spearman
    grouped["rank_mae_improvement"] = baseline_rmae - grouped["mean_rank_mae"]

    summary_df = grouped.sort_values("mean_spearman", ascending=False).reset_index(drop=True)
    return {
        "summary": summary_df,
        "season_by_season": season_df,
        "predictions": pred_df,
    }


def build_tuned_estimator(param_name, val, n_features):
    if param_name == "MARS_knots":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("splines", SplineTransformer(n_knots=val, degree=1, knots="quantile", include_bias=False)),
            ("m", RidgeCV(alphas=np.logspace(-2, 3, 20))),
        ])
    if param_name == "PLS_components":
        return Pipeline([("scaler", StandardScaler()), ("m", PLSRegression(n_components=min(val, n_features)))])
    if param_name == "Ridge_alpha":
        return Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=val))])
    if param_name == "KNN_neighbors":
        return Pipeline([("scaler", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=val, weights="distance"))])
    if param_name == "RandomForest_max_depth":
        return RandomForestRegressor(n_estimators=150, max_depth=val, min_samples_leaf=2, random_state=RANDOM_STATE)
    if param_name == "SVR_C":
        return Pipeline([("scaler", StandardScaler()), ("m", SVR(kernel="linear", C=val, epsilon=0.1))])
    return None


def evaluate_hyperparameter_sensitivity(ranking_data, feature_list, window_size=DEFAULT_WINDOW_SIZE):
    years = sorted(ranking_data["year"].unique())
    test_years = years[window_size:]

    tuning_grids = {
        "MARS_knots": [2, 3, 4, 5, 6],
        "PLS_components": [1, 2, 3, 4, 5, 6, 7],
        "Ridge_alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0],
        "KNN_neighbors": [3, 5, 7, 9, 12, 15, 21],
        "RandomForest_max_depth": [2, 3, 4, 6, 8, None],
        "SVR_C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
    }

    records = []
    req_cols = list(feature_list) + [TARGET_COLUMN]

    for param_name, values in tuning_grids.items():
        for val in values:
            test_spears = []
            train_spears = []
            test_rmaes = []

            for ty in test_years:
                tr = ranking_data[ranking_data["year"] < ty].dropna(subset=req_cols)
                te = ranking_data[ranking_data["year"] == ty].dropna(subset=req_cols)

                model = build_tuned_estimator(param_name, val, len(feature_list))
                if model is None:
                    continue

                model.fit(tr[feature_list], tr[TARGET_COLUMN])
                tr_preds = model.predict(tr[feature_list])
                te_preds = model.predict(te[feature_list])

                m_tr = compute_metrics(tr[TARGET_COLUMN], tr_preds, tr["tmID"])
                m_te = compute_metrics(te[TARGET_COLUMN], te_preds, te["tmID"])

                train_spears.append(m_tr["spearman"])
                test_spears.append(m_te["spearman"])
                test_rmaes.append(m_te["rank_mae"])

            records.append({
                "model_parameter": param_name,
                "param_value": str(val),
                "mean_train_spearman": float(np.mean(train_spears)),
                "mean_test_spearman": float(np.mean(test_spears)),
                "overfit_gap": float(np.mean(train_spears) - np.mean(test_spears)),
                "mean_test_rank_mae": float(np.mean(test_rmaes))
            })

    return pd.DataFrame(records)


def get_time_window_configs():
    return [
        {"name": "Exp 1995+ (2002-09)", "start_year": 1995, "rolling_window": None, "min_test_year": 2002},
        {"name": "Exp 1990+ (2002-09)", "start_year": 1990, "rolling_window": None, "min_test_year": 2002},
        {"name": "Exp 1983+ (2002-09)", "start_year": 1983, "rolling_window": None, "min_test_year": 2002},
        {"name": "Exp 1975+ (2002-09)", "start_year": 1975, "rolling_window": None, "min_test_year": 2002},
        {"name": "Roll 7y (2002-09)", "start_year": 1983, "rolling_window": 7, "min_test_year": 2002},
        {"name": "Roll 10y (2002-09)", "start_year": 1983, "rolling_window": 10, "min_test_year": 2002},
        {"name": "Roll 15y (2002-09)", "start_year": 1983, "rolling_window": 15, "min_test_year": 2002},
        {"name": "Exp 1983+ W15 (1998-09)", "start_year": 1983, "rolling_window": None, "min_test_year": 1998},
        {"name": "Exp 1983+ W7 (1990-09)", "start_year": 1983, "rolling_window": None, "min_test_year": 1990},
    ]


def _slice_window_train(ranking_data, test_year, rolling_window):
    tr_df = ranking_data[ranking_data["year"] < test_year]
    if rolling_window is not None:
        recent_years = sorted(tr_df["year"].unique())[-rolling_window:]
        tr_df = tr_df[tr_df["year"].isin(recent_years)]
    return tr_df


def safe_wilcoxon(diff_values):
    if len(diff_values) < 5:
        return np.nan
    try:
        _, p_val = stats.wilcoxon(diff_values, alternative="greater")
    except Exception:
        return np.nan
    if np.isfinite(p_val):
        return float(p_val)
    return np.nan


def evaluate_time_windows(cleaned_datasets, feature_list):
    configs = get_time_window_configs()
    model_suite = get_model_suite()
    model_names = [
        "VotingEnsemble",
        "StackingEnsemble",
        "MARS (Splines+Ridge)",
        "RidgeCV",
        "PLSRegression",
        "SVR (Linear)",
        "RandomForest",
    ]

    records = []
    for cfg in configs:
        ranking_data = build_ranking_dataset(cleaned_datasets, start_year=cfg["start_year"], verbose=False)
        all_years = sorted(ranking_data["year"].unique())

        test_years = []
        for yr in all_years:
            if yr >= cfg["min_test_year"]:
                test_years.append(yr)

        test_period = f"{int(min(test_years))}-{int(max(test_years))}"
        train_row_counts = []
        base_spears = []
        base_rmaes = []

        for ty in test_years:
            tr_df = _slice_window_train(ranking_data, ty, cfg["rolling_window"])
            te_df = ranking_data[ranking_data["year"] == ty]
            train_row_counts.append(len(tr_df))

            base_preds = te_df["PtsPct_Lag1"].fillna(tr_df[TARGET_COLUMN].mean()).to_numpy()
            bm = compute_metrics(te_df[TARGET_COLUMN].to_numpy(), base_preds, te_df["tmID"].to_numpy())
            base_spears.append(bm["spearman"])
            base_rmaes.append(bm["rank_mae"])

        mean_train_rows = float(np.mean(train_row_counts))
        mean_base_sp = float(np.mean(base_spears))
        mean_base_rmae = float(np.mean(base_rmaes))

        for m_name in model_names:
            estimator = model_suite[m_name]
            alg_spears = []
            alg_rmaes = []

            for ty in test_years:
                tr_df = _slice_window_train(ranking_data, ty, cfg["rolling_window"])
                te_df = ranking_data[ranking_data["year"] == ty]

                pipe = make_pipeline(clone(estimator))
                pipe.fit(tr_df[feature_list], tr_df[TARGET_COLUMN])
                preds = pipe.predict(te_df[feature_list])

                m_te = compute_metrics(te_df[TARGET_COLUMN].to_numpy(), preds, te_df["tmID"].to_numpy())
                alg_spears.append(m_te["spearman"])
                alg_rmaes.append(m_te["rank_mae"])

            diff_sp = np.asarray(alg_spears) - np.asarray(base_spears)
            w_p = safe_wilcoxon(diff_sp)

            records.append({
                "setup": cfg["name"],
                "start_year": cfg["start_year"],
                "rolling_window": str(cfg["rolling_window"]),
                "test_period": test_period,
                "n_test_seasons": len(test_years),
                "mean_train_rows": mean_train_rows,
                "algorithm": m_name,
                "mean_spearman": float(np.mean(alg_spears)),
                "baseline_spearman": mean_base_sp,
                "spearman_gain": float(np.mean(alg_spears) - mean_base_sp),
                "mean_rank_mae": float(np.mean(alg_rmaes)),
                "baseline_rank_mae": mean_base_rmae,
                "wilcoxon_p_value": w_p,
            })

        print(f"  Completed window: {cfg['name']}", flush=True)

    return pd.DataFrame(records)
