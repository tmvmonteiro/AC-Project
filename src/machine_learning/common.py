import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

RANDOM_STATE = 42


def fit_and_tune(estimator, param_grid, X_tr, y_tr, cv, scoring):
    """Fit an estimator, tuning hyperparameters via GridSearchCV when a grid is provided."""
    t0 = time.perf_counter()
    if param_grid:
        gs = GridSearchCV(
            clone(estimator),
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        gs.fit(X_tr, y_tr)
        best_model = gs.best_estimator_
        best_params = gs.best_params_
        best_score = float(gs.best_score_)
    else:
        best_model = clone(estimator)
        best_model.fit(X_tr, y_tr)
        best_params = {}
        best_score = np.nan

    fit_ms = (time.perf_counter() - t0) * 1000.0
    return best_model, best_params, best_score, fit_ms


def slice_temporal_window(df, test_year, rolling_window=None, year_col="year"):
    """Slice training rows prior to test_year using either an expanding or rolling window."""
    if rolling_window is not None:
        return df[(df[year_col] < test_year) & (df[year_col] >= test_year - rolling_window)]
    return df[df[year_col] < test_year]


def _safe_wilcoxon(diff, alternative):
    try:
        _, p_val = stats.wilcoxon(diff, alternative=alternative)
        return float(p_val) if np.isfinite(p_val) else np.nan
    except Exception:
        return np.nan


def _safe_ttest_rel(a, b, alternative):
    try:
        _, p_val = stats.ttest_rel(a, b, alternative=alternative)
        return float(p_val) if np.isfinite(p_val) else np.nan
    except Exception:
        return np.nan


def compute_paired_significance(
    season_df,
    baseline_name,
    metric_col,
    higher_is_better=True,
    extra_cols=None,
    season_col="season",
    alg_col="algorithm",
):
    """Run paired Wilcoxon and t-tests per algorithm against a seasonal baseline."""
    base_rows = season_df[season_df[alg_col] == baseline_name].sort_values(season_col)
    if base_rows.empty:
        return pd.DataFrame()

    alternative = "greater" if higher_is_better else "less"
    records = []

    for alg in season_df[alg_col].unique():
        if alg == baseline_name:
            continue
        alg_rows = season_df[season_df[alg_col] == alg].sort_values(season_col)
        merged = alg_rows.merge(base_rows, on=season_col, suffixes=("_alg", "_base"))
        if len(merged) < 5:
            continue

        vals_alg = merged[f"{metric_col}_alg"].to_numpy(dtype=float)
        vals_base = merged[f"{metric_col}_base"].to_numpy(dtype=float)
        diff = (vals_alg - vals_base) if higher_is_better else (vals_base - vals_alg)

        w_p = _safe_wilcoxon(vals_alg - vals_base, alternative=alternative)
        t_p = _safe_ttest_rel(vals_alg, vals_base, alternative=alternative)

        row = {
            "algorithm": alg,
            "n_seasons": int(len(merged)),
            f"mean_{metric_col}": float(np.mean(vals_alg)),
            f"baseline_{metric_col}": float(np.mean(vals_base)),
            "metric_gain": float(np.mean(diff)),
            "wilcoxon_p_value": w_p,
            "t_p_value": t_p,
            "statistically_significant_005": bool(np.isfinite(w_p) and w_p < 0.05),
        }

        if extra_cols:
            for col, mode in extra_cols.items():
                va = merged[f"{col}_alg"].to_numpy(dtype=float)
                vb = merged[f"{col}_base"].to_numpy(dtype=float)
                row[f"mean_{col}"] = float(np.mean(va))
                if mode == "reduction":
                    row[f"baseline_{col}"] = float(np.mean(vb))
                    row[f"{col}_reduction"] = float(np.mean(vb - va))
                elif mode == "gain":
                    row[f"{col}_gain"] = float(np.mean(va - vb))

        records.append(row)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("metric_gain", ascending=False).reset_index(drop=True)


def format_best_hp_row(algorithm, score_col_name, cv_score, best_params, tuning_window, search_time_s):
    """Format a standardized row for *_best_hyperparameters.csv."""
    return {
        "algorithm": algorithm,
        score_col_name: round(float(cv_score), 4) if np.isfinite(cv_score) else np.nan,
        "best_params_json": json.dumps(best_params, sort_keys=True),
        "tuning_window": tuning_window,
        "search_time_s": round(float(search_time_s), 3),
    }


def export_artifacts(results_dir, artifacts):
    """Write DataFrames (.csv) and text reports (.txt) to results_dir."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in artifacts.items():
        path = out_dir / filename
        if isinstance(payload, pd.DataFrame):
            payload.to_csv(path, index=False)
        elif isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
