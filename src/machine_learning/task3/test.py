import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

from common import RANDOM_STATE, compute_paired_significance, export_artifacts
from task3.features import COLD_START_FEATURES, TARGET_PIM, build_pim_dataset
from task3.train import PIM_BASELINE_NAME, _compute_baseline_predictions, compute_pim_metrics


def compute_pim_statistical_tests(season_df, baseline_name=PIM_BASELINE_NAME):
    sig = compute_paired_significance(
        season_df,
        baseline_name=baseline_name,
        metric_col="mae",
        higher_is_better=False,
        extra_cols={"spearman": "gain"},
    )
    if sig.empty:
        return sig
    sig = sig.rename(columns={"metric_gain": "mae_reduction"})
    cols = [
        "algorithm", "n_seasons", "mean_mae", "baseline_mae", "mae_reduction",
        "mean_spearman", "spearman_gain", "wilcoxon_p_value", "t_p_value", "statistically_significant_005",
    ]
    return sig[cols]


def compute_pim_ablation_study(pim_df, first_test_year=2000):
    test_years = [int(y) for y in sorted(pim_df["year"].unique()) if y >= first_test_year]
    history_feats = COLD_START_FEATURES + ["has_history", "PIM_Lag1", "PIM_Avg2", "PIM_PG_W3", "pim_pg_Lag1", "GP_Lag1", "GP_Avg2", "PIM_PG_Trend"]
    context_feats = history_feats + ["Team_PIM_PG_Lag1", "Team_PtsPct_Lag1", "PostPIM_Lag1", "PostGP_Lag1", "Career_Seasons", "Prior_Awards"]

    stages = [
        ("Step 0: Avg2Yr + Position Baseline", [], "Baseline", "2-year historical PIM average with positional fallback"),
        ("Step 1: Cold-Start Physical & Position Only", list(COLD_START_FEATURES), "GB", "Biographical attributes (pos, weight, height, age)"),
        ("Step 2: + Personal Lag & Rate History", history_feats, "GB", "Weighted W3 PIM/GP, GP durability & trend"),
        ("Step 3: + Full Role, Team & Playoff Context", context_feats, "GB", "Adds team physicality, playoff exposure & awards"),
    ]

    rows = []
    prev_mae = None
    for stage_name, feats, mode, rationale in stages:
        maes, rmses, sps, vets, rookies = [], [], [], [], []
        for ty in test_years:
            tr, te = pim_df[pim_df["year"] < ty], pim_df[pim_df["year"] == ty]
            y_tr, y_te = tr[TARGET_PIM].to_numpy(), te[TARGET_PIM].to_numpy()
            if mode == "Baseline":
                sk_mean = float(tr[tr["pos_group"] != "G"][TARGET_PIM].mean())
                preds = _compute_baseline_predictions(te, sk_mean)
            else:
                pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE))])
                pipe.fit(tr[feats], y_tr)
                preds = pipe.predict(te[feats])
            m = compute_pim_metrics(y_te, preds, te["pos_group"], te["has_history"])
            maes.append(m["mae"])
            rmses.append(m["rmse"])
            sps.append(m["spearman"])
            vets.append(m["mae_vet"])
            rookies.append(m["mae_rookie"])

        mean_mae = float(np.mean(maes))
        rows.append({
            "ablation_stage": stage_name,
            "n_features": len(feats),
            "mean_mae": mean_mae,
            "mae_step_reduction": 0.0 if prev_mae is None else prev_mae - mean_mae,
            "mean_rmse": float(np.mean(rmses)),
            "mean_spearman": float(np.mean(sps)),
            "mean_mae_vet": float(np.mean(vets)),
            "mean_mae_rookie": float(np.mean(rookies)),
            "domain_rationale": rationale,
        })
        prev_mae = mean_mae
    return pd.DataFrame(rows)


def compute_pim_importance_and_whitebox(pim_df, feature_list):
    X, y = pim_df[feature_list], pim_df[TARGET_PIM].to_numpy()

    ridge_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-1, 4, 25)))])
    ridge_pipe.fit(X, y)
    coefs = ridge_pipe.named_steps["m"].coef_

    rf_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=15, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE, n_jobs=-1))])
    rf_pipe.fit(X, y)

    X_eval = X.sample(n=min(4000, len(X)), random_state=RANDOM_STATE)
    y_eval = y[X.index.get_indexer(X_eval.index)]
    perm = permutation_importance(rf_pipe, X_eval, y_eval, scoring="neg_mean_absolute_error", n_repeats=5, random_state=RANDOM_STATE)

    imp_df = pd.DataFrame({
        "feature": feature_list,
        "ridge_standardized_coef": coefs,
        "abs_ridge_coef": np.abs(coefs),
        "perm_mae_increase": perm.importances_mean,
        "rf_importance": rf_pipe.named_steps["m"].feature_importances_,
        "domain_direction": np.where(coefs >= 0, "Higher -> More Penalty Minutes", "Higher -> Fewer Penalty Minutes"),
    }).sort_values("perm_mae_increase", ascending=False).reset_index(drop=True)

    dt_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(max_depth=3, min_samples_leaf=40, random_state=RANDOM_STATE))])
    dt_pipe.fit(X, y)
    rules_txt = (
        "=== WHITE-BOX DECISION TREE RULES (PLAYER PIM, Depth=3) ===\n"
        + export_text(dt_pipe.named_steps["m"], feature_names=feature_list, decimals=2)
        + "\n=== WHITE-BOX RIDGE LINEAR EQUATION (Top 12 Standardized) ===\n"
        + f"Intercept (Mean Player PIM): {ridge_pipe.named_steps['m'].intercept_:+.2f}\n"
        + "\n".join(f"  {r['feature']:25s}: {r['ridge_standardized_coef']:+.3f}" for _, r in imp_df.sort_values("abs_ridge_coef", ascending=False).head(12).iterrows())
        + "\n"
    )
    return {"importance_df": imp_df, "rules_text": rules_txt}


def compute_pim_subgroup_and_error_analysis(predictions_df, pim_df, best_algorithm="RandomForest"):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    if sub.empty:
        sub = predictions_df[predictions_df["algorithm"] == "RidgeCV"].copy()

    ctx_cols = [c for c in ["year", "playerID", "firstName", "lastName", "GP", "GP_Lag1", "PIM_Lag1", "PIM_PG_W3", "age"] if c in pim_df.columns]
    sub = sub.merge(pim_df[ctx_cols], on=["year", "playerID"], how="left")
    sub["error"] = sub["predicted_PIM"] - sub["actual_PIM"]
    sub["abs_error"] = np.abs(sub["error"])
    sub["segment"] = np.where(sub["pos_group"] == "G", "Goalies (G)", np.where(sub["has_history"] == 1, "Returning Skaters (Vet)", "Cold-Start Rookies (No Hist)"))

    seg_rows = []
    for seg_name in ["Returning Skaters (Vet)", "Cold-Start Rookies (No Hist)", "Goalies (G)"]:
        g = sub[sub["segment"] == seg_name]
        if g.empty:
            continue
        seg_rows.append({
            "segment": seg_name,
            "n_player_seasons": int(len(g)),
            "share_pct": float(len(g) / len(sub) * 100.0),
            "actual_mean_PIM": float(g["actual_PIM"].mean()),
            "predicted_mean_PIM": float(g["predicted_PIM"].mean()),
            "mae": float(g["abs_error"].mean()),
            "rmse": float(np.sqrt(np.mean(g["error"] ** 2))),
            "bias": float(g["error"].mean()),
            "spearman": float(stats.spearmanr(g["actual_PIM"], g["predicted_PIM"])[0]) if g["actual_PIM"].nunique() > 1 else np.nan,
        })

    outliers = sub.sort_values("abs_error", ascending=False).head(12)
    explanations = []
    for _, r in outliers.iterrows():
        gp, gp1 = r.get("GP", np.nan), r.get("GP_Lag1", np.nan)
        pim_act, pim_pred = float(r["actual_PIM"]), float(r["predicted_PIM"])
        if pd.notna(gp) and pd.notna(gp1) and gp < 25 and gp1 >= 50 and pim_pred > pim_act:
            expl = f"Shortened season ({int(gp)} GP vs {int(gp1)} GP in T-1) reduced PIM volume."
        elif pim_act > pim_pred + 100 and r.get("has_history", 1) == 0:
            expl = "Rookie enforcer breakout (no prior NHL penalty baseline)."
        elif pim_act > pim_pred + 80:
            expl = "Role escalation / fighting-major surge above historical rate."
        elif pim_pred > pim_act + 80:
            expl = "Reduced role / fewer fighting majors than historical rate."
        else:
            expl = "High-variance physical role / misconduct volatility."

        explanations.append({
            "year": int(r["year"]),
            "playerID": str(r["playerID"]),
            "player_name": f"{str(r.get('firstName', '')).strip()} {str(r.get('lastName', '')).strip()}".strip(),
            "tmID": str(r["tmID"]),
            "pos_group": str(r["pos_group"]),
            "has_history": int(r["has_history"]),
            "GP_actual": int(gp) if pd.notna(gp) else -1,
            "PIM_Lag1": float(r["PIM_Lag1"]) if pd.notna(r.get("PIM_Lag1")) else np.nan,
            "actual_PIM": pim_act,
            "predicted_PIM": round(pim_pred, 1),
            "abs_error": round(float(r["abs_error"]), 1),
            "sports_analytics_explanation": expl,
        })

    return pd.DataFrame(seg_rows), pd.DataFrame(explanations)


def generate_2010_pim_predictions(cleaned, best_features, results_dir, model_name="RandomForest"):
    full_df = build_pim_dataset(cleaned, start_year=1995, include_2010=True, verbose=False)
    train_df = full_df[full_df["year"] <= 2009].copy()
    df_2010 = full_df[full_df["year"] == 2010].copy().reset_index(drop=True)

    estimators = {
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=RANDOM_STATE, n_jobs=-1))]),
        "RidgeCV": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-1, 4, 20)))]),
        "DecisionTree": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(max_depth=5, min_samples_leaf=25, random_state=RANDOM_STATE))]),
        "KNN": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=25, weights="distance"))]),
        "GradientBoosting": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=RANDOM_STATE))]),
    }
    mod = estimators.get(model_name, estimators["RandomForest"])
    mod.fit(train_df[best_features], train_df[TARGET_PIM].to_numpy())
    final_pred = np.clip(mod.predict(df_2010[best_features]), 0.0, None)

    df_2010["predicted_PIM"] = np.round(final_pred, 1)
    df_2010["predicted_PIM_int"] = np.round(final_pred).astype(int)
    df_2010["player_name"] = (df_2010["firstName"].fillna("") + " " + df_2010["lastName"].fillna("")).str.strip()

    out_cols = ["playerID", "player_name", "tmID", "pos_group", "age", "predicted_PIM", "predicted_PIM_int", "PIM_Lag1", "GP_Lag1", "PIM_PG_W3"]
    out_df = df_2010[out_cols].sort_values("predicted_PIM", ascending=False).reset_index(drop=True)
    export_artifacts(results_dir, {"predictions_2010_pim.csv": out_df})
    return out_df


def export_pim_reports(feature_info, bench_results, tuning_df, sig_df, importance_info, subgroup_df, error_df, ablation_df, window_df, results_dir, verbose=True):
    artifacts = {
        "pim_feature_filter.csv": feature_info["filter_table"],
        "pim_feature_wrapper.csv": feature_info["wrapper_table"],
        "pim_algorithm_comparison.csv": bench_results["summary"],
        "pim_season_by_season.csv": bench_results["season_by_season"],
        "pim_oof_predictions.csv": bench_results["predictions"],
        "pim_hyperparameter_tuning.csv": tuning_df,
        "pim_statistical_significance.csv": sig_df,
        "pim_feature_importance.csv": importance_info["importance_df"],
        "pim_whitebox_rules.txt": importance_info["rules_text"],
        "pim_subgroup_performance.csv": subgroup_df,
        "pim_error_analysis.csv": error_df,
        "pim_ablation_study.csv": ablation_df,
        "pim_time_windows.csv": window_df,
    }
    if not bench_results["best_hyperparams"].empty:
        artifacts["pim_best_hyperparameters.csv"] = bench_results["best_hyperparams"]
    export_artifacts(results_dir, artifacts)
