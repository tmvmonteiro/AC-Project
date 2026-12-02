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

from task3.features import CANDIDATE_PIM_FEATURES, COLD_START_FEATURES, TARGET_PIM, build_pim_dataset
from task3.train import (
    _compute_baseline_predictions,
    compute_pim_metrics,
)


PIM_BASELINE_NAME = "Avg2YrBaseline (Reference)"


def compute_pim_statistical_tests(season_df, baseline_name=PIM_BASELINE_NAME):
    base_rows = season_df[season_df["algorithm"] == baseline_name].sort_values("season")
    if base_rows.empty:
        return pd.DataFrame()

    algorithms = [alg for alg in season_df["algorithm"].unique() if alg != baseline_name]
    records = []
    for alg in algorithms:
        alg_rows = season_df[season_df["algorithm"] == alg].sort_values("season")
        merged = alg_rows.merge(base_rows, on="season", suffixes=("_alg", "_base"))
        if len(merged) < 5:
            continue

        mae_alg = merged["mae_alg"].to_numpy()
        mae_base = merged["mae_base"].to_numpy()
        sp_alg = merged["spearman_alg"].to_numpy()
        sp_base = merged["spearman_base"].to_numpy()

        diff_mae = mae_base - mae_alg
        diff_sp = sp_alg - sp_base

        try:
            _, w_p = stats.wilcoxon(diff_mae, alternative="greater")
        except Exception:
            w_p = np.nan

        try:
            _, t_p = stats.ttest_rel(mae_base, mae_alg, alternative="greater")
        except Exception:
            t_p = np.nan

        w_out = float(w_p) if np.isfinite(w_p) else np.nan
        t_out = float(t_p) if np.isfinite(t_p) else np.nan

        records.append({
            "algorithm": alg,
            "n_seasons": len(merged),
            "mean_mae": float(np.mean(mae_alg)),
            "baseline_mae": float(np.mean(mae_base)),
            "mae_reduction": float(np.mean(diff_mae)),
            "mean_spearman": float(np.mean(sp_alg)),
            "spearman_gain": float(np.mean(diff_sp)),
            "wilcoxon_p_value": w_out,
            "t_p_value": t_out,
            "statistically_significant_005": bool(np.isfinite(w_p) and w_p < 0.05),
        })

    return pd.DataFrame(records).sort_values("mae_reduction", ascending=False).reset_index(drop=True)


def compute_pim_ablation_study(pim_df, first_test_year=2000):
    years = sorted(pim_df["year"].unique())
    test_years = [int(y) for y in years if y >= first_test_year]

    stages = [
        ("Step 0: Avg 2-Yr Heuristic + Pos Fallback", [], "avg2_base", "Simple 2-year average with positional fallback"),
        ("Step 1: Physical & Position ML (GB)", list(COLD_START_FEATURES), "gb", "Size, age, handedness & macro climate"),
        ("Step 2: + Player PIM & GP Lag History", list(COLD_START_FEATURES) + ["has_history", "Career_Seasons", "PIM_Lag1", "PIM_Lag2", "PIM_Avg2", "PIM_Weighted3Y", "PIM_Trend", "pim_pg_Lag1", "PIM_PG_W3", "PIM_PG_Trend", "GP_Lag1", "GP_Avg2", "GP_W3", "Rate3_x_GP1", "Rate3_x_GP2"], "gb", "Multi-season rate & volume persistence"),
        ("Step 3: + Scoring Role, Team & Awards", list(CANDIDATE_PIM_FEATURES), "gb", "Offense/role trade-off, team discipline & Lady Byng"),
    ]

    records = []
    prev_mae = None

    for stage_name, feats, mode, rationale in stages:
        maes, rmses, sps, vet_maes, rook_maes = [], [], [], [], []
        for ty in test_years:
            tr = pim_df[pim_df["year"] < ty]
            te = pim_df[pim_df["year"] == ty]
            global_mean = float(tr[TARGET_PIM].mean())

            if mode == "avg2_base":
                preds = _compute_baseline_predictions(te, global_mean)["Avg2YrBaseline (Reference)"]
            else:
                mod = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=42)),
                ])
                mod.fit(tr[feats], tr[TARGET_PIM].to_numpy())
                preds = np.clip(mod.predict(te[feats]), 0.0, None)

            m = compute_pim_metrics(te[TARGET_PIM], preds, te["pos_group"], te["has_history"])
            maes.append(m["mae"])
            rmses.append(m["rmse"])
            sps.append(m["spearman"])
            vet_maes.append(m["mae_vet_skater"])
            rook_maes.append(m["mae_rookie_skater"])

        cur_mae = float(np.mean(maes))
        step_red = 0.0 if prev_mae is None else (prev_mae - cur_mae)
        prev_mae = cur_mae

        records.append({
            "ablation_stage": stage_name,
            "n_features": len(feats),
            "mean_mae": cur_mae,
            "mae_step_reduction": step_red,
            "mean_rmse": float(np.mean(rmses)),
            "mean_spearman": float(np.mean(sps)),
            "mean_mae_vet": float(np.mean(vet_maes)),
            "mean_mae_rookie": float(np.mean(rook_maes)),
            "domain_rationale": rationale,
        })

    return pd.DataFrame(records)


def compute_pim_importance_and_whitebox(pim_df, feature_list):
    X = pim_df[feature_list].copy()
    y = pim_df[TARGET_PIM].to_numpy()

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_imp = imp.fit_transform(X)
    X_scaled = sc.fit_transform(X_imp)

    ridge = RidgeCV(alphas=np.logspace(-1, 4, 20))
    ridge.fit(X_scaled, y)

    rf = RandomForestRegressor(n_estimators=60, max_depth=8, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=42)
    rf.fit(X_imp, y)

    gb = GradientBoostingRegressor(
        n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=42
    )
    gb.fit(X_imp, y)
    perm = permutation_importance(gb, X_imp, y, scoring="neg_mean_absolute_error", n_repeats=8, random_state=42)

    dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=120, random_state=42)
    dt.fit(X_imp, y)
    tree_rules = export_text(dt, feature_names=list(feature_list))

    domain_map = {
        "PIM_PG_W3": "Weighted 3-season penalty rate (strongest stability anchor)",
        "pim_pg_Lag1": "Prior-season penalty rate per game",
        "PIM_Lag1": "Prior-season total PIM carryover",
        "PIM_Avg2": "2-year smoothed PIM carryover",
        "GP_W3": "Expected games played persistence (durability / role)",
        "GP_Lag1": "Prior-season games played",
        "Rate3_x_GP1": "Expected PIM = 3-yr rate x prior games",
        "weight": "Heavier skaters accrue more physical infractions",
        "pts_pg_Lag1": "Higher-scoring skill players take fewer penalties",
        "is_goalie": "Goalies average ~4 PIM/season (separate regime)",
        "is_defense": "Defensemen take slightly more PIM than forwards",
        "Team_PIM_PG_Lag1": "Prior team physicality / coaching culture",
        "Prior_LadyByng": "Gentlemanly-play trophy winners take fewer PIM",
        "has_history": "Distinguishes returning NHLers from cold-start rookies",
    }

    rows = []
    terms = []
    for i, feat in enumerate(feature_list):
        c_val = float(ridge.coef_[i])
        rf_val = float(rf.feature_importances_[i])
        perm_val = float(perm.importances_mean[i])
        if abs(c_val) >= 1.5:
            terms.append(f"{c_val:+.2f} * z({feat})")
        rows.append({
            "feature": feat,
            "ridge_standardized_coef": c_val,
            "abs_ridge_coef": abs(c_val),
            "perm_mae_increase": perm_val,
            "rf_importance": rf_val,
            "domain_direction": domain_map.get(feat, "Engineered pre-season predictor"),
        })

    imp_df = pd.DataFrame(rows).sort_values("perm_mae_increase", ascending=False).reset_index(drop=True)
    linear_formula = f"Predicted_PIM = {float(ridge.intercept_):.2f} " + " ".join(terms)

    return {
        "importance_df": imp_df,
        "tree_rules": tree_rules,
        "linear_formula": linear_formula,
        "decision_tree": dt,
    }


def compute_pim_subgroup_and_error_analysis(predictions_df, pim_df, best_algorithm="GradientBoosting"):
    sub = predictions_df[predictions_df["algorithm"] == best_algorithm].copy()
    if sub.empty:
        sub = predictions_df[predictions_df["algorithm"] == "RidgeCV"].copy()

    ctx_cols = ["year", "playerID", "firstName", "lastName", "GP", "GP_Lag1", "PIM_Lag1", "PIM_PG_W3", "age"]
    avail = [c for c in ctx_cols if c in pim_df.columns]
    sub = sub.merge(pim_df[avail], on=["year", "playerID"], how="left")

    sub["error"] = sub["predicted_PIM"] - sub["actual_PIM"]
    sub["abs_error"] = np.abs(sub["error"])

    # 1. Subgroup summary
    sub["segment"] = np.where(
        sub["pos_group"] == "G",
        "Goalies (G)",
        np.where(sub["has_history"] == 1, "Returning Skaters (Vet)", "Cold-Start Rookies (No Hist)"),
    )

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
    subgroup_df = pd.DataFrame(seg_rows)

    # 2. Top historical outliers with domain explanation
    outliers = sub.sort_values("abs_error", ascending=False).head(12).copy()
    explanations = []
    for _, r in outliers.iterrows():
        gp = r.get("GP", np.nan)
        gp1 = r.get("GP_Lag1", np.nan)
        pim_act = float(r["actual_PIM"])
        pim_pred = float(r["predicted_PIM"])
        if pd.notna(gp) and pd.notna(gp1) and gp < 25 and gp1 >= 50 and pim_pred > pim_act:
            expl = f"Major injury / shortened season ({int(gp)} GP vs {int(gp1)} GP in T-1) cut PIM volume."
        elif pim_act > pim_pred + 100 and r.get("has_history", 1) == 0:
            expl = "Rookie enforcer breakout (no prior NHL fighting/penalty baseline)."
        elif pim_act > pim_pred + 80:
            expl = "Role escalation / fighting-major surge above historical penalty rate."
        elif pim_pred > pim_act + 80:
            expl = "Role shift / reduced fighting majors or post-2005 rule crackdown."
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

    return subgroup_df, pd.DataFrame(explanations)


def generate_2010_pim_predictions(cleaned, best_features, results_dir, model_name="GradientBoosting"):
    full_df = build_pim_dataset(cleaned, start_year=1995, include_2010=True, verbose=False)
    train_df = full_df[full_df["year"] <= 2009].copy()
    df_2010 = full_df[full_df["year"] == 2010].copy().reset_index(drop=True)

    X_tr = train_df[best_features]
    y_tr = train_df[TARGET_PIM].to_numpy()
    X_2010 = df_2010[best_features]

    if model_name == "RandomForest":
        mod = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=12, max_features=0.4, max_samples=0.6, random_state=42)),
        ])
    elif model_name == "RidgeCV":
        mod = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-1, 4, 20)))])
    elif model_name == "DecisionTree":
        mod = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", DecisionTreeRegressor(max_depth=5, min_samples_leaf=25, random_state=42)),
        ])
    elif model_name == "KNN":
        mod = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", KNeighborsRegressor(n_neighbors=25, weights="distance")),
        ])
    else:
        mod = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=42)),
        ])

    mod.fit(X_tr, y_tr)
    final_pred = np.clip(mod.predict(X_2010), 0.0, None)

    df_2010["predicted_PIM"] = np.round(final_pred, 1)
    df_2010["predicted_PIM_int"] = np.round(final_pred).astype(int)
    df_2010["player_name"] = (df_2010["firstName"].fillna("") + " " + df_2010["lastName"].fillna("")).str.strip()

    out_cols = [
        "playerID", "player_name", "tmID", "pos_group", "age",
        "predicted_PIM", "predicted_PIM_int",
        "PIM_Lag1", "GP_Lag1", "PIM_PG_W3",
    ]
    out_df = df_2010[out_cols].sort_values("predicted_PIM", ascending=False).reset_index(drop=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(results_dir / "predictions_2010_pim.csv", index=False)
    return out_df


def export_pim_reports(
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
):
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_df = bench_results["summary"]
    season_df = bench_results["season_by_season"]
    oof_df = bench_results["predictions"]
    best_hp_df = bench_results["best_hyperparams"]
    imp_df = importance_info["importance_df"]

    feature_info["filter_table"].to_csv(results_dir / "pim_feature_filter.csv", index=False)
    feature_info["wrapper_table"].to_csv(results_dir / "pim_feature_wrapper.csv", index=False)
    summary_df.to_csv(results_dir / "pim_algorithm_comparison.csv", index=False)
    season_df.to_csv(results_dir / "pim_season_by_season.csv", index=False)
    oof_df.to_csv(results_dir / "pim_oof_predictions.csv", index=False)
    if best_hp_df is not None and not best_hp_df.empty:
        best_hp_df.to_csv(results_dir / "pim_best_hyperparameters.csv", index=False)
    sig_df.to_csv(results_dir / "pim_statistical_significance.csv", index=False)
    tuning_df.to_csv(results_dir / "pim_hyperparameter_tuning.csv", index=False)
    imp_df.to_csv(results_dir / "pim_feature_importance.csv", index=False)
    subgroup_df.to_csv(results_dir / "pim_subgroup_performance.csv", index=False)
    outliers_df.to_csv(results_dir / "pim_error_analysis.csv", index=False)
    ablation_df.to_csv(results_dir / "pim_ablation_study.csv", index=False)
    time_windows_df.to_csv(results_dir / "pim_time_windows.csv", index=False)

    with open(results_dir / "pim_whitebox_rules.txt", "w") as f:
        f.write("=== WHITE-BOX RIDGE REGRESSION (STANDARDIZED MAJOR TERMS) ===\n")
        f.write(importance_info["linear_formula"] + "\n\n")
        f.write("=== WHITE-BOX SHALLOW DECISION TREE RULES (DEPTH=3, MIN_LEAF=120) ===\n")
        f.write(importance_info["tree_rules"] + "\n")

    if verbose:
        print("\n=== ALGORITHM BENCHMARK (WALK-FORWARD 2000-2009, ALL NHL PLAYERS) ===")
        cols = [
            "algorithm", "mean_mae", "mean_rmse", "mean_cv_pct",
            "mean_spearman", "mean_bias", "mean_mae_vet", "mean_mae_rookie", "mean_mae_goalie", "mean_fit_time_ms",
        ]
        print(summary_df[cols].round(3).to_string(index=False))

        print("\n=== STATISTICAL SIGNIFICANCE VS AVG2YR BASELINE (MAE REDUCTION) ===")
        print(sig_df[["algorithm", "mae_reduction", "spearman_gain", "wilcoxon_p_value", "t_p_value", "statistically_significant_005"]].round(4).to_string(index=False))

        print("\n=== STEPWISE ABLATION STUDY ===")
        print(ablation_df[["ablation_stage", "n_features", "mean_mae", "mae_step_reduction", "mean_spearman", "mean_mae_vet", "mean_mae_rookie"]].round(3).to_string(index=False))

        print("\n=== SUBGROUP ERROR PROFILE (CHAMPION) ===")
        print(subgroup_df.round(3).to_string(index=False))

        print("\n=== TOP 10 FEATURE IMPORTANCE (PERMUTATION MAE INCREASE) ===")
        print(imp_df[["feature", "perm_mae_increase", "ridge_standardized_coef", "rf_importance"]].head(10).round(4).to_string(index=False))
