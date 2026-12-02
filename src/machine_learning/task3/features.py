import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error


TARGET_PIM = "PIM"
ID_COLUMNS_PIM = ["playerID", "year", "tmID", "pos_group"]

# Pre-season physical & positional features available for ALL players (including cold-start rookies)
COLD_START_FEATURES = [
    "is_defense",
    "is_goalie",
    "is_center",
    "shoot_R",
    "age",
    "height",
    "weight",
    "bmi",
    "Pos_Prev_Mean",
    "Pos_Prev_Rate",
    "League_Prev_PIM_PG",
]

CANDIDATE_PIM_FEATURES = COLD_START_FEATURES + [
    "Career_Seasons",
    "has_history",
    "Prior_LadyByng",
    "Prior_Awards",
    "n_stints_Lag1",
    "PIM_Lag1",
    "PIM_Lag2",
    "PIM_Avg2",
    "PIM_Weighted3Y",
    "PIM_Trend",
    "pim_pg_Lag1",
    "PIM_PG_W3",
    "PIM_PG_Trend",
    "GP_Lag1",
    "GP_Avg2",
    "GP_W3",
    "pts_pg_Lag1",
    "g_pg_Lag1",
    "sog_pg_Lag1",
    "pm_pg_Lag1",
    "PostGP_Lag1",
    "PostPIM_Lag1",
    "Team_PIM_PG_Lag1",
    "Team_PtsPct_Lag1",
    "Rate3_x_GP1",
    "Rate3_x_GP2",
]


def _aggregate_scoring_stints(scoring):
    sc = scoring.copy()
    num_cols = [
        "year", "GP", "G", "A", "Pts", "PIM", "SOG", "+/-",
        "PPG", "PPA", "SHG", "SHA", "GWG", "PostGP", "PostPIM",
    ]
    for col in num_cols:
        if col in sc.columns:
            sc[col] = pd.to_numeric(sc[col], errors="coerce")

    sc = sc.dropna(subset=["playerID", "year", "GP", "PIM"]).copy()
    sc = sc[sc["GP"] > 0].copy()

    # Primary team and position come from the stint with the most games played
    main_row = (
        sc.sort_values(["playerID", "year", "GP"], ascending=[True, True, False])
        .drop_duplicates(["playerID", "year"])[["playerID", "year", "pos", "tmID"]]
    )

    agg_dict = {
        "GP": ("GP", "sum"),
        "G": ("G", "sum"),
        "A": ("A", "sum"),
        "Pts": ("Pts", "sum"),
        "PIM": ("PIM", "sum"),
        "n_stints": ("stint", "nunique"),
    }
    optional_sums = {
        "SOG": "SOG",
        "PlusMinus": "+/-",
        "PPG": "PPG",
        "SHG": "SHG",
        "PostGP": "PostGP",
        "PostPIM": "PostPIM",
    }
    for out_col, src_col in optional_sums.items():
        if src_col in sc.columns:
            agg_dict[out_col] = (src_col, "sum")

    agg = sc.groupby(["playerID", "year"], as_index=False).agg(**agg_dict)
    agg = agg.merge(main_row, on=["playerID", "year"], how="left")
    return agg


def _attach_master_metadata(agg, master):
    keep_cols = ["playerID", "pos", "birthYear", "height", "weight", "shootCatch", "firstName", "lastName"]
    avail = [c for c in keep_cols if c in master.columns]
    m_sub = master[avail].drop_duplicates("playerID").rename(columns={"pos": "pos_m"})
    for col in ["birthYear", "height", "weight"]:
        if col in m_sub.columns:
            m_sub[col] = pd.to_numeric(m_sub[col], errors="coerce")

    df = agg.merge(m_sub, on="playerID", how="left")
    if "firstName" not in df.columns:
        df["firstName"] = ""
    if "lastName" not in df.columns:
        df["lastName"] = ""
    return df


def _append_2010_roster_placeholders(agg):
    roster_2009 = agg[agg["year"] == 2009].copy()
    if roster_2009.empty:
        return agg

    stat_cols = [
        "GP", "G", "A", "Pts", "PIM", "SOG", "PlusMinus",
        "PPG", "SHG", "PostGP", "PostPIM", "n_stints",
    ]
    rows_2010 = roster_2009.copy()
    rows_2010["year"] = 2010
    for col in stat_cols:
        if col in rows_2010.columns:
            rows_2010[col] = np.nan

    return pd.concat([agg, rows_2010], ignore_index=True)


def _compute_prior_award_counts(df, awards):
    if awards is None or awards.empty:
        df["Prior_LadyByng"] = 0.0
        df["Prior_Awards"] = 0.0
        return df

    aw = awards.copy()
    aw["year"] = pd.to_numeric(aw["year"], errors="coerce")
    aw = aw.dropna(subset=["playerID", "year", "award"])

    byng_mask = aw["award"].astype(str).str.contains("Byng", case=False, na=False)
    byng_yrs = aw[byng_mask].groupby("playerID")["year"].apply(list).to_dict()
    all_yrs = aw.groupby("playerID")["year"].apply(list).to_dict()

    prior_byng = []
    prior_all = []
    for pid, yr in zip(df["playerID"], df["year"]):
        y_int = int(yr)
        prior_byng.append(float(sum(1 for ay in byng_yrs.get(pid, []) if ay < y_int)))
        prior_all.append(float(sum(1 for ay in all_yrs.get(pid, []) if ay < y_int)))

    df["Prior_LadyByng"] = prior_byng
    df["Prior_Awards"] = prior_all
    return df


def build_pim_dataset(cleaned, start_year=1995, include_2010=False, verbose=True):
    scoring = cleaned["Scoring"].copy()
    master = cleaned["Master"].copy()
    teams = cleaned["Teams"].copy()
    awards = cleaned.get("AwardsPlayers")

    agg = _aggregate_scoring_stints(scoring)
    agg = _attach_master_metadata(agg, master)

    if include_2010:
        agg = _append_2010_roster_placeholders(agg)

    pos_use = agg["pos_m"].fillna(agg["pos"]).astype(str) if "pos_m" in agg.columns else agg["pos"].astype(str)
    agg["pos_group"] = np.where(
        pos_use.str.startswith("G"),
        "G",
        np.where(pos_use.str.startswith("D"), "D", "F"),
    )
    agg["is_defense"] = (agg["pos_group"] == "D").astype(float)
    agg["is_goalie"] = (agg["pos_group"] == "G").astype(float)
    agg["is_center"] = (pos_use == "C").astype(float)
    agg["shoot_R"] = (agg["shootCatch"].astype(str) == "R").astype(float)

    agg["age"] = agg["year"] - agg["birthYear"]
    height_m = agg["height"].replace(0, np.nan) * 0.0254
    weight_kg = agg["weight"] * 0.453592
    agg["bmi"] = weight_kg / (height_m ** 2)

    gp_safe = agg["GP"].replace(0, np.nan)
    agg["pim_pg"] = agg["PIM"] / gp_safe
    agg["pts_pg"] = agg["Pts"] / gp_safe
    agg["g_pg"] = agg["G"] / gp_safe
    agg["sog_pg"] = agg["SOG"] / gp_safe if "SOG" in agg.columns else np.nan
    agg["pm_pg"] = agg["PlusMinus"] / gp_safe if "PlusMinus" in agg.columns else np.nan

    tm = teams.copy()
    for col in ["year", "G", "PIM", "Pts"]:
        tm[col] = pd.to_numeric(tm[col], errors="coerce")
    tm["Team_PIM_PG"] = tm["PIM"] / tm["G"].replace(0, np.nan)
    tm["Team_PtsPct"] = tm["Pts"] / (2.0 * tm["G"].replace(0, np.nan))
    agg = agg.merge(tm[["year", "tmID", "Team_PIM_PG", "Team_PtsPct"]], on=["year", "tmID"], how="left")

    agg = _compute_prior_award_counts(agg, awards)

    # Sort chronologically by playerID so all shifts strictly look back to prior NHL seasons
    agg = agg.sort_values(["playerID", "year"]).reset_index(drop=True)
    grp = agg.groupby("playerID")

    agg["Career_Seasons"] = grp.cumcount().astype(float)
    agg["year_gap1"] = agg["year"] - grp["year"].shift(1)
    agg["has_history"] = ((agg["Career_Seasons"] > 0) & (agg["year_gap1"] <= 2)).astype(float)

    lag1_cols = [
        "PIM", "GP", "pim_pg", "pts_pg", "g_pg", "sog_pg", "pm_pg",
        "PostGP", "PostPIM", "Team_PIM_PG", "Team_PtsPct", "n_stints",
    ]
    for col in lag1_cols:
        if col in agg.columns:
            agg[f"{col}_Lag1"] = grp[col].shift(1)
        else:
            agg[f"{col}_Lag1"] = np.nan

    for col in ["PIM", "GP", "pim_pg", "pts_pg"]:
        agg[f"{col}_Lag2"] = grp[col].shift(2)
        agg[f"{col}_Lag3"] = grp[col].shift(3)

    gp_sum3 = agg[["GP_Lag1", "GP_Lag2", "GP_Lag3"]].sum(axis=1, min_count=1)
    pim_sum3 = agg[["PIM_Lag1", "PIM_Lag2", "PIM_Lag3"]].sum(axis=1, min_count=1)
    agg["PIM_PG_W3"] = pim_sum3 / gp_sum3.replace(0, np.nan)
    agg["PIM_Avg2"] = agg[["PIM_Lag1", "PIM_Lag2"]].mean(axis=1)
    agg["GP_Avg2"] = agg[["GP_Lag1", "GP_Lag2"]].mean(axis=1)

    pim2_fill = agg["PIM_Lag2"].fillna(agg["PIM_Lag1"])
    pim3_fill = agg["PIM_Lag3"].fillna(pim2_fill)
    agg["PIM_Weighted3Y"] = 0.6 * agg["PIM_Lag1"] + 0.3 * pim2_fill + 0.1 * pim3_fill

    gp2_fill = agg["GP_Lag2"].fillna(agg["GP_Lag1"])
    gp3_fill = agg["GP_Lag3"].fillna(gp2_fill)
    agg["GP_W3"] = 0.6 * agg["GP_Lag1"] + 0.3 * gp2_fill + 0.1 * gp3_fill

    agg["PIM_Trend"] = agg["PIM_Lag1"] - agg["PIM_Lag2"]
    agg["PIM_PG_Trend"] = agg["pim_pg_Lag1"] - agg["pim_pg_Lag2"]
    agg["Rate3_x_GP1"] = agg["PIM_PG_W3"] * agg["GP_Lag1"]
    agg["Rate3_x_GP2"] = agg["PIM_PG_W3"] * agg["GP_Avg2"]

    # Macro positional and league benchmarks shifted strictly from the previous played NHL season
    pm = (
        agg.groupby(["pos_group", "year"], as_index=False)
        .agg(pos_mean=("PIM", "mean"), pos_rate=("pim_pg", "mean"))
        .sort_values(["pos_group", "year"])
    )
    pm["Pos_Prev_Mean"] = pm.groupby("pos_group")["pos_mean"].shift(1)
    pm["Pos_Prev_Rate"] = pm.groupby("pos_group")["pos_rate"].shift(1)
    agg = agg.merge(pm[["pos_group", "year", "Pos_Prev_Mean", "Pos_Prev_Rate"]], on=["pos_group", "year"], how="left")

    skaters_only = agg[agg["pos_group"] != "G"]
    lg_yr = (
        skaters_only.groupby("year", as_index=False)
        .agg(lg_pim=("PIM", "sum"), lg_gp=("GP", "sum"))
        .sort_values("year")
    )
    lg_yr["lg_pim_pg"] = lg_yr["lg_pim"] / lg_yr["lg_gp"].replace(0, np.nan)
    lg_yr["League_Prev_PIM_PG"] = lg_yr["lg_pim_pg"].shift(1)
    agg = agg.merge(lg_yr[["year", "League_Prev_PIM_PG"]], on="year", how="left")

    result = agg[agg["year"] >= int(start_year)].copy()
    if not include_2010:
        result = result[result["year"] <= 2009].copy()
    result = result.sort_values(["year", "playerID"]).reset_index(drop=True)

    if verbose:
        hist_rows = result[result["year"] <= 2009]
        n_sk = int((hist_rows["pos_group"] != "G").sum())
        n_gl = int((hist_rows["pos_group"] == "G").sum())
        n_rk = int(((hist_rows["pos_group"] != "G") & (hist_rows["has_history"] == 0)).sum())
        print("=== Task 3 Player PIM Dataset Summary ===")
        print(
            f"Seasons: {int(hist_rows['year'].min())}-{int(hist_rows['year'].max())} | "
            f"Rows: {len(hist_rows):,} (Skaters: {n_sk:,}, Goalies: {n_gl:,}, Cold-Start Rookies: {n_rk:,})"
        )

    return result


def select_pim_features_filter_and_wrapper(pim_df, first_test_year=2000, top_k_filter=24):
    # Pre-test pool prevents future test-season leakage into feature selection
    train_pool = pim_df[pim_df["year"] < first_test_year].copy()
    y_pool = train_pool[TARGET_PIM].to_numpy()

    filter_rows = []
    for feat in CANDIDATE_PIM_FEATURES:
        sub = train_pool[[feat, TARGET_PIM]].dropna()
        if len(sub) < 50 or sub[feat].nunique() < 2:
            continue
        sp_r, sp_p = stats.spearmanr(sub[feat], sub[TARGET_PIM])
        filled = train_pool[[feat]].fillna(train_pool[feat].median()).to_numpy()
        mi = float(mutual_info_regression(filled, y_pool, random_state=42)[0])
        filter_rows.append({
            "feature": feat,
            "n_non_null": int(len(sub)),
            "spearman_corr": float(sp_r),
            "abs_spearman": float(abs(sp_r)),
            "spearman_p_value": float(sp_p),
            "mutual_info": mi,
            "filter_score": float(0.6 * abs(sp_r) + 0.4 * min(mi, 1.0)),
        })

    filter_df = pd.DataFrame(filter_rows).sort_values("filter_score", ascending=False).reset_index(drop=True)

    # Progressive nested wrapper evaluation over internal pre-test validation seasons
    pool_years = sorted(train_pool["year"].unique())
    inner_val_years = pool_years[-2:] if len(pool_years) >= 4 else pool_years[-1:]

    candidate_groups = [
        ("Group_01: Pos & Physical Only", COLD_START_FEATURES),
        ("Group_02: + Lag1 PIM & GP", COLD_START_FEATURES + ["has_history", "Career_Seasons", "PIM_Lag1", "GP_Lag1", "pim_pg_Lag1"]),
        ("Group_03: + Multi-Season History (Avg2 & W3)", COLD_START_FEATURES + ["has_history", "Career_Seasons", "PIM_Lag1", "PIM_Lag2", "PIM_Avg2", "PIM_Weighted3Y", "PIM_Trend", "pim_pg_Lag1", "PIM_PG_W3", "PIM_PG_Trend", "GP_Lag1", "GP_Avg2", "GP_W3", "Rate3_x_GP1", "Rate3_x_GP2"]),
        ("Group_04: + Scoring Role & Playoff Load", COLD_START_FEATURES + ["has_history", "Career_Seasons", "PIM_Lag1", "PIM_Lag2", "PIM_Avg2", "PIM_Weighted3Y", "PIM_Trend", "pim_pg_Lag1", "PIM_PG_W3", "PIM_PG_Trend", "GP_Lag1", "GP_Avg2", "GP_W3", "Rate3_x_GP1", "Rate3_x_GP2", "pts_pg_Lag1", "g_pg_Lag1", "sog_pg_Lag1", "pm_pg_Lag1", "PostGP_Lag1", "PostPIM_Lag1", "n_stints_Lag1"]),
        ("Group_05: Full Engineered Suite (+ Team & Awards)", CANDIDATE_PIM_FEATURES),
        ("Group_06: Top-K Filter Pruned", filter_df["feature"].head(top_k_filter).tolist()),
    ]

    wrapper_rows = []
    for grp_name, feat_list in candidate_groups:
        uniq_feats = list(dict.fromkeys([f for f in feat_list if f in pim_df.columns]))
        yt, yp = [], []
        for vy in inner_val_years:
            tr = train_pool[train_pool["year"] < vy]
            va = train_pool[train_pool["year"] == vy]
            model = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=120, max_depth=5, learning_rate=0.05, min_samples_leaf=20, random_state=42
            )
            model.fit(tr[uniq_feats], tr[TARGET_PIM])
            preds = np.clip(model.predict(va[uniq_feats]), 0.0, None)
            yt.extend(va[TARGET_PIM].tolist())
            yp.extend(preds.tolist())

        mae = float(mean_absolute_error(yt, yp))
        sp = float(stats.spearmanr(yt, yp)[0])
        wrapper_rows.append({
            "feature_group": grp_name,
            "n_features": len(uniq_feats),
            "features": ", ".join(uniq_feats),
            "val_mae": mae,
            "val_spearman": sp,
        })

    wrapper_df = pd.DataFrame(wrapper_rows).sort_values("val_mae", ascending=True).reset_index(drop=True)
    selected = [f.strip() for f in str(wrapper_df.iloc[0]["features"]).split(",")]

    return {
        "selected_features": selected,
        "filter_table": filter_df,
        "wrapper_table": wrapper_df,
    }
