import itertools
import numpy as np
import pandas as pd


TARGET_COLUMN = "target_PtsPct"
ID_COLUMNS = ["tmID", "franchID", "year"]

CANDIDATE_FEATURES = [
    "Pyth_PtsPct_Lag1",
    "SpecialTeams_Index_Lag1",
    "GA_PerGame_Lag1",
    "PDO_Lag1",
    "Team_SV_Pct_Lag1",
    "PIM_PerGame_Lag1",
    "Top3_Pts_Lag1",
    "GoalDiffPerGame_Lag1",
    "Made_Playoffs_Lag1"
]


def add_team_formulas(teams):
    teams["PtsPct"] = teams["Pts"] / (2.0 * teams["G"])

    # k = 2.15 is a standard hockey Pythagorean exponent
    gf = np.maximum(teams["GF"], 1.0)
    ga = np.maximum(teams["GA"], 1.0)
    teams["Pyth_PtsPct"] = (gf ** 2.15) / ((gf ** 2.15) + (ga ** 2.15))
    teams["Pyth_Luck"] = teams["PtsPct"] - teams["Pyth_PtsPct"]
    teams["GoalRatio"] = gf / (gf + ga)

    teams["GoalDiffPerGame"] = (teams["GF"] - teams["GA"]) / teams["G"]
    teams["GA_PerGame"] = teams["GA"] / teams["G"]
    teams["GF_PerGame"] = teams["GF"] / teams["G"]
    teams["PIM_PerGame"] = teams["PIM"] / teams["G"]

    pp_pct = np.where(teams["PPC"] > 0, teams["PPG"] / teams["PPC"], np.nan)
    pk_pct = np.where(teams["PKC"] > 0, 1.0 - (teams["PKG"] / teams["PKC"]), np.nan)
    teams["SpecialTeams_Index"] = pp_pct + pk_pct

    if "playoff" in teams.columns:
        teams["Made_Playoffs"] = teams["playoff"].notna().astype(float)
    else:
        teams["Made_Playoffs"] = 0.0

    return teams


def add_goalie_features(teams, goalies):
    if goalies is None or "SA" not in goalies.columns or "GA" not in goalies.columns:
        teams["Team_SV_Pct"] = np.nan
        return teams

    g_nhl = goalies.copy()
    g_nhl["SA"] = pd.to_numeric(g_nhl["SA"], errors="coerce")
    g_nhl["GA"] = pd.to_numeric(g_nhl["GA"], errors="coerce")

    tm_g = g_nhl.groupby(["year", "tmID"])[["GA", "SA"]].sum().reset_index()
    tm_g["Team_SV_Pct"] = (tm_g["SA"] - tm_g["GA"]) / tm_g["SA"].replace(0, np.nan)

    return teams.merge(tm_g[["year", "tmID", "Team_SV_Pct"]], on=["year", "tmID"], how="left")


def add_scoring_features(teams, scoring):
    if scoring is None or "SOG" not in scoring.columns or "Pts" not in scoring.columns:
        teams["Top3_Pts"] = np.nan
        teams["Team_SOG"] = np.nan
    else:
        sc_nhl = scoring.copy()
        for col in ["Pts", "SOG", "GP"]:
            sc_nhl[col] = pd.to_numeric(sc_nhl[col], errors="coerce")

        top3 = (
            sc_nhl.sort_values(["year", "tmID", "Pts"], ascending=[True, True, False])
            .groupby(["year", "tmID"])
            .head(3)
            .groupby(["year", "tmID"])["Pts"]
            .sum()
            .reset_index()
            .rename(columns={"Pts": "Top3_Pts"})
        )
        tm_sog = (
            sc_nhl.groupby(["year", "tmID"])["SOG"]
            .sum()
            .reset_index()
            .rename(columns={"SOG": "Team_SOG"})
        )
        teams = teams.merge(top3[["year", "tmID", "Top3_Pts"]], on=["year", "tmID"], how="left")
        teams = teams.merge(tm_sog[["year", "tmID", "Team_SOG"]], on=["year", "tmID"], how="left")

    teams["Shooting_Pct"] = teams["GF"] / teams["Team_SOG"].replace(0, np.nan)
    teams["PDO"] = teams["Shooting_Pct"] + teams["Team_SV_Pct"]
    return teams


def add_franchise_lags(teams):
    # Grouping by franchID keeps continuity across team relocations and the 2004 lockout
    teams = teams.sort_values(["franchID", "year"]).reset_index(drop=True)

    cols_to_lag1 = [
        "PtsPct", "Pyth_PtsPct", "Pyth_Luck", "GoalRatio",
        "GoalDiffPerGame", "GA_PerGame", "GF_PerGame", "PIM_PerGame",
        "SpecialTeams_Index", "Team_SV_Pct", "Shooting_Pct", "PDO",
        "Top3_Pts", "Made_Playoffs",
    ]
    for col in cols_to_lag1:
        teams[f"{col}_Lag1"] = teams.groupby("franchID")[col].shift(1)

    teams["PtsPct_Lag2"] = teams.groupby("franchID")["PtsPct"].shift(2)
    teams["PtsPct_Lag3"] = teams.groupby("franchID")["PtsPct"].shift(3)
    teams["PtsPct_Trend"] = teams["PtsPct_Lag1"] - teams["PtsPct_Lag2"]

    lag2_filled = teams["PtsPct_Lag2"].fillna(teams["PtsPct_Lag1"])
    lag3_filled = teams["PtsPct_Lag3"].fillna(lag2_filled)
    teams["PtsPct_Weighted3Y"] = (
        0.6 * teams["PtsPct_Lag1"]
        + 0.3 * lag2_filled
        + 0.1 * lag3_filled
    )
    return teams


def build_ranking_dataset(data, start_year=1995, verbose=True):
    if isinstance(data, pd.DataFrame):
        teams = data.copy()
        goalies = None
        scoring = None
    elif isinstance(data, dict):
        teams = data["Teams"].copy()
        goalies = data.get("Goalies")
        scoring = data.get("Scoring")
    else:
        raise TypeError("data must be a DataFrame or a dict containing 'Teams'.")

    numeric_cols = [
        "year", "G", "W", "L", "T", "OTL", "Pts", "GF", "GA", "PIM",
        "PPG", "PPC", "PKG", "PKC", "SoW",
    ]
    for col in numeric_cols:
        if col in teams.columns:
            teams[col] = pd.to_numeric(teams[col], errors="coerce")

    teams = teams.dropna(subset=["year", "tmID", "G", "Pts"]).copy()
    teams = teams[teams["G"] > 0].copy()

    if "franchID" not in teams.columns or teams["franchID"].isna().all():
        teams["franchID"] = teams["tmID"]
    else:
        teams["franchID"] = teams["franchID"].fillna(teams["tmID"])

    teams = add_team_formulas(teams)
    teams = add_goalie_features(teams, goalies)
    teams = add_scoring_features(teams, scoring)
    teams = add_franchise_lags(teams)

    teams[TARGET_COLUMN] = teams["PtsPct"]
    teams["target_Points"] = teams["Pts"]

    result = teams[teams["year"] >= int(start_year)].copy()
    result = result.sort_values(["year", "tmID"]).reset_index(drop=True)

    if verbose:
        print("=== Feature Engineering Summary ===")
        print(f"Target seasons: {result['year'].min()}-{result['year'].max()}")
        print(f"Team-season examples: {len(result):,}")
        print(f"Teams represented: {result['tmID'].nunique():,}")

    return result


def get_all_feature_combinations():
    combinations = {}
    combo_id = 0

    for k in range(len(CANDIDATE_FEATURES) + 1):
        for subset in itertools.combinations(CANDIDATE_FEATURES, k):
            feature_list = ["PtsPct_Lag1"]
            for feat in subset:
                feature_list.append(feat)
            name = f"Combo_{combo_id:02d} ({len(feature_list)} feats)"
            combinations[name] = feature_list
            combo_id += 1

    return combinations