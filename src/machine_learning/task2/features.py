import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_COACH = "in_season_change"

COACH_CANDIDATE_FEATURES = [
    "PtsPct_Lag1",
    "GoalDiffPerGame_Lag1",
    "GA_PerGame_Lag1",
    "Made_Playoffs_Lag1",
    "Post_G_Lag1",
    "Coach_Awards_Prior",
    "In_Season_Change_Lag1",
    "Tenure_Lag1",
    "Career_Seasons_Lag1",
    "PtsPct_Trend",
    "PDO_Lag1",
]


def _aggregate_coach_seasons(coaches):
    c = coaches.copy()
    c["g"] = pd.to_numeric(c["g"], errors="coerce").fillna(0.0)

    n_coaches = (
        c.groupby(["year", "tmID"])["coachID"]
        .nunique()
        .rename("n_coaches")
        .reset_index()
    )
    main_coach = (
        c.sort_values(["year", "tmID", "g"], ascending=[True, True, False])
        .drop_duplicates(["year", "tmID"])[["year", "tmID", "coachID", "g"]]
        .rename(columns={"coachID": "main_coach", "g": "main_coach_games"})
    )
    agg = main_coach.merge(n_coaches, on=["year", "tmID"], how="inner")

    changes = []
    for count in agg["n_coaches"]:
        if count > 1:
            changes.append(1)
        else:
            changes.append(0)
    agg[TARGET_COACH] = changes
    return agg


def _compute_coach_tenure(df):
    tenures = []
    prev_franch = None
    prev_coach = None
    cnt = 0

    for _, row in df.iterrows():
        if row["franchID"] == prev_franch and row["main_coach"] == prev_coach:
            cnt += 1
        else:
            cnt = 1
        tenures.append(cnt)
        prev_franch = row["franchID"]
        prev_coach = row["main_coach"]

    return tenures


def _count_prior_awards(df, awards):
    award_years_by_coach = {}
    for _, row in awards.iterrows():
        cid = row["coachID"]
        yr = row["year"]
        if pd.isna(cid) or pd.isna(yr):
            continue
        if cid not in award_years_by_coach:
            award_years_by_coach[cid] = []
        award_years_by_coach[cid].append(int(yr))

    counts = []
    for _, row in df.iterrows():
        cid = row["main_coach_Lag1"]
        yr = int(row["year"])
        if pd.isna(cid) or cid not in award_years_by_coach:
            counts.append(0)
            continue
        n_prior = 0
        for aw_yr in award_years_by_coach[cid]:
            if aw_yr < yr:
                n_prior += 1
        counts.append(n_prior)
    return counts


def _add_goalie_and_pdo(teams, goalies, scoring):
    if goalies is not None and "SA" in goalies.columns and "GA" in goalies.columns:
        g_nhl = goalies.copy()
        g_nhl["SA"] = pd.to_numeric(g_nhl["SA"], errors="coerce")
        g_nhl["GA"] = pd.to_numeric(g_nhl["GA"], errors="coerce")
        tm_g = g_nhl.groupby(["year", "tmID"])[["GA", "SA"]].sum().reset_index()
        tm_g["Team_SV_Pct"] = (tm_g["SA"] - tm_g["GA"]) / tm_g["SA"].replace(0, np.nan)
        teams = teams.merge(tm_g[["year", "tmID", "Team_SV_Pct"]], on=["year", "tmID"], how="left")
    else:
        teams["Team_SV_Pct"] = np.nan

    if scoring is not None and "SOG" in scoring.columns:
        sc = scoring.copy()
        sc["SOG"] = pd.to_numeric(sc["SOG"], errors="coerce")
        tm_sog = sc.groupby(["year", "tmID"])["SOG"].sum().rename("Team_SOG").reset_index()
        teams = teams.merge(tm_sog, on=["year", "tmID"], how="left")
    else:
        teams["Team_SOG"] = np.nan

    teams["Shooting_Pct"] = teams["GF"] / teams["Team_SOG"].replace(0, np.nan)
    teams["PDO"] = teams["Shooting_Pct"] + teams["Team_SV_Pct"]
    return teams


def build_coach_change_dataset(cleaned, start_year=1983, verbose=True):
    teams = cleaned["Teams"].copy()
    coaches = cleaned["Coaches"].copy()
    teams_post = cleaned["TeamsPost"].copy()
    awards = cleaned["AwardsCoaches"].copy()
    goalies = cleaned.get("Goalies")
    scoring = cleaned.get("Scoring")

    for col in ["year", "G", "Pts", "GF", "GA"]:
        teams[col] = pd.to_numeric(teams[col], errors="coerce")
    teams = teams.dropna(subset=["year", "tmID", "G", "Pts"]).copy()
    teams = teams[teams["G"] > 0].copy()

    if "franchID" not in teams.columns or teams["franchID"].isna().all():
        teams["franchID"] = teams["tmID"]
    else:
        teams["franchID"] = teams["franchID"].fillna(teams["tmID"])

    teams["PtsPct"] = teams["Pts"] / (2.0 * teams["G"])
    teams["GoalDiffPerGame"] = (teams["GF"] - teams["GA"]) / teams["G"]
    teams["GA_PerGame"] = teams["GA"] / teams["G"]
    if "playoff" in teams.columns:
        teams["Made_Playoffs"] = teams["playoff"].notna().astype(float)
    else:
        teams["Made_Playoffs"] = 0.0

    tp_games = teams_post.groupby(["year", "tmID"])["G"].sum().rename("Post_G").reset_index()
    teams = teams.merge(tp_games, on=["year", "tmID"], how="left")
    teams["Post_G"] = teams["Post_G"].fillna(0.0)

    teams = _add_goalie_and_pdo(teams, goalies, scoring)
    coach_agg = _aggregate_coach_seasons(coaches)

    df = teams.merge(coach_agg, on=["year", "tmID"], how="inner")
    df = df.sort_values(["franchID", "year"]).reset_index(drop=True)

    career = coaches[["coachID", "year"]].drop_duplicates().sort_values(["coachID", "year"])
    career["Career_Seasons"] = career.groupby("coachID").cumcount() + 1
    df = df.merge(
        career.rename(columns={"coachID": "main_coach"}),
        on=["main_coach", "year"],
        how="left",
    )
    df["Tenure"] = _compute_coach_tenure(df)

    # Shift chronologically by franchID so only prior-season info predicts season t
    lag_pairs = [
        ("PtsPct", "PtsPct_Lag1"),
        ("GoalDiffPerGame", "GoalDiffPerGame_Lag1"),
        ("GA_PerGame", "GA_PerGame_Lag1"),
        ("Made_Playoffs", "Made_Playoffs_Lag1"),
        ("Post_G", "Post_G_Lag1"),
        ("Tenure", "Tenure_Lag1"),
        ("Career_Seasons", "Career_Seasons_Lag1"),
        (TARGET_COACH, "In_Season_Change_Lag1"),
        ("main_coach", "main_coach_Lag1"),
        ("PDO", "PDO_Lag1"),
    ]
    for src_col, lag_col in lag_pairs:
        df[lag_col] = df.groupby("franchID")[src_col].shift(1)

    df["PtsPct_Lag2"] = df.groupby("franchID")["PtsPct"].shift(2)
    df["PtsPct_Trend"] = df["PtsPct_Lag1"] - df["PtsPct_Lag2"]
    df["year_gap1"] = df["year"] - df.groupby("franchID")["year"].shift(1)
    df["Coach_Awards_Prior"] = _count_prior_awards(df, awards)

    result = df[(df["year"] >= int(start_year)) & (df["year_gap1"] <= 2)].copy()
    result = result.sort_values(["year", "tmID"]).reset_index(drop=True)

    if verbose:
        pos_cnt = int(result[TARGET_COACH].sum())
        base_rate = float(result[TARGET_COACH].mean())
        print("=== Task 2 Coach Change Dataset Summary ===")
        print(f"Seasons: {int(result['year'].min())}-{int(result['year'].max())} | Rows: {len(result)} | Changes: {pos_cnt} ({base_rate:.1%})")

    return result


def select_features_filter_and_wrapper(coach_df, first_test_year=2000, top_k_filter=6):
    # Filter stage runs strictly on pre-test training years to avoid test leakage
    train_pool = coach_df[coach_df["year"] < first_test_year].copy()
    y_pool = train_pool[TARGET_COACH].to_numpy()

    filter_rows = []
    for feat in COACH_CANDIDATE_FEATURES:
        sub = train_pool[[feat, TARGET_COACH]].dropna()
        raw_auc = roc_auc_score(sub[TARGET_COACH], sub[feat])
        dir_auc = max(raw_auc, 1.0 - raw_auc)

        filled = train_pool[[feat]].fillna(train_pool[feat].median()).to_numpy()
        mi = float(mutual_info_classif(filled, y_pool, random_state=42)[0])

        filter_rows.append({
            "feature": feat,
            "univariate_dir_auc": float(dir_auc),
            "mutual_info": mi,
            "filter_score": float((dir_auc - 0.5) + 2.0 * mi),
        })

    filter_df = pd.DataFrame(filter_rows).sort_values("univariate_dir_auc", ascending=False).reset_index(drop=True)
    filtered_feats = filter_df["feature"].head(top_k_filter).tolist()

    # Wrapper stage evaluates subsets inside an 8-year pre-test temporal window
    pool_years = sorted(train_pool["year"].unique())
    inner_val_years = pool_years[-8:]

    wrapper_rows = []
    min_k = min(5, len(filtered_feats))
    for k in range(min_k, len(filtered_feats) + 1):
        for subset in itertools.combinations(filtered_feats, k):
            feat_list = list(subset)
            yt = []
            yp = []

            for vy in inner_val_years:
                tr = train_pool[train_pool["year"] < vy]
                va = train_pool[train_pool["year"] == vy]

                pipe_lr = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.25, class_weight="balanced", random_state=42)),
                ])
                pipe_rf = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(n_estimators=60, max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=42)),
                ])
                pipe_lr.fit(tr[feat_list], tr[TARGET_COACH])
                pipe_rf.fit(tr[feat_list], tr[TARGET_COACH])
                probs = 0.5 * pipe_lr.predict_proba(va[feat_list])[:, 1] + 0.5 * pipe_rf.predict_proba(va[feat_list])[:, 1]

                yt.extend(va[TARGET_COACH].tolist())
                yp.extend(probs.tolist())

            ap = float(average_precision_score(yt, yp))
            auc = float(roc_auc_score(yt, yp))
            wrapper_rows.append({
                "features": ", ".join(feat_list),
                "n_features": len(feat_list),
                "val_pr_auc": ap,
                "val_roc_auc": auc,
                "combined_score": 0.6 * ap + 0.4 * auc,
            })

    wrapper_df = pd.DataFrame(wrapper_rows).sort_values("combined_score", ascending=False).reset_index(drop=True)
    selected = []
    for f in wrapper_df.iloc[0]["features"].split(","):
        selected.append(f.strip())

    return {
        "selected_features": selected,
        "filter_table": filter_df,
        "wrapper_table": wrapper_df,
    }
