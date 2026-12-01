import pandas as pd

TABLES_TO_KEEP = ["Teams", "Coaches", "Scoring", "Master", "TeamsPost", "AwardsCoaches", "AwardsPlayers", "Goalies"]

MASTER_COLUMNS = [
    "playerID",
    "coachID",
    "firstName",
    "lastName",
    "birthYear",
    "height",
    "weight",
    "shootCatch",
    "pos",
    "firstNHL",
    "lastNHL",
]


def filter_existing_columns(df, cols):
    existing = []
    for col in cols:
        if col in df.columns:
            existing.append(col)
    return existing


def keep_nhl(df):
    if "lgID" in df.columns:
        return df[df["lgID"] == "NHL"].copy()
    return df.copy()


def to_numeric(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def drop_missing(df, cols):
    existing = filter_existing_columns(df, cols)
    if len(existing) == 0:
        return df
    return df.dropna(subset=existing)


def fill_zero(df, cols):
    existing = filter_existing_columns(df, cols)
    for col in existing:
        df[col] = df[col].fillna(0)
    return df


def columns_starting_with(df, prefix):
    matched = []
    for col in df.columns:
        if col.startswith(prefix):
            matched.append(col)
    return matched


def clean_teams(df):
    numeric_cols = ["year", "G", "W", "L", "T", "OTL", "Pts", "GF", "GA", "PIM", "BenchMinor", "PPG", "PPC", "SHA", "PKG", "PKC", "SHF", "rank"]
    df = to_numeric(df, numeric_cols)
    return drop_missing(df, ["year", "tmID", "G", "Pts"])


def clean_coaches(df):
    df = df.drop(columns=["notes"], errors="ignore")
    df = to_numeric(df, ["year", "stint", "g", "w", "l", "t", "postg", "postw", "postl", "postt"])
    df = drop_missing(df, ["coachID", "year", "tmID", "g", "w", "l", "t"])
    return fill_zero(df, columns_starting_with(df, "post"))


def clean_scoring(df):
    non_numeric = ["playerID", "tmID", "lgID", "pos"]
    numeric_cols = []
    for col in df.columns:
        if col not in non_numeric:
            numeric_cols.append(col)

    df = to_numeric(df, numeric_cols)
    df = drop_missing(df, ["playerID", "year", "tmID", "GP", "PIM"])
    df = df[df["GP"] > 0].copy()
    return fill_zero(df, columns_starting_with(df, "Post"))


def clean_master(df):
    keep_cols = filter_existing_columns(df, MASTER_COLUMNS)
    df = df[keep_cols].copy()
    df = to_numeric(df, ["birthYear", "height", "weight", "firstNHL", "lastNHL"])
    has_id = df["playerID"].notna() | df["coachID"].notna()
    return df[has_id]


def clean_teams_post(df):
    df = to_numeric(df, ["year", "G", "W", "L", "T", "GF", "GA", "PIM"])
    return drop_missing(df, ["year", "tmID"])


def clean_awards_coaches(df):
    df = df.drop(columns=["note"], errors="ignore")
    df = to_numeric(df, ["year"])
    return drop_missing(df, ["coachID", "award", "year"])


def clean_awards_players(df):
    df = df.drop(columns=["note"], errors="ignore")
    df = to_numeric(df, ["year"])
    return drop_missing(df, ["playerID", "award", "year"])


def clean_goalies(df):
    numeric_cols = ["year", "stint", "GP", "Min", "W", "L", "T/OL", "ENG", "SHO", "GA", "SA"]
    df = to_numeric(df, numeric_cols)
    return drop_missing(df, ["playerID", "year", "tmID", "GP", "Min"])


CLEANERS = {
    "Teams": clean_teams,
    "Coaches": clean_coaches,
    "Scoring": clean_scoring,
    "Master": clean_master,
    "TeamsPost": clean_teams_post,
    "AwardsCoaches": clean_awards_coaches,
    "AwardsPlayers": clean_awards_players,
    "Goalies": clean_goalies
}


def clean_datasets(datasets):
    cleaned = {}
    for name in TABLES_TO_KEEP:
        if name not in datasets:
            print(f"Warning: table '{name}' not found, skipping.")
            continue

        raw_df = datasets[name]

        df = keep_nhl(raw_df).drop_duplicates().copy()
        df = CLEANERS[name](df).reset_index(drop=True)
        cleaned[name] = df

    return cleaned