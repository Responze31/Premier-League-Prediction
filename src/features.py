import pandas as pd
import numpy as np


def get_res(r):
    """0=home win, 1=away win, 2=draw"""
    if r.hg > r.ag:
        return 0
    elif r.hg < r.ag:
        return 1
    else:
        return 2


def teams_form_enhanced(df, w=5, alpha=0.7):
    """Calculate rolling home/away form with exponential decay, momentum, rest days, and H2H."""
    df = df.sort_values("date").reset_index(drop=True)

    teams = pd.unique(df[["home", "away"]].values.ravel())
    home_hist = {t: [] for t in teams}
    away_hist = {t: [] for t in teams}
    last_match_date = {}
    h2h_record = {}
    rows = []

    def exp_mean(data, idx, default):
        if not data:
            return default
        vals = [x[idx] for x in data]
        n = len(vals)
        weights = [alpha ** (n - 1 - i) for i in range(n)]
        return np.average(vals, weights=weights)

    def momentum(data, idx):
        if len(data) < 2:
            return 0.0
        mid = len(data) // 2
        recent = np.mean([x[idx] for x in data[mid:]])
        older = np.mean([x[idx] for x in data[:mid]])
        return recent - older

    for _, r in df.iterrows():
        h, a = r.home, r.away
        match_date = pd.to_datetime(r.date)

        hf_home = home_hist[h][-w:]
        af_away = away_hist[a][-w:]

        # Rest days
        h_rest = (match_date - last_match_date[h]).days if h in last_match_date else 7
        a_rest = (match_date - last_match_date[a]).days if a in last_match_date else 7
        h_rest = np.clip(h_rest, 2, 14)
        a_rest = np.clip(a_rest, 2, 14)

        # Head-to-head home win rate
        key = (h, a)
        h2h_data = h2h_record.get(key, [])
        h2h_home_wr = np.mean(h2h_data) if h2h_data else 0.45

        rows.append({
            "h_gf": exp_mean(hf_home, 0, 1.5),
            "h_ga": exp_mean(hf_home, 1, 1.0),
            "a_gf": exp_mean(af_away, 0, 1.0),
            "a_ga": exp_mean(af_away, 1, 1.5),
            "h_momentum": momentum(hf_home, 0),
            "a_momentum": momentum(af_away, 0),
            "h_rest": h_rest,
            "a_rest": a_rest,
            "h2h_home_wr": h2h_home_wr,
        })

        # Update histories
        home_hist[h].append((r.hg, r.ag))
        away_hist[a].append((r.ag, r.hg))
        last_match_date[h] = match_date
        last_match_date[a] = match_date

        # Update H2H
        result_val = 1.0 if r.hg > r.ag else (0.0 if r.hg < r.ag else 0.5)
        h2h_record.setdefault(key, []).append(result_val)

    return pd.concat([df, pd.DataFrame(rows)], axis=1)


def add_team_strength(df, historical_df):
    """Add PPG, goal difference, and differential features."""
    home_games = historical_df.copy()
    home_games["pts"] = np.where(
        home_games.hg > home_games.ag, 3,
        np.where(home_games.hg == home_games.ag, 1, 0),
    )
    home_stats = home_games.groupby("home").agg(
        gf=("hg", "sum"), ga=("ag", "sum"), pts=("pts", "sum"), games=("hg", "count"),
    )

    away_games = historical_df.copy()
    away_games["pts"] = np.where(
        away_games.ag > away_games.hg, 3,
        np.where(away_games.ag == away_games.hg, 1, 0),
    )
    away_stats = away_games.groupby("away").agg(
        gf=("ag", "sum"), ga=("hg", "sum"), pts=("pts", "sum"), games=("ag", "count"),
    )

    all_teams = set(home_stats.index) | set(away_stats.index)
    team_stats = {}
    for t in all_teams:
        h = home_stats.loc[t] if t in home_stats.index else pd.Series({"gf": 0, "ga": 0, "pts": 0, "games": 0})
        a = away_stats.loc[t] if t in away_stats.index else pd.Series({"gf": 0, "ga": 0, "pts": 0, "games": 0})
        total_games = h.games + a.games
        ppg = (h.pts + a.pts) / max(total_games, 1)
        gd = ((h.gf + a.gf) - (h.ga + a.ga)) / max(total_games, 1)
        team_stats[t] = {"ppg": ppg, "gd": gd}

    df["h_strength"] = df["home"].map(lambda x: team_stats.get(x, {"ppg": 1.0})["ppg"]).fillna(1.0)
    df["a_strength"] = df["away"].map(lambda x: team_stats.get(x, {"ppg": 1.0})["ppg"]).fillna(1.0)
    df["h_gd"] = df["home"].map(lambda x: team_stats.get(x, {"gd": 0})["gd"]).fillna(0)
    df["a_gd"] = df["away"].map(lambda x: team_stats.get(x, {"gd": 0})["gd"]).fillna(0)
    df["strength_diff"] = df["h_strength"] - df["a_strength"]
    df["gd_diff"] = df["h_gd"] - df["a_gd"]

    return df
