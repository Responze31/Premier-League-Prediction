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


def add_elo_ratings(df, k=20, home_adv=100, initial=1500, n_update=None):
    """Add pre-match Elo ratings as features (computed sequentially).

    Each row gets the Elo ratings *before* the match is played.
    n_update: only update Elo for the first n_update rows (set to len of
    played matches to avoid corrupting ratings with future placeholders).
    """
    df = df.copy()
    elo = {}
    h_elos, a_elos, elo_diffs = [], [], []
    if n_update is None:
        n_update = len(df)

    for i, (_, r) in enumerate(df.iterrows()):
        h, a = r.home, r.away
        h_elo = elo.get(h, float(initial))
        a_elo = elo.get(a, float(initial))

        h_elos.append(h_elo)
        a_elos.append(a_elo)
        elo_diffs.append(h_elo - a_elo)

        # Only update Elo for played (non-placeholder) rows
        if i >= n_update:
            continue

        hg = r.get("hg") if hasattr(r, "get") else getattr(r, "hg", None)
        ag = r.get("ag") if hasattr(r, "get") else getattr(r, "ag", None)
        if hg is None or ag is None or pd.isna(hg) or pd.isna(ag):
            continue

        # Expected scores with home advantage baked into h_elo
        expected_h = 1.0 / (1.0 + 10 ** ((a_elo - (h_elo + home_adv)) / 400.0))
        expected_a = 1.0 - expected_h

        if hg > ag:
            s_h, s_a = 1.0, 0.0
        elif hg < ag:
            s_h, s_a = 0.0, 1.0
        else:
            s_h, s_a = 0.5, 0.5

        elo[h] = h_elo + k * (s_h - expected_h)
        elo[a] = a_elo + k * (s_a - expected_a)

    df["h_elo"] = h_elos
    df["a_elo"] = a_elos
    df["elo_diff"] = elo_diffs
    return df


def teams_form_enhanced(df, w=5, alpha=0.7):
    """Calculate rolling home/away form with exponential decay, momentum,
    rest days, H2H, win streaks, and clean sheet rates."""
    df = df.sort_values("date").reset_index(drop=True)

    teams = pd.unique(df[["home", "away"]].values.ravel())
    home_hist = {t: [] for t in teams}
    away_hist = {t: [] for t in teams}
    last_match_date = {}
    h2h_record = {}
    # Track all results for streaks and clean sheets
    all_results = {t: [] for t in teams}  # list of (goals_for, goals_against)
    rows = []
    total_matches = len(df)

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

    def win_streak(results):
        """Count current win streak (positive) or loss streak (negative)."""
        if not results:
            return 0.0
        streak = 0
        for gf, ga in reversed(results):
            if gf > ga:
                if streak < 0:
                    break
                streak += 1
            elif gf < ga:
                if streak > 0:
                    break
                streak -= 1
            else:
                break
        return float(np.clip(streak, -5, 5))

    def clean_sheet_rate(results, window=10):
        """Fraction of recent games with a clean sheet."""
        if not results:
            return 0.0
        recent = results[-window:]
        return sum(1 for _, ga in recent if ga == 0) / len(recent)

    for i, (_, r) in enumerate(df.iterrows()):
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

        # Win streaks
        h_streak = win_streak(all_results[h])
        a_streak = win_streak(all_results[a])

        # Clean sheet rates
        h_cs = clean_sheet_rate(all_results[h])
        a_cs = clean_sheet_rate(all_results[a])

        # Season progress (how far through the dataset we are)
        season_prog = i / max(total_matches - 1, 1)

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
            "h_win_streak": h_streak,
            "a_win_streak": a_streak,
            "h_clean_sheet_rate": h_cs,
            "a_clean_sheet_rate": a_cs,
            "season_progress": season_prog,
        })

        # Update histories
        home_hist[h].append((r.hg, r.ag))
        away_hist[a].append((r.ag, r.hg))
        last_match_date[h] = match_date
        last_match_date[a] = match_date

        # Update all results (gf, ga from each team's perspective)
        all_results[h].append((r.hg, r.ag))
        all_results[a].append((r.ag, r.hg))

        # Update H2H
        result_val = 1.0 if r.hg > r.ag else (0.0 if r.hg < r.ag else 0.5)
        h2h_record.setdefault(key, []).append(result_val)

    return pd.concat([df, pd.DataFrame(rows)], axis=1)


def add_team_strength(df, historical_df):
    """Add PPG, goal difference, and home/away split strength features."""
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
        # Home-specific and away-specific PPG (key for predicting home/away advantage)
        home_ppg = h.pts / max(h.games, 1)
        away_ppg = a.pts / max(a.games, 1)
        team_stats[t] = {"ppg": ppg, "gd": gd, "home_ppg": home_ppg, "away_ppg": away_ppg}

    df["h_strength"] = df["home"].map(lambda x: team_stats.get(x, {"ppg": 1.0})["ppg"]).fillna(1.0)
    df["a_strength"] = df["away"].map(lambda x: team_stats.get(x, {"ppg": 1.0})["ppg"]).fillna(1.0)
    df["h_gd"] = df["home"].map(lambda x: team_stats.get(x, {"gd": 0})["gd"]).fillna(0)
    df["a_gd"] = df["away"].map(lambda x: team_stats.get(x, {"gd": 0})["gd"]).fillna(0)
    df["strength_diff"] = df["h_strength"] - df["a_strength"]
    df["gd_diff"] = df["h_gd"] - df["a_gd"]
    # Home team's home PPG vs away team's away PPG — captures venue-specific strength
    df["h_home_ppg"] = df["home"].map(lambda x: team_stats.get(x, {"home_ppg": 1.0})["home_ppg"]).fillna(1.0)
    df["a_away_ppg"] = df["away"].map(lambda x: team_stats.get(x, {"away_ppg": 1.0})["away_ppg"]).fillna(1.0)
    df["venue_strength_diff"] = df["h_home_ppg"] - df["a_away_ppg"]

    return df
