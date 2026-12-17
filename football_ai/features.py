from __future__ import annotations
import pandas as pd
import numpy as np

def build_training_rows(matches: pd.DataFrame, elo_k: float = 22.0, home_advantage: float = 55.0):
    """Create strictly pre-match features; update Elo only after each result."""
    df = matches.sort_values("date").reset_index(drop=True).copy()
    ratings = {}
    rows = []
    for _, m in df.iterrows():
        h, a = str(m.home_team), str(m.away_team)
        rh, ra = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
        expected_h = 1.0 / (1.0 + 10 ** ((ra - (rh + home_advantage)) / 400.0))
        expected_a = 1.0 - expected_h
        result = 1 if m.home_goals > m.away_goals else (0 if m.home_goals == m.away_goals else -1)
        actual_h = 1.0 if result == 1 else (0.5 if result == 0 else 0.0)
        actual_a = 1.0 - actual_h
        rows.append({
            "date": m.date,
            "home_team": h,
            "away_team": a,
            "elo_home": rh,
            "elo_away": ra,
            "elo_diff": rh + home_advantage - ra,
            "home_elo_expect": expected_h,
            "home_goals": int(m.home_goals),
            "away_goals": int(m.away_goals),
            "target": 0 if result == 1 else (1 if result == 0 else 2),
        })
        margin = max(1.0, abs(int(m.home_goals) - int(m.away_goals)))
        update = elo_k * min(1.5, margin ** 0.5) * (actual_h - expected_h)
        ratings[h] = rh + update
        ratings[a] = ra - update
    return pd.DataFrame(rows), ratings

def fixture_features(home: str, away: str, ratings: dict, home_advantage: float = 55.0):
    rh, ra = ratings.get(home, 1500.0), ratings.get(away, 1500.0)
    eh = 1 / (1 + 10 ** ((ra - (rh + home_advantage)) / 400))
    return pd.DataFrame([{
        "elo_home": rh, "elo_away": ra,
        "elo_diff": rh + home_advantage - ra,
        "home_elo_expect": eh,
    }])
