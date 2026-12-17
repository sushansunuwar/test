from __future__ import annotations
import os
import requests
import pandas as pd
from dotenv import load_dotenv

REQUIRED = ["date", "home_team", "away_team", "home_goals", "away_goals"]
OPTIONAL_NUMERIC = ["home_xg", "away_xg", "home_shots", "away_shots", "home_sot", "away_sot"]

def validate_matches(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errors = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return pd.DataFrame(), [f"Missing required columns: {', '.join(missing)}"]
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce", utc=True)
    if out["date"].isna().any():
        errors.append(f"{int(out['date'].isna().sum())} rows have invalid dates.")
    for c in ["home_goals", "away_goals"] + OPTIONAL_NUMERIC:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    bad_scores = out[["home_goals", "away_goals"]].isna().any(axis=1)
    if bad_scores.any():
        errors.append(f"{int(bad_scores.sum())} rows have missing/non-numeric scores.")
    if (out[["home_goals", "away_goals"]].dropna() < 0).any().any():
        errors.append("Scores cannot be negative.")
    for c in ["home_team", "away_team"]:
        out[c] = out[c].astype("string").str.strip()
        if out[c].isna().any() or (out[c] == "").any():
            errors.append(f"Empty team names found in {c}.")
    out = out.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals"])
    out["home_goals"] = out["home_goals"].astype(int)
    out["away_goals"] = out["away_goals"].astype(int)
    out["date"] = out["date"].dt.tz_convert(None)
    if "league" not in out.columns:
        out["league"] = "UNKNOWN"
    out = out.sort_values("date").drop_duplicates(
        ["date", "league", "home_team", "away_team"], keep="last"
    ).reset_index(drop=True)
    return out, errors

def load_csv(path_or_buffer) -> tuple[pd.DataFrame, list[str]]:
    return validate_matches(pd.read_csv(path_or_buffer))

def fetch_api_football_fixtures(date: str, league_id: int | None = None, season: int | None = None):
    load_dotenv()
    key = os.getenv("API_FOOTBALL_KEY")
    base = os.getenv("API_FOOTBALL_BASE_URL", "https://v3.football.api-sports.io")
    if not key:
        raise RuntimeError("API_FOOTBALL_KEY is not configured in .env")
    params = {"date": date}
    if league_id is not None:
        params["league"] = league_id
    if season is not None:
        params["season"] = season
    response = requests.get(
        f"{base}/fixtures",
        headers={"x-apisports-key": key},
        params=params,
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise RuntimeError(str(payload["errors"]))
    rows = []
    for item in payload.get("response", []):
        fixture = item.get("fixture", {})
        teams = item.get("teams", {})
        goals = item.get("goals", {})
        rows.append({
            "date": fixture.get("date"),
            "league": (item.get("league") or {}).get("name", "UNKNOWN"),
            "home_team": (teams.get("home") or {}).get("name"),
            "away_team": (teams.get("away") or {}).get("name"),
            "home_goals": goals.get("home"),
            "away_goals": goals.get("away"),
            "fixture_id": fixture.get("id"),
            "status": (fixture.get("status") or {}).get("short"),
        })
    return pd.DataFrame(rows), payload.get("results", 0)
