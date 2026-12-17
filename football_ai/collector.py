from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("FOOTBALL_DB_PATH", ROOT / "data" / "football_intelligence.sqlite3"))
MATCHES_PATH = ROOT / "data" / "processed" / "matches.csv"
FINISHED = {"FT", "AET", "PEN"}
DEFAULT_LEAGUES = {
    "E0": "English Premier League", "E1": "English Championship", "D1": "German Bundesliga",
    "I1": "Italian Serie A", "SP1": "Spanish La Liga", "F1": "French Ligue 1",
    "N1": "Dutch Eredivisie", "B1": "Belgian Pro League", "P1": "Portuguese Primeira Liga",
    "SC0": "Scottish Premiership",
}


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS fixtures (
        fixture_id TEXT PRIMARY KEY, source TEXT NOT NULL, kickoff_utc TEXT,
        league TEXT, league_code TEXT, season TEXT, country TEXT,
        home_team TEXT, away_team TEXT, home_goals INTEGER, away_goals INTEGER,
        status TEXT, venue TEXT, raw_json TEXT NOT NULL, fetched_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_fixtures_kickoff ON fixtures(kickoff_utc);
    CREATE INDEX IF NOT EXISTS idx_fixtures_status ON fixtures(status);
    CREATE TABLE IF NOT EXISTS sync_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL,
        started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
        records INTEGER DEFAULT 0, message TEXT
    );
    CREATE TABLE IF NOT EXISTS source_status (
        source TEXT PRIMARY KEY, last_success TEXT, last_attempt TEXT,
        status TEXT, records INTEGER DEFAULT 0, message TEXT
    );
    """)
    db.commit()
    return db


def _start_run(db: sqlite3.Connection, source: str) -> int:
    now = datetime.now(timezone.utc).isoformat()
    cur = db.execute("INSERT INTO sync_runs(source,started_at,status) VALUES(?,?,?)", (source, now, "running"))
    db.execute("INSERT INTO source_status(source,last_attempt,status,message) VALUES(?,?,?,?) ON CONFLICT(source) DO UPDATE SET last_attempt=excluded.last_attempt,status='running',message='Sync in progress'", (source, now, "running", "Sync in progress"))
    db.commit()
    return int(cur.lastrowid)


def _finish_run(db: sqlite3.Connection, run_id: int, source: str, status: str, records: int, message: str = "") -> None:
    now = datetime.now(timezone.utc).isoformat()
    db.execute("UPDATE sync_runs SET finished_at=?,status=?,records=?,message=? WHERE id=?", (now, status, records, message[:2000], run_id))
    db.execute("INSERT INTO source_status(source,last_success,last_attempt,status,records,message) VALUES(?,?,?,?,?,?) ON CONFLICT(source) DO UPDATE SET last_success=CASE WHEN excluded.status='success' THEN excluded.last_success ELSE source_status.last_success END,last_attempt=excluded.last_attempt,status=excluded.status,records=excluded.records,message=excluded.message", (source, now if status == "success" else None, now, status, records, message[:2000]))
    db.commit()


def _upsert_fixture(db: sqlite3.Connection, row: dict[str, Any]) -> None:
    db.execute("""INSERT INTO fixtures(fixture_id,source,kickoff_utc,league,league_code,season,country,home_team,away_team,home_goals,away_goals,status,venue,raw_json,fetched_at)
    VALUES(:fixture_id,:source,:kickoff_utc,:league,:league_code,:season,:country,:home_team,:away_team,:home_goals,:away_goals,:status,:venue,:raw_json,:fetched_at)
    ON CONFLICT(fixture_id) DO UPDATE SET source=excluded.source,kickoff_utc=excluded.kickoff_utc,league=excluded.league,league_code=excluded.league_code,season=excluded.season,country=excluded.country,home_team=excluded.home_team,away_team=excluded.away_team,home_goals=excluded.home_goals,away_goals=excluded.away_goals,status=excluded.status,venue=excluded.venue,raw_json=excluded.raw_json,fetched_at=excluded.fetched_at""", row)


def api_football_sync() -> tuple[int, str]:
    load_dotenv(ROOT / ".env")
    key = os.getenv("API_FOOTBALL_KEY", "").strip()
    base = os.getenv("API_FOOTBALL_BASE_URL", "https://v3.football.api-sports.io").rstrip("/")
    timezone_name = os.getenv("FOOTBALL_TIMEZONE", "Asia/Kathmandu")
    days_back = int(os.getenv("FIXTURE_DAYS_BACK", "7"))
    days_forward = int(os.getenv("FIXTURE_DAYS_FORWARD", "21"))
    local_today = datetime.now(ZoneInfo(timezone_name)).date()
    start, end = local_today - timedelta(days=days_back), local_today + timedelta(days=days_forward)
    source = "API-Football"
    db = connect()
    run_id = _start_run(db, source)
    try:
        if not key:
            raise RuntimeError("API_FOOTBALL_KEY is missing. Add your API-Football key to .env.")
        page = 1
        payloads = []
        while True:
            response = requests.get(f"{base}/fixtures", headers={"x-apisports-key": key}, params={"from": start.isoformat(), "to": end.isoformat(), "timezone": timezone_name, "page": page}, timeout=45)
            response.raise_for_status()
            payload = response.json()
            if payload.get("errors"):
                raise RuntimeError(str(payload["errors"]))
            payloads.extend(payload.get("response", []))
            paging = payload.get("paging") or {}
            current, total = int(paging.get("current", page)), int(paging.get("total", page))
            if current >= total or not payload.get("response"):
                break
            page += 1
        now = datetime.now(timezone.utc).isoformat()
        count = 0
        for item in payloads:
            fx, league, teams, goals = item.get("fixture", {}), item.get("league", {}), item.get("teams", {}), item.get("goals", {})
            status = (fx.get("status") or {}).get("short", "UNK")
            home, away = teams.get("home") or {}, teams.get("away") or {}
            row = {
                "fixture_id": f"api:{fx.get('id')}", "source": source, "kickoff_utc": fx.get("date"),
                "league": league.get("name", "Unknown"), "league_code": str(league.get("id", "")),
                "season": str(league.get("season", "")), "country": league.get("country", ""),
                "home_team": home.get("name"), "away_team": away.get("name"),
                "home_goals": goals.get("home") if status in FINISHED else None,
                "away_goals": goals.get("away") if status in FINISHED else None,
                "status": status, "venue": (fx.get("venue") or {}).get("name"),
                "raw_json": json.dumps(item, ensure_ascii=False), "fetched_at": now,
            }
            if row["home_team"] and row["away_team"]:
                _upsert_fixture(db, row)
                count += 1
        db.commit()
        _finish_run(db, run_id, source, "success", count, f"Fetched {count} fixtures from {start} through {end}. Provider reported {payload.get('results', count)} results.")
        return count, f"Fetched {count} fixtures ({start} to {end})."
    except Exception as exc:
        _finish_run(db, run_id, source, "error", 0, str(exc))
        raise
    finally:
        db.close()


def football_data_sync() -> tuple[int, str]:
    """Refresh recent historical results and odds CSVs from Football-Data.co.uk."""
    load_dotenv(ROOT / ".env")
    source = "Football-Data.co.uk"
    db = connect()
    run_id = _start_run(db, source)
    league_codes = [x.strip().upper() for x in os.getenv("FOOTBALL_DATA_LEAGUES", ",".join(DEFAULT_LEAGUES)).split(",") if x.strip()]
    seasons = int(os.getenv("FOOTBALL_DATA_SEASONS", "3"))
    today = datetime.now(ZoneInfo(os.getenv("FOOTBALL_TIMEZONE", "Asia/Kathmandu"))).date()
    season_start_year = today.year if today.month >= 7 else today.year - 1
    count = 0
    errors: list[str] = []
    try:
        for offset in range(seasons):
            year = season_start_year - offset
            season_code = f"{year % 100:02d}{(year + 1) % 100:02d}"
            for code in league_codes:
                url = f"https://www.football-data.co.uk/mmz4281/{season_code}/{code}.csv"
                try:
                    res = requests.get(url, timeout=30, headers={"User-Agent": "FootballIntelligenceResearch/2.0"})
                    if res.status_code == 404:
                        continue
                    res.raise_for_status()
                    from io import BytesIO
                    df = pd.read_csv(BytesIO(res.content), encoding="latin-1", on_bad_lines="skip")
                    needed = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
                    if not needed.issubset(df.columns):
                        continue
                    now = datetime.now(timezone.utc).isoformat()
                    for record in df.to_dict("records"):
                        match_date = pd.to_datetime(record.get("Date"), dayfirst=True, errors="coerce")
                        if pd.isna(match_date) or pd.isna(record.get("FTHG")) or pd.isna(record.get("FTAG")):
                            continue
                        home, away = str(record.get("HomeTeam", "")).strip(), str(record.get("AwayTeam", "")).strip()
                        if not home or not away or home == "nan" or away == "nan":
                            continue
                        match_key = f"fd:{code}:{season_code}:{match_date.date()}:{home}:{away}"
                        raw = {k: (None if pd.isna(v) else v) for k, v in record.items()}
                        _upsert_fixture(db, {
                            "fixture_id": match_key, "source": source, "kickoff_utc": match_date.date().isoformat(),
                            "league": DEFAULT_LEAGUES.get(code, code), "league_code": code, "season": season_code,
                            "country": "", "home_team": home, "away_team": away,
                            "home_goals": int(record["FTHG"]), "away_goals": int(record["FTAG"]),
                            "status": "FT", "venue": None, "raw_json": json.dumps(raw, ensure_ascii=False, default=str), "fetched_at": now,
                        })
                        count += 1
                    db.commit()
                    time.sleep(0.15)
                except Exception as exc:
                    errors.append(f"{code}/{season_code}: {exc}")
        status = "success" if count else "error"
        message = f"Imported/updated {count} historical match rows from {len(league_codes)} league codes across {seasons} seasons."
        if errors:
            message += " Some feeds failed: " + " | ".join(errors[:8])
        _finish_run(db, run_id, source, status, count, message)
        if not count:
            raise RuntimeError(message)
        return count, message
    except Exception as exc:
        _finish_run(db, run_id, source, "error", count, str(exc))
        raise
    finally:
        db.close()


def sync_all() -> dict[str, Any]:
    results: dict[str, Any] = {"started_at": datetime.now(timezone.utc).isoformat(), "sources": {}}
    for name, fn in (("API-Football", api_football_sync), ("Football-Data.co.uk", football_data_sync)):
        try:
            count, message = fn()
            results["sources"][name] = {"status": "success", "records": count, "message": message}
        except Exception as exc:
            results["sources"][name] = {"status": "error", "records": 0, "message": str(exc)}
    export_training_matches()
    return results


def export_training_matches() -> int:
    db = connect()
    try:
        df = pd.read_sql_query("SELECT kickoff_utc AS date, league, home_team, away_team, home_goals, away_goals, source FROM fixtures WHERE status IN ('FT','AET','PEN') AND home_goals IS NOT NULL AND away_goals IS NOT NULL ORDER BY kickoff_utc", db)
    finally:
        db.close()
    if df.empty:
        return 0
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date", "home_goals", "away_goals"])
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    df["match_day"] = df["date"].dt.date
    df = df.drop_duplicates(["match_day", "home_team", "away_team"], keep="last").drop(columns=["match_day"])
    MATCHES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MATCHES_PATH, index=False)
    return len(df)


def get_fixtures(days: int = 14) -> pd.DataFrame:
    db = connect()
    try:
        today = datetime.now(ZoneInfo(os.getenv("FOOTBALL_TIMEZONE", "Asia/Kathmandu"))).date()
        start = (today - timedelta(days=1)).isoformat()
        end = (today + timedelta(days=days)).isoformat()
        return pd.read_sql_query("SELECT * FROM fixtures WHERE kickoff_utc >= ? AND kickoff_utc <= ? ORDER BY kickoff_utc", db, params=(start, end))
    finally:
        db.close()


def get_source_status() -> pd.DataFrame:
    db = connect()
    try:
        return pd.read_sql_query("SELECT * FROM source_status ORDER BY source", db)
    finally:
        db.close()


def get_recent_runs(limit: int = 20) -> pd.DataFrame:
    db = connect()
    try:
        return pd.read_sql_query("SELECT * FROM sync_runs ORDER BY id DESC LIMIT ?", db, params=(limit,))
    finally:
        db.close()
