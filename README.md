# Football AI Intelligence — Automated Data Edition

A research-oriented football analytics dashboard with a persistent data collector and daily scheduler.

## What updates automatically

- **API-Football:** fixture calendar and match status/results across the provider's available competitions, using a rolling date window (default: 7 days back and 21 days ahead).
- **Football-Data.co.uk:** refreshes recent seasons of match results and the odds/statistical columns available in its downloadable CSVs for configured leagues.
- **Local database:** stores source, fixture identifiers, timestamps, raw provider payloads, scores, statuses and sync history in SQLite.
- **Training export:** completed matches are exported to `data/processed/matches.csv`; upcoming fixtures are never included in model training.

Provider data coverage, quotas, update intervals, historical depth and available odds depend on subscription and competition. API-Football documents fixture, line-up and injury endpoints with different update frequencies; lineups may only appear shortly before kickoff and not every competition has full coverage. See [API-Football v3 docs](https://www.api-football.com/documentation-v3). Football-Data.co.uk publishes downloadable CSV results/odds files, see [download page](https://www.football-data.co.uk/downloadm.php).

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your API-Football key:

```env
API_FOOTBALL_KEY=your_real_api_key_here
FOOTBALL_TIMEZONE=Asia/Kathmandu
SYNC_HOUR=4
SYNC_MINUTE=15
```

Or launch both processes together on Windows by double-clicking `run_windows.bat` after setup. It opens one terminal for the daily collector and another for the dashboard.

Start the dashboard in terminal 1:

```powershell
streamlit run app.py
```

Start the unattended daily collector in terminal 2 and keep it running:

```powershell
python -m football_ai.scheduler
```

The scheduler performs an initial sync at startup, then repeats every day at 04:15 Asia/Kathmandu by default. Change `SYNC_HOUR` and `SYNC_MINUTE` in `.env` to change the schedule. If the computer/server is switched off, the job cannot run; use an always-on VPS or a scheduled container for 24/7 collection.

You can also click **Sync all data sources now** inside the dashboard for an immediate update.

## Data source configuration

```env
API_FOOTBALL_KEY=
API_FOOTBALL_BASE_URL=https://v3.football.api-sports.io
FOOTBALL_TIMEZONE=Asia/Kathmandu
FIXTURE_DAYS_BACK=7
FIXTURE_DAYS_FORWARD=21
FOOTBALL_DATA_LEAGUES=E0,E1,D1,I1,SP1,F1,N1,B1,P1,SC0
FOOTBALL_DATA_SEASONS=3
FOOTBALL_DB_PATH=data/football_intelligence.sqlite3
```

Football-Data league codes can be changed to match the competitions you want. CSV downloads that are not published or temporarily unavailable are skipped; failures are recorded in source health/sync history. API-Football is the API integration for current fixtures and scores; without its API key, that source is disabled while the public CSV source can still be attempted.

## Important data integrity rules

- Only completed fixtures with a final score are exported to model training.
- Upcoming and in-play matches are stored separately and never treated as completed results.
- Each record retains its source and raw payload for auditability.
- Cross-source duplicates are collapsed for the training export by date and team names.
- The demo CSV remains synthetic and must not be used for real training.
- The collector does not scrape arbitrary websites or bypass provider access controls.

## Model workflow

1. Run the daily collector and review source health.
2. Check imported match coverage and data quality.
3. Train using verified historical results.
4. Evaluate with chronological walk-forward testing.
5. Retrain after meaningful new data is available.

This is a research system, not a guaranteed prediction or profitable betting product. Do not treat missing injury, lineup, xG or odds data as zero or as confirmation. Confirm critical information from trusted sources before a match.
