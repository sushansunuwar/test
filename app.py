import os
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from football_ai.data import load_csv, fetch_api_football_fixtures, validate_matches
from football_ai.model import train_model, load_model, predict_match
from football_ai.evaluation import walk_forward_evaluate
from football_ai.collector import sync_all, get_fixtures, get_source_status, get_recent_runs, export_training_matches

st.set_page_config(page_title="Football AI Intelligence", page_icon="⚽", layout="wide")
st.title("⚽ Football AI Intelligence")
st.caption("Independent match analytics · probability modelling · transparent validation")
DATA_PATH = Path("data/processed/matches.csv")
MODEL_PATH = "models/football_model.joblib"

def read_data():
    if DATA_PATH.exists():
        df, errs = load_csv(DATA_PATH)
        return df
    return pd.DataFrame(columns=["date","league","home_team","away_team","home_goals","away_goals"])

def save_data(df):
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

matches = read_data()
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Overview", "Fixtures & live data", "Data & verification", "Train model", "Predict match", "Backtesting"])

with tab1:
    c1,c2,c3 = st.columns(3)
    c1.metric("Verified matches loaded", len(matches))
    c2.metric("Teams", len(set(matches.home_team) | set(matches.away_team)) if len(matches) else 0)
    c3.metric("Trained model", "Available" if Path(MODEL_PATH).exists() else "Not trained")
    st.info("Start by importing real historical match results. The bundled sample is synthetic and only demonstrates the file format.")
    if len(matches):
        st.dataframe(matches.tail(20), use_container_width=True)
        st.caption(f"Dataset coverage: {matches.date.min().date()} to {matches.date.max().date()}")

with tab2:
    st.subheader("Automatic internet data collection")
    st.caption("Refreshes upcoming fixtures and recent results from API-Football, plus historical results and available odds from Football-Data.co.uk.")
    left, right = st.columns([1, 2])
    if left.button("Sync all data sources now", type="primary", use_container_width=True):
        with st.spinner("Collecting, validating and saving football data..."):
            result = sync_all()
            exported = export_training_matches()
        st.success(f"Sync finished. {exported} completed matches are now in the training dataset.")
        for source, info in result["sources"].items():
            if info["status"] == "success": st.write(f"{source}: {info['records']} records — {info['message']}")
            else: st.warning(f"{source}: {info['message']}")
    with right:
        st.info("For unattended daily updates, keep the scheduler running in a second terminal: `python -m football_ai.scheduler`. It runs an initial sync, then repeats daily at the configured Nepal time.")
    st.divider()
    st.subheader("Source health")
    status_df = get_source_status()
    if len(status_df): st.dataframe(status_df, use_container_width=True, hide_index=True)
    else: st.warning("No source sync has run yet. Configure your API key and start a sync.")
    st.subheader("Upcoming and recently completed fixtures")
    fixture_df = get_fixtures(21)
    if len(fixture_df):
        display_cols = [c for c in ["kickoff_utc", "league", "home_team", "away_team", "home_goals", "away_goals", "status", "source", "fetched_at"] if c in fixture_df.columns]
        st.dataframe(fixture_df[display_cols], use_container_width=True, hide_index=True)
    else: st.info("No fixtures stored yet. Run a data sync to populate this table.")
    st.subheader("Recent collection history")
    runs = get_recent_runs()
    if len(runs): st.dataframe(runs, use_container_width=True, hide_index=True)
    st.caption("Data coverage and refresh frequency depend on each provider's plan, competition coverage and API quota. Missing information is not fabricated.")

with tab3:
    st.subheader("Import historical results")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        try:
            incoming, errors = load_csv(uploaded)
            st.write(f"Valid rows: {len(incoming)}")
            for err in errors: st.warning(err)
            st.dataframe(incoming.head(30), use_container_width=True)
            if st.button("Append verified rows", type="primary"):
                combined = pd.concat([matches, incoming], ignore_index=True)
                combined, validation = validate_matches(combined)
                save_data(combined)
                st.success(f"Saved {len(combined)} rows. Re-open or refresh the app to reload.")
                for err in validation: st.warning(err)
        except Exception as e:
            st.error(str(e))
    st.divider()
    st.subheader("Manual one-off fixture lookup")
    st.caption("For scheduled refreshes, use the Fixtures & live data tab and run the scheduler worker.")
    fetch_date = st.date_input("Fixture date")
    league_id = st.number_input("Provider league ID (optional; 0 = all available)", min_value=0, step=1, value=0)
    if st.button("Fetch fixtures from API-Football"):
        try:
            fixture_df, count = fetch_api_football_fixtures(fetch_date.isoformat(), int(league_id) or None)
            st.write(f"Provider returned {count} fixture(s). These are fixtures, not verified completed results.")
            st.dataframe(fixture_df, use_container_width=True)
            st.warning("Review team names, kickoff time and fixture status. Fixture records are not appended to historical training data.")
        except Exception as e:
            st.error(f"Provider request failed: {e}")
    st.divider()
    st.subheader("Data quality checks")
    if len(matches):
        st.write("Duplicate fixture keys:", int(matches.duplicated(["date","league","home_team","away_team"]).sum()))
        st.write("Missing values:")
        st.dataframe(matches.isna().sum().rename("missing").to_frame())
    else:
        st.warning("No historical data loaded.")

with tab4:
    st.subheader("Train on chronological data")
    st.write("Training requires at least 80 valid matches. More data across multiple seasons is strongly preferred.")
    if st.button("Train / retrain model", type="primary", disabled=len(matches) < 80):
        with st.spinner("Training models and calculating holdout metrics..."):
            try:
                artifact = train_model(matches, MODEL_PATH)
                st.success("Training completed.")
                st.json(artifact["metrics"])
                st.write("Trained through:", artifact["trained_through"])
            except Exception as e:
                st.error(str(e))
    if Path(MODEL_PATH).exists():
        try:
            artifact = load_model(MODEL_PATH)
            st.subheader("Latest training report")
            st.json(artifact["metrics"])
        except Exception as e:
            st.error(str(e))

with tab5:
    st.subheader("Match prediction")
    if not Path(MODEL_PATH).exists():
        st.warning("Train a model first using verified historical data.")
    else:
        artifact = load_model(MODEL_PATH)
        teams = sorted(set(matches.home_team) | set(matches.away_team))
        left,right = st.columns(2)
        home = left.selectbox("Home team", teams, index=0 if teams else None)
        away_options = [t for t in teams if t != home]
        away = right.selectbox("Away team", away_options, index=0 if away_options else None)
        if st.button("Analyse match", type="primary", disabled=not teams or not away_options):
            try:
                report = predict_match(home, away, artifact)
                a,b,c = st.columns(3)
                a.metric("Home win", f"{report['probabilities']['Home win']:.1%}")
                b.metric("Draw", f"{report['probabilities']['Draw']:.1%}")
                c.metric("Away win", f"{report['probabilities']['Away win']:.1%}")
                st.subheader(f"Decision: {report['decision']}")
                st.write(report["decision_reason"])
                x,y,z = st.columns(3)
                x.metric("Expected home goals", f"{report['expected_goals']['home']:.2f}")
                y.metric("Expected away goals", f"{report['expected_goals']['away']:.2f}")
                z.metric("Over 2.5 goals", f"{report['over_2_5']:.1%}")
                st.metric("Both teams to score", f"{report['btts']:.1%}")
                st.write("Most likely scorelines")
                st.dataframe(pd.DataFrame(report["top_scores"]), use_container_width=True)
                st.caption(f"Historical model trained through {report['trained_through']}. These are model estimates, not guarantees.")
            except Exception as e:
                st.error(str(e))

with tab6:
    st.subheader("Expanding-window backtest")
    st.write("Walk-forward evaluation trains on past matches and tests on later matches. This is more realistic than random splitting.")
    if st.button("Run walk-forward evaluation", disabled=len(matches) < 90):
        with st.spinner("Running chronological folds..."):
            try:
                predictions, metrics = walk_forward_evaluate(matches)
                st.json(metrics)
                st.dataframe(predictions, use_container_width=True)
                fig = px.line(predictions, x="date", y=["p_home","p_draw","p_away"], title="Out-of-sample predicted probabilities")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(str(e))
    st.caption("Do not optimize repeatedly against the same holdout. Keep a final untouched test period.")
