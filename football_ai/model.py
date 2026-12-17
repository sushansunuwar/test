from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from .features import build_training_rows, fixture_features

FEATURES = ["elo_home", "elo_away", "elo_diff", "home_elo_expect"]
LABELS = ["Home win", "Draw", "Away win"]

def _poisson_rates(matches: pd.DataFrame):
    # Shrunk league averages reduce instability on small samples.
    league_home = float(matches.home_goals.mean())
    league_away = float(matches.away_goals.mean())
    teams = set(matches.home_team) | set(matches.away_team)
    attack_h, defence_h, attack_a, defence_a = {}, {}, {}, {}
    for team in teams:
        home = matches[matches.home_team == team]
        away = matches[matches.away_team == team]
        attack_h[team] = (home.home_goals.sum() + 5 * league_home) / (len(home) + 5)
        defence_h[team] = (home.away_goals.sum() + 5 * league_away) / (len(home) + 5)
        attack_a[team] = (away.away_goals.sum() + 5 * league_away) / (len(away) + 5)
        defence_a[team] = (away.home_goals.sum() + 5 * league_home) / (len(away) + 5)
    return {
        "league_home": league_home, "league_away": league_away,
        "attack_h": attack_h, "defence_h": defence_h,
        "attack_a": attack_a, "defence_a": defence_a,
    }

def _goal_rates(home, away, goal_model):
    g = goal_model
    h_att = g["attack_h"].get(home, g["league_home"]) / max(g["league_home"], .2)
    a_def = g["defence_a"].get(away, g["league_home"]) / max(g["league_home"], .2)
    a_att = g["attack_a"].get(away, g["league_away"]) / max(g["league_away"], .2)
    h_def = g["defence_h"].get(home, g["league_away"]) / max(g["league_away"], .2)
    lam_h = max(.15, min(4.5, g["league_home"] * h_att * a_def))
    lam_a = max(.15, min(4.5, g["league_away"] * a_att * h_def))
    return lam_h, lam_a

def _score_matrix(lh, la, max_goals=10):
    goals = np.arange(max_goals + 1)
    ph, pa = poisson.pmf(goals, lh), poisson.pmf(goals, la)
    matrix = np.outer(ph, pa)
    matrix /= matrix.sum()
    return matrix

def _market_probs(matrix):
    home = np.tril(matrix, -1).sum()
    draw = np.trace(matrix)
    away = np.triu(matrix, 1).sum()
    return np.array([home, draw, away], dtype=float)

def _apply_temperature(probabilities, temperature):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-9, 1.0)
    logits = np.log(p) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)

def _fit_temperature(probabilities, y_true):
    def objective(log_t):
        t = float(np.exp(log_t))
        calibrated = _apply_temperature(probabilities, t)
        return log_loss(y_true, calibrated, labels=[0, 1, 2])
    result = minimize_scalar(objective, bounds=(-1.6, 1.6), method="bounded")
    return float(np.exp(result.x))

def train_model(matches: pd.DataFrame, model_path: str = "models/football_model.joblib"):
    if len(matches) < 80:
        raise ValueError(f"Need at least 80 verified matches to train; received {len(matches)}.")
    rows, ratings = build_training_rows(matches)
    X, y = rows[FEATURES], rows["target"]
    # Chronological holdout. Calibration is fitted only on the earlier training period's
    # internal CV folds; final test period remains untouched.
    train_end = int(len(rows) * .70)
    calibration_end = int(len(rows) * .80)
    if train_end < 50 or calibration_end - train_end < 10 or len(rows) - calibration_end < 20:
        raise ValueError("Not enough data for chronological training, calibration and test periods.")
    base = HistGradientBoostingClassifier(
        max_iter=160, learning_rate=.045, max_leaf_nodes=7,
        l2_regularization=2.0, random_state=17
    )
    base.fit(X.iloc[:train_end], y.iloc[:train_end])
    classes = list(base.classes_)
    def aligned(raw):
        out = np.zeros((len(raw), 3))
        for j, c in enumerate(classes):
            out[:, int(c)] = raw[:, j]
        return out
    calibration_raw = aligned(base.predict_proba(X.iloc[train_end:calibration_end]))
    temperature = _fit_temperature(calibration_raw, y.iloc[train_end:calibration_end])
    raw_test = aligned(base.predict_proba(X.iloc[calibration_end:]))
    probs = _apply_temperature(raw_test, temperature)
    clf = base
    y_test = y.iloc[calibration_end:]
    metrics = {
        "test_matches": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, np.argmax(probs, axis=1))),
        "log_loss": float(log_loss(y_test, probs, labels=[0,1,2])),
        "brier_multiclass": float(np.mean(np.sum((probs - np.eye(3)[y_test.to_numpy()])**2, axis=1))),
        "train_matches": int(train_end),
        "calibration_matches": int(calibration_end - train_end),
        "test_matches": int(len(y_test)),
        "temperature": float(temperature),
        "note": "Chronological train/calibration/test split; not proof of future profitability."
    }
    goal_model = _poisson_rates(matches.iloc[:calibration_end])
    artifact = {
        "classifier": clf,
        "temperature": temperature,
        "goal_model": goal_model,
        "ratings": ratings,
        "metrics": metrics,
        "trained_through": str(matches.date.max()),
        "features": FEATURES,
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact

def load_model(model_path="models/football_model.joblib"):
    return joblib.load(model_path)

def predict_match(home: str, away: str, artifact: dict, simulations: int = 50000):
    if home.strip().lower() == away.strip().lower():
        raise ValueError("Home and away teams must be different.")
    X = fixture_features(home, away, artifact["ratings"])
    clf = artifact["classifier"]
    raw = clf.predict_proba(X[artifact["features"]])
    aligned = np.zeros((1, 3))
    for j, c in enumerate(clf.classes_):
        aligned[0, int(c)] = raw[0, j]
    model_probs = _apply_temperature(aligned, artifact.get("temperature", 1.0))[0]
    lh, la = _goal_rates(home, away, artifact["goal_model"])
    matrix = _score_matrix(lh, la)
    poisson_probs = _market_probs(matrix)
    # Conservative blend: classifier supplies team-strength signal; score model
    # supplies a coherent goal distribution.
    probs = .55 * model_probs + .45 * poisson_probs
    probs = probs / probs.sum()
    rng = np.random.default_rng(17)
    sim_h = rng.poisson(lh, simulations)
    sim_a = rng.poisson(la, simulations)
    score_counts = {}
    for x, y in zip(sim_h, sim_a):
        score_counts[(int(x), int(y))] = score_counts.get((int(x), int(y)), 0) + 1
    top_scores = sorted(score_counts.items(), key=lambda z: z[1], reverse=True)[:5]
    over25 = float((sim_h + sim_a >= 3).mean())
    btts = float(((sim_h > 0) & (sim_a > 0)).mean())
    best = int(np.argmax(probs))
    # Conservative abstention. Thresholds are operational guardrails, not a guarantee.
    data_ok = home in artifact["ratings"] and away in artifact["ratings"]
    decision = "RESEARCH ONLY"
    reason = "No verified bookmaker price or validated edge supplied."
    if not data_ok:
        decision, reason = "NO BET", "One or both teams have no historical Elo coverage."
    return {
        "home": home, "away": away,
        "probabilities": dict(zip(LABELS, probs.tolist())),
        "expected_goals": {"home": lh, "away": la},
        "over_2_5": over25, "btts": btts,
        "top_scores": [{"score": f"{s[0]}-{s[1]}", "probability": n/simulations} for s,n in top_scores],
        "most_likely_outcome": LABELS[best],
        "decision": decision, "decision_reason": reason,
        "trained_through": artifact["trained_through"],
    }
