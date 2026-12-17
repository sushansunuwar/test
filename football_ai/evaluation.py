from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

def walk_forward_evaluate(matches: pd.DataFrame, min_train: int = 80, step: int = 20):
    """Expanding-window evaluation. Each test block is predicted from prior matches only."""
    from .model import train_model, predict_match
    rows = []
    if len(matches) < min_train + 10:
        raise ValueError(f"Need at least {min_train + 10} matches for walk-forward evaluation.")
    # Each fold trains only on matches before the test block.
    for start in range(min_train, len(matches), step):
        train = matches.iloc[:start].copy()
        test = matches.iloc[start:min(start + step, len(matches))].copy()
        try:
            artifact = train_model(train, model_path=f"models/walk_forward_{start}.joblib")
        except Exception:
            continue
        for _, m in test.iterrows():
            pred = predict_match(m.home_team, m.away_team, artifact)
            p = pred["probabilities"]
            actual = 0 if m.home_goals > m.away_goals else (1 if m.home_goals == m.away_goals else 2)
            rows.append({
                "date": m.date, "home_team": m.home_team, "away_team": m.away_team,
                "actual": actual, "p_home": p["Home win"], "p_draw": p["Draw"],
                "p_away": p["Away win"], "predicted": int(np.argmax([p["Home win"],p["Draw"],p["Away win"]])),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No valid folds produced. Add more matches or inspect class coverage.")
    y = out.actual.to_numpy()
    probs = out[["p_home","p_draw","p_away"]].to_numpy()
    return out, {
        "matches": len(out),
        "accuracy": float(accuracy_score(y, out.predicted)),
        "log_loss": float(log_loss(y, probs, labels=[0,1,2])),
        "brier_multiclass": float(np.mean(np.sum((probs - np.eye(3)[y])**2, axis=1))),
    }
