"""Leakage-safe weekly replay for the live six-league model.

Reconstructs forecasts for every completed fixture in a date window using only
results dated before each matchday. Exports one row per fixture, with actual
score, Elo, rest-adjusted Dixon-Coles, and closing-market probabilities where
the source data contains valid 1X2 odds.

Run:
    python research/weekly_replay.py
    python research/weekly_replay.py --start 2026-11-23 --end 2026-11-29
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from data_manager import download_data, deduplicate_fixtures, LEAGUES
from advanced_model import elo_history, elo_probabilities, rest_days
from football_value_model_v3 import DixonColesModel, dixon_coles_tau, odds_of, devig


OUTCOMES = {"H": 0, "D": 1, "A": 2}


def _market_source(row):
    candidates = [
        (("AvgCH", "AvgCD", "AvgCA"), "Football-Data average closing odds"),
        (("AvgH", "AvgD", "AvgA"), "Football-Data average odds"),
        (("B365CH", "B365CD", "B365CA"), "Bet365 closing odds"),
        (("B365H", "B365D", "B365A"), "Bet365 odds"),
    ]
    for cols, label in candidates:
        values = [pd.to_numeric(row.get(c), errors="coerce") for c in cols]
        if all(pd.notna(v) and 1.01 <= float(v) <= 100 for v in values):
            return label
    return "Unavailable"


def _actual(row):
    if row.FTHG > row.FTAG:
        return "H"
    if row.FTHG == row.FTAG:
        return "D"
    return "A"


def _dc_live_probabilities(model, training, home, away, kickoff):
    # Match the app's rest-day adjustment and 0..10 score matrix.
    base_hg, base_ag = model.expected_goals(home, away)
    home_rest = rest_days(training, home, kickoff)
    away_rest = rest_days(training, away, kickoff)
    adjustment = 0.0
    if home_rest is not None and away_rest is not None:
        adjustment = float(np.clip((home_rest - away_rest) * 0.012, -0.10, 0.10))
    lh = float(np.clip(base_hg + adjustment, 0.05, 5.5))
    la = float(np.clip(base_ag - adjustment, 0.05, 5.5))
    goals = np.arange(11)
    matrix = np.outer(poisson.pmf(goals, lh), poisson.pmf(goals, la))
    for x in range(2):
        for y in range(2):
            matrix[x, y] *= dixon_coles_tau(x, y, lh, la, model.rho)
    matrix = np.maximum(matrix, 0.0)
    total = matrix.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid Dixon-Coles score matrix")
    matrix /= total
    return np.array([
        np.tril(matrix, -1).sum(),
        np.trace(matrix),
        np.triu(matrix, 1).sum(),
    ]), lh, la


def _metrics(frame, prefix):
    cols = [f"{prefix}_home", f"{prefix}_draw", f"{prefix}_away"]
    usable = frame.dropna(subset=cols + ["actual_outcome"])
    if usable.empty:
        return {"matches": 0, "brier": None, "log_loss": None, "rps": None, "accuracy": None}
    p = usable[cols].to_numpy(dtype=float)
    p = np.clip(p, 1e-8, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    y = usable.actual_outcome.map(OUTCOMES).to_numpy(dtype=int)
    one_hot = np.eye(3)[y]
    cumulative_p = np.cumsum(p, axis=1)[:, :2]
    cumulative_y = np.cumsum(one_hot, axis=1)[:, :2]
    return {
        "matches": int(len(y)),
        "brier": float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
        "log_loss": float(-np.mean(np.log(p[np.arange(len(y)), y]))),
        "rps": float(np.mean(np.sum((cumulative_p - cumulative_y) ** 2, axis=1) / 2.0)),
        "accuracy": float(np.mean(p.argmax(axis=1) == y)),
    }


def _paired_brier(frame, first, second, seed=20261129, samples=10000):
    cols_a = [f"{first}_home", f"{first}_draw", f"{first}_away"]
    cols_b = [f"{second}_home", f"{second}_draw", f"{second}_away"]
    usable = frame.dropna(subset=cols_a + cols_b + ["actual_outcome"])
    if len(usable) < 2:
        return {"matches": int(len(usable)), "mean_difference": None, "ci95": [None, None]}
    y = usable.actual_outcome.map(OUTCOMES).to_numpy(dtype=int)
    target = np.eye(3)[y]
    a = usable[cols_a].to_numpy(dtype=float)
    b = usable[cols_b].to_numpy(dtype=float)
    a = np.clip(a, 1e-8, 1.0); a /= a.sum(axis=1, keepdims=True)
    b = np.clip(b, 1e-8, 1.0); b /= b.sum(axis=1, keepdims=True)
    diff = np.sum((a - target) ** 2, axis=1) - np.sum((b - target) ** 2, axis=1)
    rng = np.random.default_rng(seed)
    boot = np.mean(diff[rng.integers(0, len(diff), size=(samples, len(diff)))], axis=1)
    return {
        "matches": int(len(diff)),
        "mean_difference": float(np.mean(diff)),
        "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "interpretation": f"Positive means {second} has lower (better) Brier score.",
    }


def replay(data, start, end):
    # Make replay robust to raw multi-provider frames as well as download_data output.
    data = deduplicate_fixtures(data)
    rows = []
    window = data[
        (data.Date.dt.normalize() >= pd.Timestamp(start))
        & (data.Date.dt.normalize() <= pd.Timestamp(end))
    ].copy()
    for league_code, league_name in LEAGUES.items():
        league_data = data[data.League == league_code].sort_values("Date").copy()
        target = window[window.League == league_code].copy()
        if target.empty:
            continue
        for matchday, block in target.groupby(target.Date.dt.normalize(), sort=True):
            # Every fixture on a matchday shares the same pre-match training set.
            training = league_data[league_data.Date.dt.normalize() < matchday].copy()
            if training.empty:
                continue
            elo_rows, ratings = elo_history(training)
            dc_model = None
            dc_error = None
            if len(training) >= 300:
                try:
                    dc_model = DixonColesModel(
                        half_life=240 if league_code == "SWE" else 300,
                        reg=0.04,
                        xg_weight=0.0,
                    ).fit(training, pd.Timestamp(matchday))
                except Exception as exc:
                    dc_error = f"{type(exc).__name__}: {exc}"
            for _, match in block.iterrows():
                home, away = str(match.HomeTeam), str(match.AwayTeam)
                rh, ra = ratings.get(home, 1500.0), ratings.get(away, 1500.0)
                elo_p = elo_probabilities(rh + 65.0 - ra)
                record = {
                    "date": pd.Timestamp(match.Date).date().isoformat(),
                    "league": league_name,
                    "league_code": league_code,
                    "home_team": home,
                    "away_team": away,
                    "actual_score": f"{int(match.FTHG)}-{int(match.FTAG)}",
                    "actual_outcome": _actual(match),
                    "training_matches": int(len(training)),
                    "training_cutoff": pd.Timestamp(training.Date.max()).date().isoformat(),
                    "elo_home": float(elo_p[0]),
                    "elo_draw": float(elo_p[1]),
                    "elo_away": float(elo_p[2]),
                    "dc_home": np.nan,
                    "dc_draw": np.nan,
                    "dc_away": np.nan,
                    "dc_expected_home_goals": np.nan,
                    "dc_expected_away_goals": np.nan,
                    "market_home": np.nan,
                    "market_draw": np.nan,
                    "market_away": np.nan,
                    "market_source": "Unavailable",
                    "odds_home": np.nan,
                    "odds_draw": np.nan,
                    "odds_away": np.nan,
                    "dc_status": dc_error or ("Insufficient pre-match history" if dc_model is None else "OK"),
                }
                if dc_model is not None:
                    try:
                        dc_p, lh, la = _dc_live_probabilities(
                            dc_model, training, home, away, pd.Timestamp(match.Date)
                        )
                        record.update({
                            "dc_home": float(dc_p[0]),
                            "dc_draw": float(dc_p[1]),
                            "dc_away": float(dc_p[2]),
                            "dc_expected_home_goals": lh,
                            "dc_expected_away_goals": la,
                            "dc_status": "OK",
                        })
                    except Exception as exc:
                        record["dc_status"] = f"{type(exc).__name__}: {exc}"
                pair = odds_of(match)
                if pair is not None:
                    market_odds, _best_odds = pair
                    try:
                        market_p = devig(market_odds)
                        record.update({
                            "market_home": float(market_p[0]),
                            "market_draw": float(market_p[1]),
                            "market_away": float(market_p[2]),
                            "market_source": _market_source(match),
                            "odds_home": float(market_odds[0]),
                            "odds_draw": float(market_odds[1]),
                            "odds_away": float(market_odds[2]),
                        })
                    except Exception:
                        pass
                rows.append(record)
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["date", "league", "home_team"]).reset_index(drop=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Replay all six-league forecasts for a historical week.")
    parser.add_argument("--start", default=None, help="Inclusive date YYYY-MM-DD; defaults to six days ago.")
    parser.add_argument("--end", default=None, help="Inclusive date YYYY-MM-DD; defaults to today.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("research"))
    args = parser.parse_args()
    end = pd.Timestamp(args.end).normalize() if args.end else pd.Timestamp.now().normalize()
    start = pd.Timestamp(args.start).normalize() if args.start else end - pd.Timedelta(days=6)
    if start > end:
        parser.error("--start must be on or before --end")

    data = download_data(
        args.data_dir,
        first_start_year=2010,
        leagues=tuple(LEAGUES),
        refresh_current=True,
    )
    result = replay(data, start, end)
    if result.empty:
        raise SystemExit("No completed fixtures found in the selected window.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"weekly_replay_{start.date()}_{end.date()}"
    csv_path = args.output_dir / f"{stem}.csv"
    json_path = args.output_dir / f"{stem}_metrics.json"
    result.to_csv(csv_path, index=False)
    summary = {
        "start": str(start.date()),
        "end": str(end.date()),
        "fixtures": int(len(result)),
        "leagues_present": sorted(result.league.unique().tolist()),
        "matches_with_market_odds": int(result.market_home.notna().sum()),
        "market_coverage_pct": float(result.market_home.notna().mean() * 100),
        "metrics": {
            "elo": _metrics(result, "elo"),
            "dixon_coles": _metrics(result, "dc"),
            "market": _metrics(result, "market"),
        },
        "paired_brier": {
            "elo_vs_market": _paired_brier(result, "elo", "market"),
            "dc_vs_market": _paired_brier(result, "dc", "market"),
            "elo_vs_dc": _paired_brier(result, "elo", "dc"),
        },
        "data_quality": {
            "fixtures_without_market_odds": int(result.market_home.isna().sum()),
            "dixon_coles_failures": int((result.dc_status != "OK").sum()),
            "note": "Market metrics use only fixtures with available valid closing odds. No odds are imputed.",
        },
        "csv": str(csv_path),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nMatch-level results: {csv_path}")
    print(f"Metrics: {json_path}")


if __name__ == "__main__":
    main()
