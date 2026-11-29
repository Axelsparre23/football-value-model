"""Multi-source football data loader.

Historical top-five results: Football-Data.co.uk (2010/11 onward).
Historical Allsvenskan results: Swedish Football Dataset (2011–2025, CC BY 4.0).
Current-season results/fixtures: open-matchday GitHub dataset.
The providers have uneven match-stat coverage; missing values stay NaN.
"""
from __future__ import annotations
from pathlib import Path
import re
import time
import unicodedata
import pandas as pd
import requests

LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
    "SWE": "Allsvenskan",
}
OPEN_MATCHDAY = {
    "E0": ("ENG_1_premier-league", "2627"),
    "SP1": ("ESP_1_la-liga", "2627"),
    "D1": ("GER_1_bundesliga", "2627"),
    "I1": ("ITA_1_serie-a", "2627"),
    "F1": ("FRA_1_ligue-1", "2627"),
    "SWE": ("SWE_1_allsvenskan", "2026"),
}
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
SWEDISH_HISTORY_URL = "https://raw.githubusercontent.com/Mongosaurusrex/swedish-football-dataset/main/data/raw/SE1_2011_2025.csv"
OPEN_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/{folder}/results_{season}.csv"
USER_AGENT = "FootballValueModel/2.0 (personal research project)"


# Explicit, league-scoped aliases for provider naming differences. Canonical
# names follow the historical Football-Data naming where that source exists.
# Keep this list conservative: fuzzy or suffix-stripping rules can merge
# different clubs incorrectly.
TEAM_ALIASES = {
    "SP1": {
        "Levante UD": "Levante",
        "Elche CF": "Elche",
    },
    "SWE": {
        "BP": "IF Brommapojkarna",
        "Hammarby": "Hammarby IF",
        "Djurgården": "Djurgårdens IF",
    },
}


def _team_name_key(name: object) -> str:
    """Accent- and punctuation-insensitive key, without deleting club identity."""
    value = unicodedata.normalize("NFKD", str(name).strip().casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "", value)


_ALIAS_LOOKUP = {
    league: {_team_name_key(alias): canonical for alias, canonical in aliases.items()}
    for league, aliases in TEAM_ALIASES.items()
}


def canonicalize_team_name(name: object, league_code: str) -> str:
    """Map a known provider alias to its league-specific canonical team name."""
    original = str(name).strip()
    return _ALIAS_LOOKUP.get(str(league_code), {}).get(_team_name_key(original), original)


def deduplicate_fixtures(data: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize team aliases and merge duplicate provider rows safely.

    Fixture identity is league + calendar date + home team + away team. Groupby
    last() preserves the last non-null value independently per column, so a
    current-results provider cannot erase closing odds supplied by Football-Data.
    """
    if data.empty:
        return data.copy()
    required = {"Date", "League", "HomeTeam", "AwayTeam"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Fixture data missing required columns: {sorted(missing)}")

    out = data.copy()
    out["Date"] = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
    out = out.dropna(subset=["Date", "League", "HomeTeam", "AwayTeam"]).copy()
    out["HomeTeam"] = [
        canonicalize_team_name(name, league)
        for name, league in zip(out["HomeTeam"], out["League"])
    ]
    out["AwayTeam"] = [
        canonicalize_team_name(name, league)
        for name, league in zip(out["AwayTeam"], out["League"])
    ]
    out["_fixture_date"] = out["Date"].dt.normalize()
    out = (
        out.sort_values(["Date", "League"], kind="stable")
        .groupby(
            ["_fixture_date", "League", "HomeTeam", "AwayTeam"],
            as_index=False,
            sort=False,
            dropna=False,
        )
        .last()
        .drop(columns=["_fixture_date"])
        .sort_values(["Date", "League"], kind="stable")
        .reset_index(drop=True)
    )
    return out

def season_codes(first_start_year: int = 2010, current_start_year: int | None = None) -> list[str]:
    now = pd.Timestamp.utcnow()
    current_start_year = current_start_year or (now.year if now.month >= 7 else now.year - 1)
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first_start_year, current_start_year + 1)]

def _normalise_open_matchday(raw: pd.DataFrame, league_code: str) -> pd.DataFrame:
    mapping = {
        "date": "Date", "home": "HomeTeam", "away": "AwayTeam",
        "ft_home": "FTHG", "ft_away": "FTAG",
        "home_shots": "HS", "away_shots": "AS",
        "home_sot": "HST", "away_sot": "AST",
        "home_corners": "HC", "away_corners": "AC",
        "home_fouls": "HF", "away_fouls": "AF",
        "home_yellow": "HY", "away_yellow": "AY",
        "home_red": "HR", "away_red": "AR",
    }
    out = raw.rename(columns=mapping).copy()
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    if not set(required).issubset(out.columns):
        raise ValueError("Open-matchday file is missing required result columns.")
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    for col in ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = float("nan")
    out["League"] = league_code
    return out.dropna(subset=required).copy()

def _normalise_allsvenskan_current(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert the current Allsvenskan fixture export to completed match results."""
    required = {
        "team_h_name", "team_a_name", "team_h_score", "team_a_score",
        "kickoff_time", "finished",
    }
    if not required.issubset(raw.columns):
        raise ValueError("Allsvenskan current-season file is missing required columns.")

    out = pd.DataFrame({
        "Date": pd.to_datetime(raw["kickoff_time"], utc=True, errors="coerce")
                  .dt.tz_convert("Europe/Stockholm").dt.tz_localize(None),
        "HomeTeam": raw["team_h_name"].astype(str).str.strip(),
        "AwayTeam": raw["team_a_name"].astype(str).str.strip(),
        "FTHG": pd.to_numeric(raw["team_h_score"], errors="coerce"),
        "FTAG": pd.to_numeric(raw["team_a_score"], errors="coerce"),
    })
    # Canonicalize aliases after assigning the league below.
    finished = raw["finished"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    out = out.loc[finished].copy()
    out["League"] = "SWE"
    out = out.dropna(subset=["Date", "FTHG", "FTAG"]).copy()
    out["HomeTeam"] = out["HomeTeam"].map(lambda name: canonicalize_team_name(name, "SWE"))
    out["AwayTeam"] = out["AwayTeam"].map(lambda name: canonicalize_team_name(name, "SWE"))
    return out

def download_data(cache_dir: Path = Path("data/cache"), first_start_year: int = 2016,
                  leagues: tuple[str, ...] = tuple(LEAGUES), refresh_current: bool = True) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    frames, failures = [], []

    # Historical results and odds for the five European leagues.
    top_five = [code for code in leagues if code in ("E0", "SP1", "D1", "I1", "F1")]
    if top_five:
        seasons = season_codes(first_start_year)
        current = seasons[-1]
        for season in seasons:
            for league in top_five:
                path = cache_dir / f"{season}_{league}.csv"
                if not path.exists() or (refresh_current and season == current):
                    try:
                        response = session.get(BASE_URL.format(season=season, league=league), timeout=20)
                        if response.status_code == 404:
                            failures.append(f"Football-Data {season}/{league}: not published")
                            continue
                        response.raise_for_status()
                        if response.content.strip():
                            path.write_bytes(response.content)
                    except requests.RequestException as exc:
                        failures.append(f"Football-Data {season}/{league}: {exc}")
                        if not path.exists():
                            continue
                    time.sleep(0.12)
                if path.exists():
                    try:
                        raw = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
                        if {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(raw.columns):
                            raw["League"] = league
                            frames.append(raw)
                    except Exception as exc:
                        failures.append(f"{path.name}: {exc}")

    # Historical Allsvenskan results (2011–2025). This source contains scores,
    # dates and teams, but not the detailed match statistics in the top-five feed.
    if "SWE" in leagues:
        path = cache_dir / "allsvenskan_2011_2025.csv"
        if not path.exists():
            try:
                response = session.get(SWEDISH_HISTORY_URL, timeout=30)
                response.raise_for_status()
                path.write_bytes(response.content)
            except requests.RequestException as exc:
                failures.append(f"Swedish historical dataset: {exc}")
        if path.exists():
            try:
                raw = pd.read_csv(path, encoding="utf-8")
                required = {"date", "home_team", "away_team", "home_goals", "away_goals"}
                if not required.issubset(raw.columns):
                    raise ValueError("Swedish historical file is missing required columns.")
                historical = pd.DataFrame({
                    "Date": pd.to_datetime(raw["date"], dayfirst=True, errors="coerce"),
                    "HomeTeam": raw["home_team"].astype(str),
                    "AwayTeam": raw["away_team"].astype(str),
                    "FTHG": pd.to_numeric(raw["home_goals"], errors="coerce"),
                    "FTAG": pd.to_numeric(raw["away_goals"], errors="coerce"),
                    "League": "SWE",
                })
                frames.append(historical.dropna(subset=["Date", "FTHG", "FTAG"]))
            except Exception as exc:
                failures.append(f"{path.name}: {exc}")

    # Current-season results/fixtures for all six leagues, including Allsvenskan.
    for league in leagues:
        folder_season = OPEN_MATCHDAY.get(league)
        if not folder_season:
            continue
        folder, season = folder_season
        path = cache_dir / f"open_matchday_{league}_{season}.csv"
        if not path.exists() or refresh_current:
            try:
                response = session.get(OPEN_URL.format(folder=folder, season=season), timeout=25)
                response.raise_for_status()
                path.write_bytes(response.content)
            except requests.RequestException as exc:
                failures.append(f"open-matchday {league}: {exc}")
        if path.exists():
            try:
                raw = pd.read_csv(path)
                frames.append(_normalise_open_matchday(raw, league))
            except Exception as exc:
                failures.append(f"{path.name}: {exc}")

    # The Allsvenskan historical archive ends in 2025. Use the current-season
    # fixture export from the public Fantasy Allsvenskan API mirror for 2026
    # completed scores; it is refreshed several times daily upstream.
    if "SWE" in leagues:
        season = pd.Timestamp.now().year
        path = cache_dir / f"allsvenskan_current_{season}.csv"
        if not path.exists() or refresh_current:
            try:
                url = f"https://raw.githubusercontent.com/TopMarx/allsvenskan/main/data/{season}/csv/fixtures.csv"
                response = session.get(url, timeout=30)
                response.raise_for_status()
                path.write_bytes(response.content)
            except requests.RequestException as exc:
                failures.append(f"Allsvenskan current-season feed: {exc}")
        if path.exists():
            try:
                raw = pd.read_csv(path)
                current = _normalise_allsvenskan_current(raw)
                if not current.empty:
                    frames.append(current)
                else:
                    failures.append("Allsvenskan current-season feed contained no completed results.")
            except Exception as exc:
                failures.append(f"{path.name}: {exc}")

    if not frames:
        raise RuntimeError("No match data loaded. Check internet access and provider availability.")

    data = pd.concat(frames, ignore_index=True, sort=False)
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    for col in ("FTHG", "FTAG"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    data = data[(data.FTHG >= 0) & (data.FTAG >= 0)]
    # Canonicalize provider team aliases before merging cross-source fixtures.
    data = deduplicate_fixtures(data)
    for col in ["HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]:
        if col not in data:
            data[col] = float("nan")
    data["HomeXG"] = float("nan")
    data["AwayXG"] = float("nan")
    data.attrs["download_failures"] = failures
    return data
