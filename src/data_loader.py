import time
import requests
from src.config import HEADERS, BASE_URL, RAPIDAPI_HEADERS, RAPIDAPI_BASE_URL


def get_matches(season, max_retries=3):
    """Fetch matches from football-data.org API with retry logic."""
    url = f"{BASE_URL}/competitions/PL/matches?season={season}"
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 429:
                # Rate limited — back off and retry
                wait = int(r.headers.get("X-RequestCounter-Reset", 60))
                time.sleep(min(wait, 60))
                continue
            r.raise_for_status()
            return r.json()["matches"]
        except requests.exceptions.HTTPError as e:
            if r.status_code == 403:
                raise PermissionError(
                    f"Season {season} not available on your API tier"
                ) from e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
        except requests.exceptions.RequestException:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    return []


def _normalize_rapidapi_match(match):
    """Convert a RapidAPI match object to football-data.org format."""
    home_score = None
    away_score = None

    if match.get("isFinished"):
        home_team = match.get("homeTeam", "")
        away_team = match.get("awayTeam", "")
        home_goals = 0
        away_goals = 0
        for event in match.get("matchEvents", []):
            if event.get("type") == "GoalEvent":
                team = event.get("team", "")
                if team == home_team:
                    home_goals += 1
                elif team == away_team:
                    away_goals += 1
        home_score = home_goals
        away_score = away_goals

    status = "FINISHED" if match.get("isFinished") else "TIMED"

    return {
        "utcDate": match.get("date", ""),
        "homeTeam": {"name": match.get("homeTeam", "")},
        "awayTeam": {"name": match.get("awayTeam", "")},
        "score": {
            "fullTime": {
                "home": home_score,
                "away": away_score,
            }
        },
        "status": status,
    }


def get_rapidapi_matches():
    """Fetch current season matches from the RapidAPI Premier League API.

    Returns matches normalized to the same format as football-data.org,
    or None if the API is unavailable.
    """
    if not RAPIDAPI_HEADERS:
        return None

    try:
        url = f"{RAPIDAPI_BASE_URL}/matches"
        r = requests.get(url, headers=RAPIDAPI_HEADERS, timeout=10)
        r.raise_for_status()
        data = r.json()

        matches = data if isinstance(data, list) else data.get("matches", [])
        if not matches:
            return None
        return [_normalize_rapidapi_match(m) for m in matches]
    except Exception:
        return None


def get_current_season_matches(season=2025):
    """Fetch current season matches, trying RapidAPI first then falling back
    to football-data.org.

    Returns a tuple of (matches_list, source_name).
    """
    rapid_matches = get_rapidapi_matches()
    if rapid_matches and len(rapid_matches) > 0:
        return rapid_matches, "RapidAPI"

    matches = get_matches(season)
    return matches, "football-data.org"
