"""Tests for attaching external closing-odds snapshots to historical fixtures."""
import unittest
from unittest.mock import patch

import pandas as pd

from research.weekly_replay import (
    attach_odds_history, load_odds_history, _team_key, _odds_team_key
)


class OddsHistoryJoinTests(unittest.TestCase):
    def test_league_scoped_aliases_match_provider_names(self):
        self.assertEqual(
            _odds_team_key("Nott'm Forest", "E0"),
            _odds_team_key("Nottingham Forest", "E0"),
        )

    def test_exact_fixture_join_is_date_and_league_scoped(self):
        matches = pd.DataFrame([
            {
                "Date": pd.Timestamp("2026-11-23"),
                "League": "SP1",
                "HomeTeam": "Levante",
                "AwayTeam": "Elche",
                "FTHG": 1,
                "FTAG": 1,
            },
            {
                "Date": pd.Timestamp("2026-11-23"),
                "League": "E0",
                "HomeTeam": "Levante",
                "AwayTeam": "Elche",
                "FTHG": 2,
                "FTAG": 0,
            },
        ])
        odds = pd.DataFrame([
            {
                "_odds_date": pd.Timestamp("2026-11-23"),
                "_odds_league": "SP1",
                "_odds_home_key": _odds_team_key("Levante UD", "SP1"),
                "_odds_away_key": _odds_team_key("Elche CF", "SP1"),
                "PinnacleCH": 2.10,
                "PinnacleCD": 3.40,
                "PinnacleCA": 3.60,
            }
        ])

        result = attach_odds_history(matches, odds)

        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result.loc[0, "PinnacleCH"], 2.10)
        self.assertTrue(pd.isna(result.loc[1, "PinnacleCH"]))
        self.assertEqual(result.loc[0, "FTHG"], 1)

    @patch("requests.get")
    def test_download_parses_1x2_rows_from_match_url(self, mock_get):
        class Response:
            content = (
                b"match_url,date_uk,market,close_1,close_x,close_2\n"
                b"https://oddshistory.io/match/2026-11-27-nottingham-forest-vs-chelsea,"
                b"27/11/2026,1X2,2.60,3.37,2.87\n"
                b"https://oddshistory.io/match/2026-11-27-nottingham-forest-vs-chelsea,"
                b"27/11/2026,AH,2.0,,\n"
            )
            def raise_for_status(self):
                return None

        def fake_get(url, **kwargs):
            if "premier-league" in url:
                return Response()
            raise RuntimeError("No fixture for this mocked league URL")

        mock_get.side_effect = fake_get
        odds, failures = load_odds_history("2026-11-23", "2026-11-29")

        self.assertEqual(len(failures), 4)
        self.assertTrue(all(not failure.startswith("E0/") for failure in failures))
        self.assertEqual(len(odds), 1)
        row = odds.iloc[0]
        self.assertEqual(row["_odds_home_key"], _team_key("nottingham forest"))
        self.assertEqual(row["_odds_away_key"], _team_key("chelsea"))
        self.assertEqual((row.PinnacleCH, row.PinnacleCD, row.PinnacleCA),
                         (2.60, 3.37, 2.87))

    def test_empty_odds_leave_results_unchanged(self):
        matches = pd.DataFrame([
            {"Date": pd.Timestamp("2026-11-23"), "League": "E0",
             "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 1, "FTAG": 0}
        ])
        result = attach_odds_history(matches, pd.DataFrame())
        pd.testing.assert_frame_equal(result, matches)


if __name__ == "__main__":
    unittest.main()
