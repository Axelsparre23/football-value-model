"""Tests for provider alias canonicalization and fixture deduplication."""
import unittest

import pandas as pd

from data_manager import canonicalize_team_name, deduplicate_fixtures


class FixtureDeduplicationTests(unittest.TestCase):
    def test_known_la_liga_aliases_use_historical_names(self):
        self.assertEqual(canonicalize_team_name("Levante UD", "SP1"), "Levante")
        self.assertEqual(canonicalize_team_name("Elche CF", "SP1"), "Elche")
        self.assertEqual(canonicalize_team_name("Levante", "SP1"), "Levante")

    def test_alias_duplicates_merge_and_keep_non_null_odds(self):
        raw = pd.DataFrame([
            {
                "Date": "2026-11-23",
                "League": "SP1",
                "HomeTeam": "Levante",
                "AwayTeam": "Elche",
                "FTHG": 1,
                "FTAG": 1,
                "AvgCH": 2.00,
                "AvgCD": 3.58,
                "AvgCA": 3.49,
            },
            {
                "Date": "2026-11-23 20:00:00",
                "League": "SP1",
                "HomeTeam": "Levante UD",
                "AwayTeam": "Elche CF",
                "FTHG": 1,
                "FTAG": 1,
                "AvgCH": float("nan"),
                "AvgCD": float("nan"),
                "AvgCA": float("nan"),
            },
        ])

        result = deduplicate_fixtures(raw)

        self.assertEqual(len(result), 1)
        row = result.iloc[0]
        self.assertEqual(row.HomeTeam, "Levante")
        self.assertEqual(row.AwayTeam, "Elche")
        self.assertEqual((row.FTHG, row.FTAG), (1, 1))
        self.assertEqual((row.AvgCH, row.AvgCD, row.AvgCA), (2.00, 3.58, 3.49))

    def test_different_leagues_and_opponents_are_not_merged(self):
        raw = pd.DataFrame([
            {"Date": "2026-11-23", "League": "SP1", "HomeTeam": "Levante", "AwayTeam": "Elche", "FTHG": 1, "FTAG": 1},
            {"Date": "2026-11-23", "League": "E0", "HomeTeam": "Levante", "AwayTeam": "Elche", "FTHG": 2, "FTAG": 0},
            {"Date": "2026-11-23", "League": "SP1", "HomeTeam": "Levante", "AwayTeam": "Barcelona", "FTHG": 0, "FTAG": 2},
        ])

        result = deduplicate_fixtures(raw)

        self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
