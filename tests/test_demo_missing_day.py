"""Check the public demo as a visitor runs it, including the gap and the final day."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MissingDayDemoTest(unittest.TestCase):
    def test_quickstart_matches_readme(self):
        result = subprocess.run(
            [sys.executable, "-I", "scripts/demo_missing_day.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[2].split(), ["2025-01-01", "100", "120"])
        self.assertEqual(lines[3].split(), ["2025-01-02", "120", "unavailable", "(missing", "day)"])
        self.assertEqual(lines[4].split(), ["2025-01-04", "95", "105"])
        self.assertEqual(lines[5].split(), ["2025-01-05", "105", "unavailable", "(end", "of", "sample)"])
        self.assertIn("```text\n" + result.stdout + "```", (ROOT / "README.md").read_text())


if __name__ == "__main__":
    unittest.main()
