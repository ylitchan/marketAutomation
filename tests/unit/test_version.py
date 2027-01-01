import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from trading.version import strategy_version


class StrategyVersionTests(unittest.TestCase):
    def test_fingerprint_includes_nested_sources_but_not_line_endings_or_runtime_data(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "strategy" / "autobn" / "entry.py"
        source.parent.mkdir(parents=True)
        (root / "app.py").write_bytes(b"pass\n")
        source.write_bytes(b"LIMIT = 1\r\n")
        original = strategy_version(root)
        self.assertRegex(original, r"^[0-9a-f]{16}$")
        source.write_bytes(b"LIMIT = 1\n")
        (root / "state.json").write_bytes(b"{}")
        self.assertEqual(strategy_version(root), original)
        source.write_bytes(b"LIMIT = 2\n")
        self.assertNotEqual(strategy_version(root), original)

    def test_missing_source_does_not_invent_a_version(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with self.assertLogs(level="ERROR"):
            self.assertIsNone(strategy_version(root / "missing"))
