"""实验 6 离线验收，临时目录隔离日志和样本。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tools_registry as tools


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = patch.multiple(tools, ROOT=self.root, LOG=self.root / "calls.log")
        paths.start()
        self.addCleanup(paths.stop)

    def stats(self, rows):
        data = "".join(json.dumps(row) + "\n" for row in rows)
        (self.root / "combat_stats.jsonl").write_text(data, encoding="utf-8")
        return tools.summarize_stats()

    def test_mixed_versions(self):
        old = dict(cards_played=1, duration_seconds=5)
        current = dict(cards_played=3, duration_seconds=40, schema_version=2)
        result = self.stats([old, current])
        self.assertEqual(result["battles"], 1)
        self.assertEqual(result["duration_med"], 40)

    def test_legacy_only(self):
        self.assertEqual(self.stats([dict(cards_played=1, duration_seconds=5)])["battles"], 1)

    def command(self, *args):
        import subprocess
        import sys
        # 子进程使用临时目录，避免污染真实工具日志。
        import shutil
        for name in ("tools_registry.py", "stats_summary.py"):
            shutil.copyfile(Path(__file__).with_name(name), self.root / name)
        return subprocess.run([sys.executable, "tools_registry.py", *args],
                              cwd=self.root, capture_output=True).returncode

    def test_denied_exit(self):
        self.assertEqual(self.command("state", "../outside.png"), 1)
        record = json.loads((self.root / "tool_calls.log").read_text(encoding="utf8"))
        self.assertTrue(record["denied"])

    def test_cli_status(self):
        self.assertEqual(self.command("stats"), 1)
        self.stats([dict(cards_played=3, duration_seconds=40, schema_version=2)])
        self.assertEqual(self.command("stats"), 0)
        self.assertEqual(self.command("unknown"), 2)
