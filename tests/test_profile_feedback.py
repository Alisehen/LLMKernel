from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from prompts.branch_search import schedule
from prompts.structure_audit import executions
from run_nsys import _graph_options, summarize


class ProfileFeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "kernels.csv"
        self.csv.write_text("Name,Instances,Total Time (ns),Avg (ns)\n"
                            "copy,5,400000,80000\n"
                            "_input_projection,60,11127772,185462.9\n")

    def test_normalize_report_and_keep_audit_names(self):
        report = summarize(self.csv, repeats=10, latency_ms=18.30435)
        self.assertIn("6 launches/forward, 1.1128 ms/forward, 6.08% of benchmark", report)
        self.assertIn("Benchmark minus sum: +17.152 ms", report)
        self.assertIn("0.5 launches/forward", report)
        self.assertEqual(executions(report), ["_input_projection", "copy"])
        self.assertEqual(executions("old: 60 launches, 0.1 ms/launch"), ["old"])

    def test_separate_timings_may_disagree(self):
        report = summarize(self.csv, repeats=10, latency_ms=1)
        self.assertIn("115.3%", report)
        self.assertIn("Benchmark minus sum: -0.15278 ms", report)
        self.assertIn("Benchmark unavailable", summarize(self.csv, repeats=5))
        with self.assertRaises(ValueError):
            summarize(self.csv, repeats=0)

    @patch("run_nsys.subprocess.check_output")
    def test_graph_option_is_capability_gated(self, help_output):
        self.addCleanup(_graph_options.cache_clear)
        help_output.return_value = "--cuda-graph-trace=<granularity>"
        self.assertEqual(_graph_options("new"), ["--cuda-graph-trace=node"])
        help_output.return_value = "--trace"
        self.assertEqual(_graph_options("old"), [])

    def test_stop_reassessment_respects_policy(self):
        miss = dict(outcome="insufficient_gain", correctness="passed")
        def prompt(history, enabled=True):
            return schedule("adaptive_3", "B0", "{}", True, history, allow_stop=enabled)
        self.assertIn("Choose stop", prompt([miss, miss]))
        self.assertNotIn("Choose stop", prompt([miss, miss], False))
        self.assertNotIn("Choose stop", prompt([miss]))
        self.assertNotIn("Choose stop", prompt([miss, dict(miss, outcome="accepted")]))
