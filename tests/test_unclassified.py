import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires the EGG torch environment")
class ReviewTests(unittest.TestCase):
    def test_cache_must_refresh_after_update(self):
        from utils.compile_and_run import _check_weight_update

        class Cached(torch.nn.Module):
            def __init__(self, stale):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2))
                self.stale = stale
                self.version = None

            def forward(self, x):
                if self.version is None or (not self.stale and self.version != self.weight._version):
                    self.saved = self.weight.detach().clone()
                    self.version = self.weight._version
                return x * self.saved

        def check(stale):
            ref, test = Cached(False), Cached(stale)
            inputs = [torch.ones(2)]
            test(*inputs)
            return _check_weight_update(ref, test, inputs, lambda x: x, 1e-3, 1e-2)

        self.assertEqual(check(False), "passed")
        with self.assertRaisesRegex(ValueError, "weight update"):
            check(True)

    @unittest.skipIf(sys.version_info < (3, 10), "main uses Python 3.10 syntax")
    def test_unknown_only_competes_at_final_selection(self):
        import main
        for enabled, update_ok in [(False, True), (True, False), (True, True)]:
            with self.subTest(enabled=enabled, update_ok=update_ok), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                def kernel(name, ms):
                    return SimpleNamespace(code=name, code_path=folder/name, score=1/ms,
                                           metrics=dict(runnable=True, max_abs_err=0, test_latency_ms={"avg": ms}))
                parent = main.BeamCandidate(kernel=kernel("parent", 2), runnable=True,
                                            score=0.5, ncu_block="f: 1 launches/forward, 2 ms")
                args = SimpleNamespace(device=0, warmup=1, repeat=1, tol=.01, rtol=.01, gpu="test",
                                       profiler="nsys", model="single", num_steps=2, inner_min_gain=.02,
                                       tuning_seconds=300, joint_tuning=True, restructure=enabled)
                stats = dict(valid_plans=0, generated_candidates=0, verified_candidates=0, best_updates=0,
                             early_stop=True)
                replies = iter([dict(action="local", dimensions=["T"], branch="B0", direction="tile",
                                     why="reuse"), dict(action="stop", why="no new option")])
                def bench(probe, **kwargs):
                    if "check_weight_update" in kwargs:
                        checking = kwargs["check_weight_update"]
                        probe.metrics = kernel("probe", 1 if checking else 2).metrics
                        if checking:
                            probe.metrics["weight_update_check"] = "passed" if update_ok else "not_verified"

                with patch.object(main, "_llm_to_kernel", return_value=kernel("proposal", 1)), \
                     patch.object(main, "_bench_and_score", side_effect=bench), \
                     patch.object(main, "build_optimization_prompt", return_value=""), \
                     patch.object(main, "profile_nsys", return_value=""), \
                     patch.object(main, "compare_forms", return_value=dict(relation="unknown", reason="ambiguous")):
                    winner = main._refine_inner(parent, folder/"task.py", args,
                        lambda *a, **kw: json.dumps(next(replies)), folder, folder, folder,
                        folder/"log", 1., "", 0, [], [], stats, pool=[parent])
                trace = list(map(json.loads, (folder/"inner_trace.jsonl").read_text().splitlines()))
                self.assertEqual(trace[1]["parent"], str(parent.kernel.code_path))
                self.assertEqual(stats["best_updates"], 0)
                self.assertEqual("final_only" in trace[0], enabled)
                self.assertEqual(winner.kernel.code, "proposal" if enabled and update_ok else "parent")
                if enabled:
                    self.assertEqual(stats["final_selection"]["winner_structure_unconfirmed"], update_ok)
