import json
import unittest
from types import SimpleNamespace

from prompts.branch_search import schedule, search_options, seed_decision
from prompts.inner import diagnosis, parse_plan, scope_instruction


class AdaptiveSearchTests(unittest.TestCase):
    def options(self, **overrides):
        defaults = dict(branch_hco=True, joint_tuning=True, restructure=True, branch_policy="restructure",
                        matched_seed_budget=False, num_seeds=2)
        return search_options(SimpleNamespace(**{**defaults, **overrides}))

    def test_controls(self):
        self.assertEqual(self.options(), dict(adaptive_seeds=True, early_stop=True))
        for override in (dict(joint_tuning=False), dict(restructure=False),
                         dict(matched_seed_budget=True), dict(matched_seed_budget=True, num_seeds=1),
                         dict(joint_tuning=False, restructure=False), dict(branch_policy="fixed")):
            self.assertFalse(any(self.options(**override).values()))
        self.assertEqual(self.options(no_early_stop=True), dict(adaptive_seeds=True, early_stop=False))
        self.assertEqual(self.options(no_adaptive_seeds=True), dict(adaptive_seeds=False, early_stop=True))

    def test_independent_seed_decision(self):
        result = seed_decision('{"worth_optimizing":"no","second_seed":"split K","seed_reason":"few blocks"}')
        self.assertEqual(result, dict(generate=True, structure="split K", reason="few blocks"))
        for reply in ('{"worth_optimizing":"yes","second_seed":""}', 'bad', '[]', '{}',
                      '{"second_seed":true}', '{"second_seed":"none"}'):
            self.assertFalse(seed_decision(reply)["generate"])

    def test_stop_requires_evidence_and_enabled_policy(self):
        stop = '{"action":"stop","why":"Single streaming pass and no redundant stores."}'
        self.assertIn('"stop"', diagnosis("", branch_hco=True, allow_stop=True))
        self.assertNotIn('"stop"', diagnosis("", branch_hco=True))
        self.assertEqual(parse_plan(stop, branches=["B0"], allow_stop=True)["action"], "stop")
        with self.assertRaises(ValueError):
            parse_plan(stop, branches=["B0"])
        with self.assertRaises(ValueError):
            parse_plan('{"action":"stop"}', branches=["B0"], allow_stop=True)

    def test_restructure_without_redundant_direction(self):
        proposal = dict(action="restructure", branch="B0", structure="CTA-local spatial staging",
                        limit="Repeated patch loads", mechanism="Reuse staged pixels across taps",
                        why="Patch gather dominates")
        plan = parse_plan(json.dumps(proposal), branches=["B0"], allow_restructure=True)
        self.assertEqual(plan["direction"], proposal["mechanism"])
        self.assertEqual(scope_instruction(plan).count(proposal["mechanism"]), 1)
        with self.assertRaises(ValueError):
            parse_plan(json.dumps(proposal), branches=["B0"])
        proposal["direction"] = "Share pixels within a CTA"
        plan = parse_plan(json.dumps(proposal), branches=["B0"], allow_restructure=True)
        self.assertIn(proposal["direction"], scope_instruction(plan))
        del proposal["mechanism"]
        with self.assertRaises(ValueError):
            parse_plan(json.dumps(proposal), branches=["B0"], allow_restructure=True)

    def test_joint_guidance_and_first_miss(self):
        missed = dict(outcome="insufficient_gain", correctness="passed")
        prompt = schedule("adaptive_2", "B0", "{}", True, [missed])
        self.assertIn("coupled", prompt)
        self.assertIn("new dataflow", prompt)
        fixed = schedule("block_tiling", "B0", "{}", False, [missed], allow_joint=False)
        self.assertNotIn("coupled", fixed)
        self.assertNotIn("new dataflow", fixed)
        self.assertNotIn("coupled", schedule("adaptive_2", "B0", "{}", True,
                                             [dict(missed, correctness="failed")]))
        plan = dict(action="joint", dimensions=["P", "T"], direction="Rebalance", why="Low parallelism")
        self.assertIn("each advised dimension", scope_instruction(plan))
        self.assertNotIn("each advised dimension", scope_instruction(dict(plan, action="local")))
        self.assertNotIn("P+T", diagnosis("", branch_hco=True, dimension="T"))

    def test_evidence_and_action_comparison_follow_enabled_options(self):
        for axis in (None, "T"):
            header = diagnosis("", branch_hco=True, dimension=axis)
            self.assertNotIn('"potential"', header)
        full = schedule("adaptive_1", "B0", "{}", True)
        self.assertIn("Compare local, joint, restructure from the first decision", full)
        self.assertIn("No prior tuning failure", full)
        self.assertNotIn("potential", full)
        self.assertIn("work removed per forward", full)
        self.assertIn("main added cost", full)
        legacy = dict(action="local", branch="B0", why="loads", direction="reuse", potential="high")
        self.assertNotIn("potential", parse_plan(json.dumps(legacy), branches=["B0"]))
        self.assertIn("Compare local, joint from", schedule("adaptive_1", "B0", "{}", False))
        fixed = schedule("grid_and_parallel", "B0", "{}", True, allow_joint=False)
        self.assertIn("Compare local, restructure from", fixed)
        self.assertNotIn("joint", fixed)
        self.assertNotIn("Compare local", schedule("grid_and_parallel", "B0", "{}", False,
                                                  allow_joint=False))
