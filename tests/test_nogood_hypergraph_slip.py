import json
import math
import pathlib
import random
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import nogood_hypergraph_slip as nh


class TestNogoodHypergraphSlip(unittest.TestCase):
    def test_exact_bipartite_rewiring_preserves_degree_and_width(self):
        rng = random.Random(42)
        edges = [(0, 1, 2), (1, 2, 3), (2, 3, 4), (0, 3, 5), (0, 4, 5), (1, 4, 5)]
        for _ in range(25):
            rw = nh.rewire_hypergraph_exact(6, edges, rng, swaps_per_incidence=10)
            self.assertTrue(nh.verify_degree_width_preservation(6, edges, rw))

    def test_ternary_unit_prop_squish_and_slip(self):
        nodes = ["A", "B", "C", "D"]
        layers = {"A": "L0", "B": "L1", "C": "L2", "D": "L3"}
        edges = [(0, 1, 2), (2, 3)]
        res = nh.simulate_cdcl_unit_prop_cascade(4, nodes, layers, edges, [0, 1, 2, 3])
        self.assertEqual(res["step_free_kills"][0], 0)
        self.assertEqual(res["step_primed_w2"][0], 2)
        self.assertEqual(res["step_free_kills"][1], 1)
        self.assertEqual(res["n_cross_layer_free_kills"], 1)
        self.assertEqual(res["n_subsumed_clauses_free"], 2)
        self.assertEqual(res["ternary_to_slip_count"], 1)

    def test_curve_fit_identifies_linear_vs_logistic(self):
        lin_y = [float(2 * t) for t in range(1, 21)]
        self.assertEqual(nh.fit_curve_models_aic(lin_y)["best_model_by_aic"], "linear")
        log_y = [50.0 / (1.0 + math.exp(-0.6 * (t - 10.0))) for t in range(1, 21)]
        self.assertEqual(nh.fit_curve_models_aic(log_y)["best_model_by_aic"], "logistic_percolation")

    def test_thesis_isolation_filter(self):
        self.assertTrue(nh._is_thesis_isolated({"id": "X", "forbidden_downstream_groups": ["thesis"]}))
        self.assertTrue(nh._is_thesis_isolated({"text": "junhan_sun isolation"}))
        self.assertFalse(nh._is_thesis_isolated({"id": "NG-001", "text": "swiglu kv_cache"}))

    def test_bundled_evidence_integrity_and_zero_isolation_leaks(self):
        ev = ROOT / "evidence" / "nogood_hypergraph_results.json"
        if not ev.exists():
            self.skipTest("evidence not generated yet")
        raw = ev.read_text(encoding="utf-8")
        self.assertNotIn("/home/", raw)
        d = json.loads(raw)
        self.assertTrue(d["corpus"]["exclude_thesis_isolated"])
        self.assertEqual(d["arms"]["A_canon_all_rich_w3_ternary_only"]["exact_degree_width_checks_passed"], 200)


if __name__ == "__main__":
    unittest.main()
