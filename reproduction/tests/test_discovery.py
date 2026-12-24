import math
import unittest
import numpy as np
from discovery.model import Action, Problem, homogeneous_conjunction
from discovery.allocation import robust_progress, cut_game, policy_table, rate_characterization
from discovery.exact import finite_budget, fixed_fault_finite_horizon_oracle


class DiscoveryTests(unittest.TestCase):
    def test_blocker_duality(self):
        p = Problem(("a", "b", "c"), (3, 4), 1, 0, (Action("all", 0, 1, ((7, 1),)),))
        self.assertEqual(set(p.blockers()), {5, 6})
        for e in range(8):
            self.assertEqual(not p.complete(e), any(not e & b for b in p.blockers()))
        self.assertEqual(p.blockers(1), (6,))

    def test_homogeneous_rates(self):
        p = homogeneous_conjunction(3, 3, 1)
        rates = rate_characterization(p)
        self.assertAlmostEqual(rates['adaptive'], 2 / 3)
        self.assertAlmostEqual(rates['static'], 2 / 9)

    def test_heterogeneous_conjunction(self):
        p = Problem(("a", "b"), (3,), 1, 0,
                    (Action("a", 0, 1, ((1, 1),)), Action("b", 0, 3, ((2, 1),))))
        self.assertAlmostEqual(cut_game(p).value, 0.75)
        self.assertAlmostEqual(rate_characterization(p)['adaptive'], 1)

    def test_top_f_lp_matches_enumerated_game(self):
        p = Problem(("a", "b", "c"), (7,), 4, 2,
                    tuple(Action(f"a{i}", i % 4, 0.4 + i / 5,
                                 ((1 << (i % 3), 0.6), (7, 0.2), (0, 0.2))) for i in range(8)))
        for target in (1, 2, 3, 7):
            compact = robust_progress(p, target)
            explicit = cut_game(p, [target])
            self.assertAlmostEqual(compact.value, explicit.value)
            for f in p.fault_sets():
                actual = sum(w * a.hit_rate(target) for w, a in zip(compact.weights, p.actions)
                             if a.owner not in f)
                self.assertGreaterEqual(actual + 1e-8, compact.value)

    def test_or_has_zero_exponent_gap(self):
        p = Problem(("a", "b"), (1, 2), 3, 1,
                    tuple(Action(str(i), i, i + 1, ((3, 0.4), (1, 0.6))) for i in range(3)))
        rates = rate_characterization(p)
        self.assertAlmostEqual(rates['static'], rates['adaptive'])

    def test_gamma_and_static_distributions(self):
        p = homogeneous_conjunction(3, 3, 1)
        a, t = 2 / 3, 4
        feedback = finite_budget(p, policy_table(p, "progress"), [t], frozenset({0}))[0]
        static = finite_budget(p, policy_table(p, "static"), [t], frozenset({0}))[0]
        self.assertAlmostEqual(feedback['survival'], math.exp(-a*t) * sum((a*t)**j/math.factorial(j) for j in range(3)))
        self.assertAlmostEqual(static['survival'], 1 - (1 - math.exp(-a*t/3))**3)

    def test_exponent_optimal_need_not_be_deadline_optimal(self):
        p = Problem(("a", "b"), (3,), 1, 0,
                    (Action("fast_partial", 0, 4, ((1, 1),)), Action("joint", 0, 1, ((3, 1),))))
        greedy = finite_budget(p, policy_table(p, "progress"), [0.5, 1, 3])
        oracle = fixed_fault_finite_horizon_oracle(p, [0.5, 1, 3])
        for g, o in zip(greedy, oracle):
            t = g['budget']
            self.assertAlmostEqual(g['survival'], (4*math.exp(-t)-math.exp(-4*t))/3)
            self.assertAlmostEqual(o['survival'], math.exp(-t), places=7)
            self.assertGreater(g['survival'], o['survival'])

    def test_capability_aware_marginal_baseline(self):
        p = Problem(('a', 'b', 'c'), (7,), 1, 0,
                    tuple(Action(str(j), 0, 1.2, ((1 << j, 1.0),)) for j in range(3))
                    + (Action('joint', 0, 1, ((7, 1.0),)),))
        table = policy_table(p, 'marginal_greedy')
        self.assertEqual(table[0][-1], 1)
        value = finite_budget(p, table, [2])[0]['survival']
        self.assertAlmostEqual(value, math.exp(-2))

    def test_correlation_changes_finite_budget_not_conjunction_exponent(self):
        coupled = Problem(("a", "b"), (3,), 1, 0, (Action("coupled", 0, 1, ((3, .5), (0, .5))),))
        exclusive = Problem(("a", "b"), (3,), 1, 0, (Action("exclusive", 0, 1, ((1, .5), (2, .5))),))
        self.assertEqual(rate_characterization(coupled), rate_characterization(exclusive))
        s1 = finite_budget(coupled, policy_table(coupled, "progress"), [2])[0]['survival']
        s2 = finite_budget(exclusive, policy_table(exclusive, "progress"), [2])[0]['survival']
        self.assertAlmostEqual(s1, math.exp(-1))
        self.assertAlmostEqual(s2, 2*math.exp(-1)-math.exp(-2))

    def test_selective_withholding_respects_bounds(self):
        p = Problem(("a", "b", "c"), (3, 5), 3, 1,
                    tuple(Action(f"a{i}", i, 1 + i / 3,
                                 ((1, .2), (2, .3), (4, .2), (7, .3))) for i in range(3)))
        b = rate_characterization(p)['adaptive']
        policy = policy_table(p, "progress")
        for t in (0.2, 2, 6):
            tails = []
            for f in p.fault_sets():
                for blocker in p.blockers():
                    s = finite_budget(p, policy, [t], f, "selective", blocker)[0]['survival']
                    tails.append(s)
                    upper = math.exp(-b*t)*sum((b*t)**j/math.factorial(j) for j in range(3))
                    self.assertLessEqual(s, upper + 1e-9)
            self.assertGreaterEqual(max(tails) + 1e-9, math.exp(-b*t))

    def test_unreachable_query(self):
        p = Problem(("a", "b"), (3,), 2, 1, (Action("a", 0, 1, ((1, 1),)),))
        self.assertEqual(rate_characterization(p)['adaptive'], 0)
        row = finite_budget(p, policy_table(p, "progress"), [3], frozenset({0}))[0]
        self.assertAlmostEqual(row['survival'], 1)
        self.assertAlmostEqual(row['restricted_mean'], 3)

    def test_invalid_mark_law_rejected(self):
        with self.assertRaises(ValueError):
            Problem(("a",), (1,), 1, 0, (Action("bad", 0, 1, ((1, .2),)),))


if __name__ == '__main__':
    unittest.main()
