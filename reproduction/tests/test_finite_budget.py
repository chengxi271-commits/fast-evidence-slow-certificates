"""Finite-time probabilities and restricted means checked without matrix exponentials."""

import math
import unittest

import numpy as np

from discovery.allocation import policy_table
from discovery.exact import finite_budget, transient_generator
from discovery.model import Action, Problem, homogeneous_conjunction
from scripts.exact_correlation_grid import worlds


def uniformized(q, t):
    """Poisson mixture for the small test generators, including lost mass at completion."""
    rate = float(-q.diagonal().min())
    if not rate or not t:
        return 1.0, t
    step = np.eye(len(q)) + q / rate
    mass = np.zeros(len(q))
    mass[0] = 1.0
    mu = rate * t
    weight = math.exp(-mu)
    survival, mean, visits = weight, 0.0, 0.0
    for k in range(1, 200):
        # Conditional on k jumps, the k+1 intervals have mean t/(k+1).
        # Equivalently, integrate via P(Poisson(mu) > j) / rate at step j.
        visits += mass.sum()
        mass = mass @ step
        weight *= mu / k
        survival += weight * mass.sum()
        mean += weight * visits / rate
        if k > mu and weight < 1e-18:
            return survival, mean
    raise AssertionError("Poisson tail did not converge for the test generator")


class FiniteBudgetTests(unittest.TestCase):
    def test_neighbouring_exit_rates(self):
        # Force a one-ulp separation without relying on LP tie breaking.
        a = math.nextafter(1.0, math.inf)
        p = Problem(("a", "b"), (3,), 1, 0, (
            Action("a", 0, a, ((1, 1.0),)),
            Action("b", 0, 1.0, ((2, 1.0),)),
        ))
        policy = {0: (1, 0), 1: (0, 1), 2: (1, 0)}
        for row in finite_budget(p, policy, [0, 2, 4, 8]):
            t = row["budget"]
            expected = math.exp(-t) * (1 - math.expm1(-(a - 1) * t) / (a - 1))
            self.assertAlmostEqual(row["survival"], expected, delta=1e-12)
            # Moving one rate by one ulp changes the Erlang(2, 1) mean by < 1e-15.
            self.assertAlmostEqual(row["restricted_mean"], 2 - (2 + t) * math.exp(-t),
                                   delta=1e-12)

    def test_symmetric_three_atom_conjunction(self):
        p = next(p for info, p in worlds() if info == {
            "family": "conjunction", "fault_budget": 0,
            "heterogeneous": False, "correlation": 0.0,
        })
        for method in ("residual_cut", "progress", "marginal_greedy"):
            for row in finite_budget(p, policy_table(p, method), [2, 4, 8]):
                t = row["budget"]
                with self.subTest(method=method, budget=t):
                    # Successive discovery rates are 1, 1 and 1/2.
                    self.assertAlmostEqual(row["survival"],
                                           4 * math.exp(-t/2) - (3+t) * math.exp(-t),
                                           delta=1e-12)
                    self.assertAlmostEqual(row["restricted_mean"],
                                           4 - 8 * math.exp(-t/2) + (4+t) * math.exp(-t),
                                           delta=1e-12)

    def test_four_steps_with_one_silent_owner(self):
        p = homogeneous_conjunction(4, 3, 1)
        for method in ("remaining_uniform", "residual_cut"):
            for row in finite_budget(p, policy_table(p, method), [4, 8, 16], frozenset({0})):
                u = 2 * row["budget"] / 3
                terms = [u**j / math.factorial(j) for j in range(4)]
                tail = math.exp(-u) * sum(terms)
                integral = 1.5 * (4 - math.exp(-u) * sum((4-j)*v for j, v in enumerate(terms)))
                with self.subTest(method=method, budget=row["budget"]):
                    self.assertAlmostEqual(row["survival"], tail, delta=1e-12)
                    self.assertAlmostEqual(row["restricted_mean"], integral, delta=1e-12)

    def test_residual_cut_against_uniformization(self):
        for spec, problem in worlds():
            policy = policy_table(problem, "residual_cut")
            for faults in problem.fault_sets():
                for mode in ("silent", "selective"):
                    for blocker in problem.blockers() if mode == "selective" else (0,):
                        q, _ = transient_generator(problem, policy, faults, mode, blocker)
                        rows = finite_budget(problem, policy, [2, 4, 8], faults, mode, blocker)
                        for row in rows:
                            t = row["budget"]
                            survival, mean = uniformized(q, t)
                            with self.subTest(world=spec, faults=faults, mode=mode,
                                              blocker=blocker, budget=t):
                                self.assertAlmostEqual(row["survival"], survival, delta=1e-11)
                                self.assertAlmostEqual(row["restricted_mean"], mean, delta=1e-11)


if __name__ == "__main__":
    unittest.main()
