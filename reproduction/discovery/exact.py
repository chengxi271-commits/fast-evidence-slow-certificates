"""Exact finite-state survival evaluation; no fitted tail exponents."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import expm_multiply
from .model import Problem


def delivered_marks(action, faults, behavior, blocker):
    if action.owner not in faults:
        return action.marks
    if behavior == "silent":
        return ()
    if behavior == "selective":
        return tuple((mark, p) for mark, p in action.marks if not mark & blocker)
    raise ValueError(f"Unknown faulty delivery behavior: {behavior}")


def transient_generator(problem: Problem, policy, faults=frozenset(),
                        behavior="silent", blocker=0):
    states = [e for e in range(problem.full + 1) if not problem.complete(e)]
    index = {e: j for j, e in enumerate(states)}
    q = np.zeros((len(states), len(states)))
    for e in states:
        row = index[e]
        weights = policy[e]
        if len(weights) != len(problem.actions) or abs(sum(weights) - 1) > 1e-8:
            raise ValueError("Policy allocation is not a simplex vector")
        if min(weights) < -1e-10:
            raise ValueError("Negative policy intensity")
        for weight, action in zip(weights, problem.actions):
            for mark, p in delivered_marks(action, faults, behavior, blocker):
                successor = e | mark
                if successor == e:
                    continue
                rate = weight * action.rate * p
                q[row, row] -= rate
                if successor in index:
                    q[row, index[successor]] += rate
    return q, states


def finite_budget(problem, policy, budgets, faults=frozenset(), behavior="silent", blocker=0):
    q, states = transient_generator(problem, policy, faults, behavior, blocker)
    n = len(states)
    # Top-right block integrates exp(Qs)1 even when Q is singular.
    augmented = np.zeros((n + 1, n + 1))
    augmented[:n, :n] = q
    augmented[:n, n] = 1
    # Only the row starting at empty evidence is needed. Acting on e0 with
    # the transpose avoids triangular divided differences at nearly equal rates.
    e0 = np.zeros(n + 1)
    e0[0] = 1
    out = []
    for budget in budgets:
        first_row = expm_multiply(augmented.T * budget, e0)
        out.append({"budget": budget,
                    "survival": float(first_row[:n].sum()),
                    "restricted_mean": float(first_row[n])})
    return out


def fixed_fault_finite_horizon_oracle(problem, budgets, faults=frozenset(),
                                     behavior="silent", blocker=0):
    """HJB oracle KNOWS the fault set and behavior. Not an admissible hidden-F baseline."""
    size = problem.full + 1
    initial = np.array([float(not problem.complete(e)) for e in range(size)])

    def derivative(t, survival):
        out = np.zeros(size)
        for e in range(size):
            if problem.complete(e):
                continue
            values = []
            for action in problem.actions:
                value = sum(action.rate * p * (survival[e | mark] - survival[e])
                            for mark, p in delivered_marks(action, faults, behavior, blocker))
                values.append(value)
            out[e] = min(values)
        return out

    budgets = sorted(budgets)
    if not budgets or budgets[0] < 0:
        raise ValueError("Budgets must be a nonempty nonnegative sequence")
    if budgets[-1] == 0:
        return [{"budget": 0, "survival": 1.0}]
    solution = solve_ivp(derivative, (0, budgets[-1]), initial, t_eval=budgets,
                         rtol=1e-9, atol=1e-11)
    if not solution.success:
        raise RuntimeError(solution.message)
    return [{"budget": t, "survival": float(s)} for t, s in zip(budgets, solution.y[0])]
