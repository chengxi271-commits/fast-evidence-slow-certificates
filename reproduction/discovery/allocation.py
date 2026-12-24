"""Small-world cut games and a polynomial-size robust progress program."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from .model import Problem, Action


@dataclass(frozen=True)
class Allocation:
    value: float
    weights: tuple[float, ...]


def _solve(c, a_ub=None, b_ub=None, a_eq=None, b_eq=None, bounds=None):
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result


def robust_progress(problem: Problem, target: int) -> Allocation:
    """Maximize the guaranteed rate of hitting target, without listing faults."""
    a_count, n, f = len(problem.actions), problem.owners, problem.fault_budget
    rates = np.array([a.hit_rate(target) for a in problem.actions])
    if f == 0:
        j = int(np.argmax(rates))
        weights = np.zeros(a_count)
        weights[j] = 1
        return Allocation(float(rates[j]), tuple(weights))
    # Variables: x[actions], theta, z[owners]. Minimize -sum(H)+f*theta+sum(z).
    c = np.r_[-rates, f, np.ones(n)]
    rows = np.zeros((n, a_count + 1 + n))
    for j, action in enumerate(problem.actions):
        rows[action.owner, j] = rates[j]
    rows[:, a_count] = -1
    for i in range(n):
        rows[i, a_count + 1 + i] = -1
    equality = np.zeros((1, len(c)))
    equality[0, :a_count] = 1
    result = _solve(c, rows, np.zeros(n), equality, [1], (0, None))
    return Allocation(max(0.0, float(-result.fun)), tuple(result.x[:a_count]))


def cut_game(problem: Problem, blockers=None) -> Allocation:
    """Optimize a common allocation for explicitly enumerated blocker/fault pairs."""
    blockers = problem.blockers() if blockers is None else tuple(blockers)
    if not blockers:
        raise ValueError("A cut game requires an incomplete query")
    a_count = len(problem.actions)
    rows = []
    for blocker in blockers:
        for faults in problem.fault_sets():
            rates = [a.hit_rate(blocker) if a.owner not in faults else 0.0
                     for a in problem.actions]
            rows.append([-v for v in rates] + [1])
    result = _solve([0] * a_count + [-1], rows, [0] * len(rows),
                    [[1] * a_count + [0]], [1], (0, None))
    return Allocation(max(0.0, float(result.x[-1])), tuple(result.x[:a_count]))


def rate_characterization(problem: Problem):
    blockers = problem.blockers()
    per_blocker = {str(b): robust_progress(problem, b).value for b in blockers}
    return {"static": cut_game(problem).value,
            "adaptive": min(per_blocker.values()), "blocker_rates": per_blocker}


def robust_marginal(problem: Problem, target: int) -> Allocation:
    """Simple capability-aware baseline: maximize expected new-atom count rate."""
    actions = tuple(Action(a.name, a.owner,
                           a.rate * sum(p * (mark & target).bit_count() for mark, p in a.marks),
                           ((1, 1.0),)) for a in problem.actions)
    virtual = Problem(('count',), (1,), problem.owners, problem.fault_budget, actions)
    return robust_progress(virtual, 1)


def policy_table(problem: Problem, method: str):
    """Public-model stationary policies; no private certificate is consulted."""
    initial = cut_game(problem) if method == "static" else None
    table = {}
    for e in range(problem.full + 1):
        if problem.complete(e):
            continue
        if method == "static":
            table[e] = initial.weights
        elif method == "progress":
            table[e] = robust_progress(problem, problem.full & ~e).weights
        elif method == "marginal_greedy":
            table[e] = robust_marginal(problem, problem.full & ~e).weights
        elif method == "residual_cut":
            table[e] = cut_game(problem, problem.blockers(e)).weights
        elif method == "uniform":
            table[e] = tuple([1 / len(problem.actions)] * len(problem.actions))
        elif method == "remaining_uniform":
            useful = [a.hit_rate(problem.full & ~e) > 0 for a in problem.actions]
            count = sum(useful)
            table[e] = tuple(float(v) / count if count else 1 / len(useful) for v in useful)
        else:
            raise ValueError(f"Unknown method: {method}")
    return table
