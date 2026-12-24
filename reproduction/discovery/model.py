"""Finite monotone evidence models with controlled marked-Poisson actions."""

from dataclasses import dataclass
from itertools import combinations
from math import isclose


@dataclass(frozen=True)
class Action:
    name: str
    owner: int
    rate: float
    marks: tuple[tuple[int, float], ...]

    def hit_rate(self, target: int) -> float:
        return self.rate * sum(p for mark, p in self.marks if mark & target)


@dataclass(frozen=True)
class Problem:
    atoms: tuple[str, ...]
    witnesses: tuple[int, ...]
    owners: int
    fault_budget: int
    actions: tuple[Action, ...]

    def __post_init__(self):
        if not self.atoms or len(set(self.atoms)) != len(self.atoms):
            raise ValueError("Atoms must be nonempty and distinct")
        if not self.witnesses or any(w <= 0 or w > self.full for w in self.witnesses):
            raise ValueError("Witnesses must be nonempty subsets of the atom universe")
        if not 0 <= self.fault_budget < self.owners or not self.actions:
            raise ValueError("Invalid owner/fault/action configuration")
        for a in self.actions:
            if not 0 <= a.owner < self.owners or not 0 <= a.rate < float('inf'):
                raise ValueError("Invalid action owner or intensity")
            if any(s < 0 or s > self.full or p < 0 for s, p in a.marks):
                raise ValueError("Invalid mark law")
            if not isclose(sum(p for _, p in a.marks), 1.0, abs_tol=1e-12):
                raise ValueError("Mark probabilities must sum to one")

    @property
    def full(self):
        return (1 << len(self.atoms)) - 1

    def complete(self, evidence: int) -> bool:
        return any(evidence & w == w for w in self.witnesses)

    def blockers(self, evidence: int = 0) -> tuple[int, ...]:
        """Enumerate minimal residual blockers; intended only for small worlds."""
        if self.complete(evidence):
            return ()
        residual = tuple(w & ~evidence for w in self.witnesses)
        available = self.full & ~evidence
        candidates = sorted((s for s in range(1, self.full + 1) if s & available == s),
                            key=lambda s: (s.bit_count(), s))
        out = []
        for s in candidates:
            if all(s & w for w in residual) and not any(s & b == b for b in out):
                out.append(s)
        return tuple(out)

    def fault_sets(self):
        # Nonnegative hazards make a maximal-cardinality fault set worst case.
        return tuple(frozenset(f) for f in combinations(range(self.owners), self.fault_budget))


def homogeneous_conjunction(k: int, owners: int = 1, faults: int = 0) -> Problem:
    return Problem(tuple(f"e{j}" for j in range(k)), ((1 << k) - 1,), owners, faults,
                   tuple(Action(f"owner{i}:e{j}", i, 1.0, ((1 << j, 1.0),))
                         for i in range(owners) for j in range(k)))
