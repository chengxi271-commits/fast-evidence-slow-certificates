"""Exact four-premise example from Proposition 4 and Table 1 (Python 3.10+)."""
from __future__ import annotations

import argparse
import math


def metrics(t: float, switch: float) -> dict[str, float]:
    """Effort t, initial joint interval switch. Zero means progress, infinity joint."""
    if not math.isfinite(t) or t < 0 or math.isnan(switch) or switch < 0:
        raise ValueError("Expected a finite non-negative budget and switch >= 0")
    a = min(t, switch)
    x = 1.2 * (t - a)
    # Survival and its integral for four sequential rate-1.2 exponential waits.
    if x > 750:
        prob = area_term = 0.0
    else:
        prob = math.exp(-x) * (1 + x * (1 + x * (0.5 + x / 6)))
        area_term = math.exp(-x) * (4 + x * (3 + x * (1 + x / 6)))
    survival = min(1.0, math.exp(-a) * prob)
    cost = -math.expm1(-a) + math.exp(-a) * (4 - area_term) / 1.2
    return dict(completion=1 - survival, survival=survival,
                restricted_mean=max(0.0, min(t, cost)),
                mean=1 + math.exp(-switch) * (4 / 1.2 - 1),
                exponent=1.0 if math.isinf(switch) else 1.2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=2.0, help="deadline in units of effort")
    parser.add_argument("--switch", type=float, default=1.0, help="joint search effort before switching")
    args = parser.parse_args()
    if not all(math.isfinite(v) and v >= 0 for v in (args.budget, args.switch)):
        parser.error("budget and switch must be finite and non-negative")
    print(f"Four premises | no faults | t = {args.budget:g} | switch = {args.switch:g}")
    print(f"{'Policy':<18} {'P(done)':>10} {'P(unfinished)':>15} {'E[min(T,t)]':>13} {'E[T]':>8} {'Exponent':>10}")
    for name, tau in (("Joint search", math.inf), ("Fixed switch", args.switch), ("Robust progress", 0)):
        m = metrics(args.budget, tau)
        print(f"{name:<18} {m['completion']:10.4%} {m['survival']:15.6g} "
              f"{m['restricted_mean']:13.4f} {m['mean']:8.4f} {m['exponent']:10.1f}")


if __name__ == "__main__":
    main()
