"""Compact case selection and the capped quarter-budget schedule."""

from collections import defaultdict
from math import ceil

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
COMPACT_K_VALUES = (2, 3, 4)
MAX_SENSOR_BUDGET = 7


def budgets(bound, cap=MAX_SENSOR_BUDGET):
    if bound < 1 or cap < 1:
        raise ValueError("Budget bound and cap must be positive")
    maximum = min(bound, cap)
    entries = {}
    for fraction in FRACTIONS:
        n = ceil(fraction * maximum)
        entries.setdefault(n, dict(N=n, target_fractions=[], actual_ratio=n / bound))[
            "target_fractions"
        ].append(fraction)
    return maximum, list(entries.values())


def select_cases(manifest, study, mode):
    if study not in ("compact", "extended") or mode not in ("test", "full"):
        raise ValueError("Unknown study or mode")
    cases = manifest["cases"]
    if not cases:
        raise ValueError("Empty dataset")
    if mode == "full":
        return cases
    groups = defaultdict(list)
    for case in cases:
        groups[case["field_model"], case["K"], case["M"]].append(case)
    return [
        min(group, key=lambda c: (c["replicate"], c["file"])) for _, group in sorted(groups.items())
    ]
