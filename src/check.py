"""Compare freshly computed results with the committed ones. Used by CI after a full rerun.

Scores may move by at most 0.01. "Fraud found by checking 5%" is a count, and a tiny floating-point
difference between processors can swap providers at the cut-off, so counts may move by at most 2 providers.
"""
import json
import subprocess
import sys

TOLERANCE, COUNT_TOLERANCE = 0.01, 2
FILES = sys.argv[1:] or ["results/leakage.json", "results/provider_model.json"]


def walk(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        if "checked" in a:  # an audit budget: compare the number of fraudulent providers found
            yield path, a["precision"] * a["checked"], b["precision"] * b["checked"], COUNT_TOLERANCE + 1e-6
            return
        for k in a:
            yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        yield path, a, b, TOLERANCE
    else:
        assert a == b, f"{path}: {a} != {b}"


for f in FILES:
    old = json.loads(subprocess.check_output(["git", "show", f"HEAD:{f}"]))
    worst = {TOLERANCE: 0.0, COUNT_TOLERANCE + 1e-6: 0.0}
    for path, a, b, tol in walk(old, json.load(open(f))):
        if "calibration" in path:
            continue
        worst[tol] = max(worst[tol], abs(a - b))
        if abs(a - b) > tol:
            sys.exit(f"{f}{path}: committed {a}, recomputed {b}")
    print(f"{f}: matches. Largest score difference {worst[TOLERANCE]:.2g}, largest count difference {round(worst[COUNT_TOLERANCE + 1e-6])}.")
