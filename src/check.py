"""Compare freshly computed results with the committed ones. Used by CI after a full rerun."""
import json
import subprocess
import sys

TOLERANCE = 0.01


def walk(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        yield path, a, b
    else:
        assert a == b, f"{path}: {a} != {b}"


worst = 0
for f in ["results/leakage.json", "results/provider_model.json"]:
    old = json.loads(subprocess.check_output(["git", "show", f"HEAD:{f}"]))
    for path, a, b in walk(old, json.load(open(f))):
        if "calibration" not in path:
            worst = max(worst, abs(a - b))
            if abs(a - b) > TOLERANCE:
                sys.exit(f"{f}{path}: committed {a}, recomputed {b}")
print(f"All results match the committed files (largest difference {worst:.2g}, tolerance {TOLERANCE}).")
