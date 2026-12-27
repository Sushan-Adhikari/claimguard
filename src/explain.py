"""Numbers for the page "How it works": how fraud follows billing, and the best first question."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def gini(k, n):
    return 1 - (k / n) ** 2 - (1 - k / n) ** 2


def best_split(values, y):
    """The threshold that leaves the least mixed groups, weighted by their size."""
    order = np.argsort(values, kind="stable")
    v, below, n = np.asarray(values)[order], np.cumsum(np.asarray(y)[order]), len(y)
    i = np.flatnonzero(v[1:] != v[:-1])
    a, k = i + 1, below[i]
    g = a / n * gini(k, a) + (n - a) / n * gini(below[-1] - k, n - a)
    b = int(np.argmin(g))
    return {"gini": float(g[b]), "threshold": float((v[i[b]] + v[i[b] + 1]) / 2),
            "below": [int(k[b]), int(a[b])], "above": [int(below[-1] - k[b]), int(n - a[b])]}


def explain(table, held_out):
    s = table.sort_values("total_paid", kind="stable")
    tenths = [{"from": float(t.total_paid.min()), "to": float(t.total_paid.max()), "providers": len(t), "fraud": int(t.Fraud.sum())}
              for t in (s.iloc[len(s) * d // 10:len(s) * (d + 1) // 10] for d in range(10))]
    train = table.drop(held_out)
    splits = {f: best_split(train[f].to_numpy(), train.Fraud.to_numpy()) for f in FEATURES}
    first = sorted(splits, key=lambda f: splits[f]["gini"])[:4]
    return {"tenths": tenths, "gini": gini(int(train.Fraud.sum()), len(train)), "splits": [{"feature": f, **splits[f]} for f in first]}


def main():
    app = json.loads((ROOT / "web/data/app.json").read_text())
    table = pd.read_csv(ROOT / "data/providers.csv", index_col="Provider")
    out = explain(table, [p["id"] for p in app["providers"]])
    (ROOT / "web/data/how.json").write_text(json.dumps(out))
    print(json.dumps(out["splits"][0]))


if __name__ == "__main__":
    main()
