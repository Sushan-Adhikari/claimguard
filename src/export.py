"""Write the chosen forest and the held-out providers for the web app."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, LOGGED  # noqa: E402
from train import ROOT, fit  # noqa: E402


def floor32(t):
    """Largest float32 not above t. For float32 x, x <= t is then exactly x <= floor32(t)."""
    f = t.astype(np.float32)
    return np.where(f.astype(np.float64) > t, np.nextafter(f, np.float32(-np.inf)), f).astype(np.float32)


def main():
    table = pd.read_csv(ROOT / "data/providers.csv", index_col="Provider")
    res, fitted, (xa, xb, ya, yb) = fit(table)
    if res["chosen"] != "Random forest":
        raise SystemExit("The web app only knows how to run the random forest")
    forest = fitted["Random forest"]
    sizes, feat, thr, right, val = [], [], [], [], []
    for est in forest.estimators_:
        t = est.tree_
        leaf = t.children_left < 0
        assert np.all(t.children_left[~leaf] == np.flatnonzero(~leaf) + 1)  # left child is always next
        sizes.append(t.node_count)
        feat.append(np.where(leaf, -1, t.feature).astype(np.int8))
        thr.append(floor32(np.where(leaf, 0, t.threshold)))
        right.append(np.where(leaf, 0, t.children_right).astype(np.uint16))
        p = t.value[:, 0, :]
        val.append((p[:, 1] / p.sum(1)).astype(np.float32))
    n = sum(sizes)
    out = ROOT / "web/data"
    out.mkdir(parents=True, exist_ok=True)
    blob = struct.pack("<II", len(sizes), n) + np.array(sizes, "<u4").tobytes()
    blob += np.concatenate(thr).astype("<f4").tobytes() + np.concatenate(val).astype("<f4").tobytes()
    blob += np.concatenate(right).astype("<u2").tobytes() + np.concatenate(feat).tobytes()
    (out / "forest.bin").write_bytes(blob)

    raw = table.loc[xb.index, list(FEATURES)]
    score = forest.predict_proba(xb)[:, 1]
    keep = {k: res[k] for k in ("providers", "fraud_rate", "train", "test", "cv", "test_results", "minus_rule_ci", "chosen")}
    app = {
        "features": [{"id": k, "label": v, "log": k in LOGGED} for k, v in FEATURES.items()],
        "typical": table.loc[xa.index][list(FEATURES)].median().tolist(),
        "range": [table[k].quantile([0.0, 0.99]).tolist() for k in FEATURES],
        "providers": [{"id": i, "x": [float(f"{v:.6g}") for v in r], "fraud": int(f), "score": float(s)}
                      for i, r, f, s in zip(raw.index, raw.to_numpy(), yb, score)],
        "results": keep,
        "leakage": json.loads((ROOT / "results/leakage.json").read_text()),
    }
    (out / "app.json").write_text(json.dumps(app))
    print(f"{len(sizes)} trees, {n} nodes, {len(blob) / 1e6:.2f} MB; {len(app['providers'])} held-out providers")


if __name__ == "__main__":
    main()
