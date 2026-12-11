"""Apply the frozen development fit, unchanged, to newly verifiable 2012 stock-days."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

if __package__:
    from .run import ROOT, OUT, FEATURES, dataset, logit, sigmoid, scores
else:
    from run import ROOT, OUT, FEATURES, dataset, logit, sigmoid, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original-panel", type=Path, default=ROOT / "data/sh_sz_audit_panel.parquet"
    )
    parser.add_argument(
        "--expanded-panel", type=Path, default=ROOT / "data/execution_panel.parquet"
    )
    parser.add_argument("--model", type=Path, default=OUT / "model.json")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = json.loads(args.model.read_text())
    old, _ = dataset(args.original_panel)
    old_keys = pd.MultiIndex.from_frame(
        old.loc[old.date.dt.year == 2012, ["date", "code"]]
    )
    del old
    new, _ = dataset(args.expanded_panel)
    fresh = new.loc[new.date.dt.year == 2012].copy()
    on_old = pd.MultiIndex.from_frame(fresh[["date", "code"]]).isin(old_keys)
    x = fresh[FEATURES].to_numpy(dtype=float)
    y = fresh.y.to_numpy(dtype=float)
    four = (2 * x[:, 0] + x[:, 1]).astype(int)
    offsets = model["calibration_offset"]
    z = model["coef"][0] + np.einsum(
        "ij,j->i", (x - np.array(model["mean"])) / model["scale"], model["coef"][1:]
    )
    ps = {
        "logistic": sigmoid(z + offsets["logistic"]),
        "prior_open_and_close_flags": sigmoid(
            logit(np.array(model["prior_open_close_prob_2010"])[four])
            + offsets["prior_open_and_close_flags"]
        ),
    }
    rows = []
    for name, idx in [("overlap", on_old), ("new_coverage", ~on_old)]:
        for alg, p in ps.items():
            m, _ = scores(y[idx], p[idx])
            rows.append(
                {
                    "cohort": name,
                    "model": alg,
                    "n": int(idx.sum()),
                    "events": int(y[idx].sum()),
                    "event_rate": float(y[idx].mean()),
                    **m,
                }
            )
    pd.DataFrame(rows).to_csv(args.output / "coverage_transfer.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
