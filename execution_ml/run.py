"""Conditional next-open price-limit risk on historical development data."""

import argparse
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
FEATURES = [
    "open_hit",
    "close_hit",
    "abs_return",
    "range_pct",
    "limit_distance",
    "log_turnover",
]
SEED = 20261210


def dataset(panel):
    d = duckdb.connect()
    d.read_parquet(str(panel)).create_view("p")
    # The archive has one row per listed security/session. Match against the exchange
    # calendar so a missing quote or delisting cannot shift the label to a later session.
    d.execute("""CREATE TEMP TABLE cal AS SELECT date,lead(date) OVER(ORDER BY date) next_date
        FROM (SELECT DISTINCT date FROM p WHERE date BETWEEN DATE '2010-01-01' AND DATE '2012-12-31')""")
    d.execute("""CREATE TEMP TABLE samples AS SELECT t.date,t.code,c.next_date,n.bound_status next_status,
        n.is_suspended next_suspended,n.price_segment=t.price_segment same_segment,
        cast(n.is_open_limit_up OR n.is_open_limit_down AS INT) y,
        cast(t.is_open_limit_up OR t.is_open_limit_down AS INT) open_hit,
        cast(round(100*t.close) IN(round(100*t.high_limit),round(100*t.low_limit)) AS INT) close_hit,
        abs(t.close/t.preclose-1) abs_return,(t.high-t.low)/t.preclose range_pct,
        least(t.high_limit-t.close,t.close-t.low_limit)/t.preclose limit_distance,
        ln(1+t.amount) log_turnover
        FROM p t JOIN cal c ON c.date=t.date LEFT JOIN p n ON n.code=t.code AND n.date=c.next_date
        WHERE year(t.date)=year(c.next_date) AND t.bound_status='known' AND t.is_suspended=false
        AND t.preclose>0 AND t.close BETWEEN t.low_limit AND t.high_limit AND t.close>0
        AND t.amount>0 AND t.high>=t.low AND t.low>0""")
    audit = d.sql("""SELECT year(date) AS origin_year,count(*) origin_eligible,
        count(*) FILTER(WHERE next_suspended=true) next_suspended,
        count(*) FILTER(WHERE next_suspended IS NOT TRUE AND
           (next_status IS DISTINCT FROM 'known' OR same_segment IS NOT TRUE OR y IS NULL)) AS unknown_label,
        count(*) FILTER(WHERE next_status='known' AND same_segment AND y IS NOT NULL) scored
        FROM samples GROUP BY ALL ORDER BY ALL""").df()
    data = d.sql("""SELECT * FROM samples WHERE next_status='known' AND same_segment AND y IS NOT NULL
                  ORDER BY date,code""").df()
    d.close()
    assert (
        audit.origin_eligible
        == audit.scored + audit.next_suspended + audit.unknown_label
    ).all()
    return data, audit


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def logit(p):
    return np.log(p / (1 - p))


def fit(x, y):
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    w[0] = logit(y.mean())
    penalty = np.eye(len(w))
    penalty[0, 0] = 0

    def objective(v):
        z = np.einsum("ij,j->i", x, v)
        return np.logaddexp(0, z).sum() - np.sum(y * z) + 0.5 * np.sum(v[1:] ** 2)

    for _ in range(80):
        p = sigmoid(np.einsum("ij,j->i", x, w))
        grad = np.einsum("ij,i->j", x, p - y) + np.r_[0.0, w[1:]]
        delta = np.linalg.solve(
            np.einsum("ij,ik,i->jk", x, x, p * (1 - p)) + penalty, grad
        )
        if np.max(np.abs(delta)) < 1e-8:
            return w
        old = objective(w)
        step = 1.0
        while objective(w - step * delta) > old + 1e-8 and step > 1e-8:
            step *= 0.5
        w -= step * delta
    raise ArithmeticError("logistic fit did not converge")


def calibrate(logits, y):
    low, high = -40.0, 40.0
    for _ in range(70):
        mid = (low + high) / 2
        if sigmoid(logits + mid).mean() < y.mean():
            low = mid
        else:
            high = mid
    return (low + high) / 2


def scores(y, p):
    order = np.argsort(-p, kind="stable")
    ordered_y = y[order]
    ordered_p = p[order]
    end = np.flatnonzero(np.r_[ordered_p[1:] != ordered_p[:-1], True])
    tp = np.cumsum(ordered_y)[end]
    prec = tp / (end + 1)
    ap = np.sum(np.diff(np.r_[0, tp]) * prec) / y.sum()
    ll = np.where(y > 0, -np.log(p), -np.log1p(-p))
    return {
        "log_loss": float(ll.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "average_precision": float(ap),
    }, ll


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", type=Path, default=ROOT / "data/sh_sz_audit_panel.parquet"
    )
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    data, audit = dataset(args.panel)
    audit.to_csv(output / "coverage.csv", index=False)
    year = data.date.dt.year.to_numpy()
    X = data[FEATURES].to_numpy(dtype=float)
    Y = data.y.to_numpy(dtype=float)
    assert np.isfinite(X).all() and np.isin(Y, [0, 1]).all()
    t = year == 2010
    v = year == 2011
    s = year == 2012
    mu = X[t].mean(0)
    sd = X[t].std(0)
    sd[sd == 0] = 1
    w = fit((X[t] - mu) / sd, Y[t])
    event_by_close = [
        (Y[t & (X[:, 1] == k)].sum() + 1) / ((t & (X[:, 1] == k)).sum() + 2)
        for k in [0, 1]
    ]
    models = {
        "prevalence": np.full(len(Y), logit(Y[t].mean())),
        "previous_close_flag": logit(np.array(event_by_close)[X[:, 1].astype(int)]),
        "logistic": w[0] + np.einsum("ij,j->i", (X - mu) / sd, w[1:]),
    }
    # Secondary check requested during review. No refitting of the primary model or feature selection.
    states = (2 * X[:, 0] + X[:, 1]).astype(int)
    rates = np.array(
        [
            (Y[t & (states == k)].sum() + 1) / ((t & (states == k)).sum() + 2)
            for k in range(4)
        ]
    )
    models["prior_open_and_close_flags"] = logit(rates[states])
    if not all(np.isfinite(z).all() for z in models.values()):
        raise ArithmeticError("non-finite scores")
    metrics = []
    calibration = []
    losses = {}
    offsets = {}
    for name, z in models.items():
        offsets[name] = calibrate(z[v], Y[v])
        prob = np.clip(sigmoid(z[s] + offsets[name]), 1e-12, 1 - 1e-12)
        m, losses[name] = scores(Y[s], prob)
        metrics.append(
            {
                "model": name,
                "n": int(s.sum()),
                "events": int(Y[s].sum()),
                "event_rate": Y[s].mean(),
                **m,
            }
        )
        edges = np.array(
            [0, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.10, 0.25, 1.0000001]
        )
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (prob >= lo) & (prob < hi)
            if b.any():
                calibration.append(
                    [name, lo, min(hi, 1), b.sum(), prob[b].mean(), Y[s][b].mean()]
                )
    days = pd.DataFrame(
        {
            "date": data.loc[s, "date"],
            "loss_diff": losses["logistic"] - losses["previous_close_flag"],
        }
    )
    byday = days.groupby("date").loss_diff.agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    n = len(byday)
    k = 20
    ii = (rng.integers(n, size=(2000, (n + k - 1) // k, 1)) + np.arange(k)) % n
    ii = ii.reshape(2000, -1)[:, :n]
    delta = byday["sum"].to_numpy()[ii].sum(1) / byday["count"].to_numpy()[ii].sum(1)
    ci = np.quantile(delta, [0.025, 0.975]).tolist()
    info = {
        "test_year": 2012,
        "test_trading_dates": n,
        "delta_log_loss_logistic_minus_close_baseline": float(days.loss_diff.mean()),
        "paired_95pct_ci": ci,
        "block_dates": k,
        "resamples": 2000,
        "seed": SEED,
        "event_label": "hits published boundary at next open, conditional on tradable verified rows",
    }
    second = losses["logistic"] - losses["prior_open_and_close_flags"]
    ds = (
        pd.DataFrame({"date": data.loc[s, "date"], "loss_diff": second})
        .groupby("date")
        .loss_diff.sum()
        .to_numpy()
    )
    delta2 = ds[ii].sum(1) / byday["count"].to_numpy()[ii].sum(1)
    info["secondary_four_cell_delta_log_loss"] = float(second.mean())
    info["secondary_four_cell_95pct_ci"] = np.quantile(delta2, [0.025, 0.975]).tolist()
    (output / "paired.json").write_text(json.dumps(info, indent=2) + "\n")
    (output / "model.json").write_text(
        json.dumps(
            {
                "features": FEATURES,
                "training_year": 2010,
                "calibration_year": 2011,
                "evaluation_year": 2012,
                "mean": mu.tolist(),
                "scale": sd.tolist(),
                "coef": w.tolist(),
                "calibration_offset": offsets,
                "prior_open_close_prob_2010": rates.tolist(),
                "prevalence_2010": float(Y[t].mean()),
                "close_event_prob_2010": event_by_close,
            },
            indent=2,
        )
        + "\n"
    )
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(
        calibration,
        columns=["model", "lower", "upper", "n", "mean_prediction", "observed_rate"],
    ).to_csv(output / "calibration.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
