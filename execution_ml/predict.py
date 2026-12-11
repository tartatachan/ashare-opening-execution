"""Frozen development model, deliberately scoped to its evaluated calendar year and input domain."""

import math


def frozen_score(row, model):
    if row["decision_date"].year != model["evaluation_year"]:
        return None, "outside_evaluation_year"
    if (
        row["t_status"] != "known"
        or row["t_legacy"] != "known"
        or row["t_open_up"] is None
        or row["t_open_dn"] is None
    ):
        return None, "outside_fit_domain"
    fields = [
        row[k]
        for k in [
            "decision_close",
            "t_prev",
            "t_high",
            "t_low",
            "t_amount",
            "t_upper",
            "t_lower",
        ]
    ]
    if any(x is None or not math.isfinite(x) or x <= 0 for x in fields):
        return None, "incomplete_features"
    close, ref, hi, lo, amount, upper, lower = fields
    if not lower <= close <= upper or hi < lo:
        return None, "incomplete_features"
    x = [
        int(row["t_open_up"] or row["t_open_dn"]),
        int(round(100 * close) in (round(100 * upper), round(100 * lower))),
        abs(close / ref - 1),
        (hi - lo) / ref,
        min(upper - close, close - lower) / ref,
        math.log1p(amount),
    ]
    z = (
        model["coef"][0]
        + model["calibration_offset"]["logistic"]
        + sum(
            w * (v - m) / sd
            for v, m, sd, w in zip(
                x, model["mean"], model["scale"], model["coef"][1:], strict=True
            )
        )
    )
    return 1 / (1 + math.exp(-max(-50, min(50, z)))), "conditional_development_score"
