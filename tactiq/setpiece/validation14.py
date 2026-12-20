"""Exploratory endpoint forecasts. Independent labels must come from reviewers."""
import numpy as np


def priority(c, height):
    if len(c["nearby"]) != 1 or height > 2.45:
        return 3
    return 1 if c["turn"] >= .7 and c["nearby"][0]["distance"] <= .65 else 2


def tier(p, available=True):
    return "D" if not available else "B" if p == 1 else "C"


def agreement(a, b):
    if (a["match"], a["corner"]) != (b["match"], b["corner"]):
        raise ValueError("different corners")
    if a["reviewer"] == b["reviewer"] or a["revealed"] or b["revealed"]:
        raise ValueError("not independent")
    gap = abs(a["frame"] - b["frame"])
    return dict(phase=a["phase"] == b["phase"], actor=a["actor"] == b["actor"],
                team=a["team"] == b["team"], body=a["body"] == b["body"],
                seconds=gap / 25, overlap=gap <= a["uncertainty"] + b["uncertainty"],
                metres=float(np.linalg.norm(np.subtract(a["position"], b["position"])))
                if a["position"] and b["position"] else None)


def rank_score(order, targets):
    if not targets:
        raise ValueError("missing truth")
    rank = next((i for i, k in enumerate(order, 1) if k in targets), np.inf)
    return [int(rank == 1), int(rank <= 3), 1 / rank]


def fit(rows, held):
    train = [r for r in rows if r["match"] != held]
    x = np.array([r["incoming"] for r in train])
    y = np.array([r["future"] for r in train])
    return dict(scale=float((x*y).sum()/(x*x).sum()),
                launch=np.percentile([r["distance"] for r in train], [10,50,90]).tolist(),
                groups=sorted({r["match"] for r in train}))


def evaluate(rows):
    folds = {}
    for held in sorted({r["match"] for r in rows}):
        p = fit(rows, held)
        errors = []
        for r in rows:
            if r["match"] != held:
                continue
            a, b = np.asarray(r["incoming"]), np.asarray(r["future"])
            lo, med, hi = p["launch"]
            d = r["distance"]
            errors.append([np.linalg.norm(a-b), np.linalg.norm(p["scale"]*a-b),
                           d, abs(d-med), lo <= d <= hi])
        folds[held] = dict(**p, n=len(errors), mean=np.mean(errors, axis=0).tolist())
    e = np.array([v["mean"] for v in folds.values()])
    delta = e[:,1]-e[:,0]
    boot = np.random.default_rng(14).choice(delta,(5000,len(delta))).mean(1)
    return dict(folds=folds, mean=e.mean(0).tolist(),
                ci=np.percentile(boot,[2.5,97.5]).tolist())
