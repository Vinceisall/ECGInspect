"""Leave-one-subject-out development predictions and fixed-budget comparisons."""
import csv
import json

import numpy as np
from scipy.optimize import minimize
from prepare import CACHE, FEATURES, N, ROOT, SPLIT, check_split, subject

RESULTS = ROOT / "results"
BUDGETS = (5, 10, 20, 30)
MODELS = {"fusion": list(range(len(FEATURES))), "no_disagreement": list(range(2,11)),
          "no_timing": [0,1,7,8,9,10], "no_waveform": list(range(7))}
METHODS = ["random", "rr", "disagreement", "ratio", *MODELS]


def inclusion(scores, k):
    """Expected selection weights when ties at the cutoff are broken uniformly."""
    v = np.asarray(scores, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all() or not 0 <= k <= len(v):
        raise ValueError("Invalid scores or budget")
    if not k:
        return np.zeros_like(v)
    cutoff = np.sort(v)[-k]
    high, tied = v > cutoff, v == cutoff
    return high.astype(float) + tied * ((k - high.sum()) / tied.sum())


def fit(x, y):
    # log1p reduces sensitivity to extreme positive features.
    a = np.log1p(np.maximum(x, 0))
    mu, sd = a.mean(axis=0), np.maximum(a.std(axis=0), 1e-6)
    z = np.clip((a - mu) / sd, -5, 5)
    def objective(w):
        eta = z @ w[1:] + w[0]
        rate = np.exp(eta)
        grad = (rate - y) / len(y)
        loss = np.mean(rate - y * eta) + 0.005 * (w[1:] @ w[1:])
        return loss, np.r_[grad.sum(), z.T @ grad + 0.01 * w[1:]]
    init = np.r_[np.log(max(y.mean(), 1e-6)), np.zeros(z.shape[1])]
    opt = minimize(objective, init, jac=True, method="L-BFGS-B",
                   bounds=[(-20, 5)] + [(-4, 4)] * z.shape[1], options={"maxiter": 500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(mean=mu.tolist(), scale=sd.tolist(), coef=opt.x.tolist())


def predict(model, x):
    z = np.clip((np.log1p(np.maximum(x, 0)) - model["mean"]) / model["scale"], -5, 5)
    return np.exp(z @ model["coef"][1:] + model["coef"][0])


def csv_out(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_set(ids):
    data = {}
    for rid in ids:
        with np.load(CACHE / f"{rid}.npz") as f:
            data[rid] = (f["features"], f["fn"], f["fp"], str(f["lead"]))
    return data


def train(data, models=MODELS):
    X = np.vstack([v[0] for v in data.values()])
    y = np.concatenate([v[1] + v[2] for v in data.values()])
    return {name: fit(X[:, cols], y) for name, cols in models.items()}


def evaluate(data, frozen=None, *, models=MODELS, extra_rules=None):
    summary, windows, per_subject = [], [], []
    for sid in sorted({subject(r) for r in data}):
        model = frozen if frozen is not None else train(
            {r: v for r,v in data.items() if subject(r) != sid}, models)
        for rid, (x, fn, fp, lead) in data.items():
            if subject(rid) != sid:
                continue
            scores = dict(random=np.zeros(N), rr=x[:, 2], disagreement=x[:, 0], ratio=x[:, 1])
            if extra_rules is not None:
                scores.update(extra_rules(x))
            for name, cols in models.items():
                scores[name] = predict(model[name], x[:, cols])
            for i in range(N):
                windows.append(dict(record=rid, subject=sid, lead=lead, start_s=i*10,
                                    fn=fn[i], fp=fp[i], **{k: v[i] for k,v in scores.items()}))
            for budget in BUDGETS:
                for method, vals in scores.items():
                    w = inclusion(vals, N * budget // 100)
                    summary.append(dict(record=rid, subject=sid, budget=budget, method=method,
                                        fn=fn.sum(), fp=fp.sum(), covered_fn=w@fn, covered_fp=w@fp,
                                        hit_windows=w@((fn + fp)>0), selected=N*budget//100))
    metrics = []
    for budget in BUDGETS:
        for method in dict.fromkeys(r["method"] for r in summary):
            rows = [r for r in summary if r["budget"]==budget and r["method"]==method]
            subject_rates = []
            for sid in sorted({r["subject"] for r in rows}):
                group = [r for r in rows if r["subject"] == sid]
                n = sum(r["fn"] + r["fp"] for r in group)
                found = sum(r["covered_fn"] + r["covered_fp"] for r in group)
                if n:
                    subject_rates.append(found/n)
                per_subject.append(dict(subject=sid, budget=budget, method=method, errors=n,
                                        covered=found, coverage=found/n if n else ""))
            def total(key):
                return sum(r[key] for r in rows)
            fn, fp = total("fn"), total("fp")
            def divide(a,b):
                return float(a/b) if b else None
            metrics.append(dict(budget=budget, method=method, fn=fn, fp=fp,
                coverage=divide(total("covered_fn")+total("covered_fp"), fn+fp),
                fn_coverage=divide(total("covered_fn"), fn), fp_coverage=divide(total("covered_fp"), fp),
                hit_rate=divide(total("hit_windows"), total("selected")),
                macro=np.mean(subject_rates) if subject_rates else None,
                eligible_subjects=len(subject_rates)))
    return {"windows": windows, "records": summary, "subjects": per_subject, "metrics": metrics}


def main():
    check_split()
    RESULTS.mkdir(exist_ok=True)
    data = read_set(SPLIT["dev"])
    tables = evaluate(data)
    for key, rows in tables.items():
        csv_out("dev_" + key + ".csv", rows)
    fitted = dict(features=FEATURES, columns=MODELS, training_records=SPLIT["dev"], models=train(data))
    (RESULTS/"dev_model.json").write_text(json.dumps(fitted, indent=2), encoding="utf-8")
    for row in tables["metrics"]:
        if row["budget"] == 10:
            print(row["method"], "micro", round(row["coverage"],4), "macro", round(row["macro"],4))


if __name__ == "__main__":
    main()
