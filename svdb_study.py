"""Evaluate the locked SVDB predictions. Never fit a model on SVDB."""
import argparse
from batch import POLICIES, SEED, select
from compare import contrast
from confirm import (BEATS, FS, N, ROOT, STEP, evaluate_events, exclusions, inclusion,
                     now, np, require, save_json, sha, table, wfdb)
from svdb_fetch import DATA, files
from svdb_predict import LOCK, RUN, lex_rank, load_predictions


def scores(cache):
    values = {k: np.stack([v[k] for v in cache.values()]) for k in ("ratio", "fusion", "rr")}
    ratio = values["ratio"]
    def rank(key):
        return lex_rank(ratio.ravel(), values[key].ravel()).reshape(ratio.shape)
    return dict(ratio=ratio, fusion=values["fusion"], ratio_rr=rank("rr"), hybrid=rank("fusion"))


def outcomes(cache):
    errors, audit = [], []
    for rid, pred in cache.items():
        ann = wfdb.rdann(str(DATA / rid), "atr")
        ann.sample = np.rint(ann.sample.astype(float) * FS / 128).astype(int)
        ref = np.array([s for s, t in zip(ann.sample, ann.symbol, strict=True) if t in BEATS], dtype=int)
        regions = exclusions(ann, N * STEP)
        fn, fp = evaluate_events(ref, pred["primary"], N * STEP, regions)
        e = fn + fp
        errors.append(e)
        audit.append(dict(record=rid, fn=fn.sum(), fp=fp.sum(), blocked_samples=sum(b-a for a,b in regions),
                          agreement_errors=e[pred["ratio"] == 0].sum(), ceiling18=np.sort(e)[-18:].sum()))
    return np.stack(errors), audit


def individual(ids, methods, errors):
    rows, summary = [], []
    for budget in (5, 10, 20, 30):
        k = N * budget // 100
        for name, values in methods.items():
            weights = np.stack([inclusion(s, k) for s in values])
            require(np.allclose(weights.sum(axis=1), k), "Incorrect quota")
            covered = weights * errors
            agreement = covered * (methods["ratio"] == 0)
            for i, rid in enumerate(ids):
                rows.append(dict(subject=rid, budget=budget, method=name, errors=errors[i].sum(),
                                 covered=covered[i].sum(), agreement_covered=agreement[i].sum()))
            summary.append(dict(budget=budget, method=name, covered=covered.sum(),
                                coverage=covered.sum()/errors.sum(), agreement_covered=agreement.sum(),
                                ceiling=np.sort(errors, axis=1)[:, -k:].sum()))
    pairs = [("hybrid", "ratio"), ("hybrid", "fusion"), ("hybrid", "ratio_rr"), ("fusion", "ratio")]
    comparisons = {a + "_vs_" + b: contrast(rows, candidate=a, baseline=b) for a, b in pairs}
    for row in rows:
        row["record"] = row.pop("subject")
    return rows, summary, comparisons


def batches(methods, errors):
    rows = []
    for seed in range(SEED, SEED + 30):
        order = np.random.default_rng(seed).permutation(len(errors))
        for group, idx in enumerate(np.array_split(order, 13), 1):
            tie = np.random.default_rng([seed, group]).random((len(idx), N))
            for name, values in methods.items():
                for policy, (low, high) in POLICIES.items():
                    mask = select(values[idx], tie, policy)
                    counts = mask.sum(axis=1)
                    require(mask.sum() == 18 * len(idx) and counts.min() >= low and counts.max() <= high,
                            "Invalid batch assignment")
                    rows.append(dict(seed=seed, group=group, method=name, policy=policy,
                                     covered=errors[idx][mask].sum(), zero=(counts == 0).sum()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-labels", action="store_true", help="download annotations after verification")
    args = parser.parse_args()
    cache = load_predictions()
    methods = scores(cache)
    require(files(labels=True, download=args.fetch_labels) == list(cache), "Record mismatch")
    errors, audit = outcomes(cache)
    records, summary, comparisons = individual(list(cache), methods, errors)
    out = RUN / "results"
    out.mkdir(exist_ok=True)
    table(out / "audit.csv", audit)
    table(out / "records.csv", records)
    table(out / "summary.csv", summary)
    table(out / "batches.csv", batches(methods, errors))
    save_json(out / "comparison.json", comparisons)
    outputs = ["audit.csv", "records.csv", "summary.csv", "batches.csv", "comparison.json"]
    save_json(out / "receipt.json", dict(utc=now(), predictions=sha(LOCK), analysis=sha(ROOT / "svdb_study.py"),
                                         results={s: sha(out / s) for s in outputs}))
    print("Errors", errors.sum(), "results in", out)


if __name__ == "__main__":
    main()
