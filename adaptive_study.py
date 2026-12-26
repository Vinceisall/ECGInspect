"""Causal feedback replay. See adaptive/plan.md. No participant data."""
import argparse
import csv
import json
from pathlib import Path

from adaptive import AdaptiveQueue
from batch import select
from confirm import (BEATS, FS, N, ROOT, STEP, evaluate_events, exclusions, now,
                     np, require, save_json, sha, table, wfdb)
from incart_fetch import DATA, files
from incart_predict import LOCK, RUN, verify

MODES = ("fixed", "static", "rate", "posterior", "optimistic")
SETTING = {"incart": (8, 20261227), "mitdb": (4, 20261225), "svdb": (13, 20261225)}
NOISE = ("exact", "miss", "extra", "both")


def incart(download):
    cache = verify()
    config = dict(predictions=sha(LOCK), analysis=sha(Path(__file__)))
    stamp = RUN / "evaluation-lock.json"
    if not stamp.exists():
        save_json(stamp, dict(utc=now(), **config))
    saved = json.loads(stamp.read_text())
    require(all(saved[k] == v for k, v in config.items()), "Changed evaluation after lock")
    require(files(labels=True, download=download) == list(cache), "Incorrect annotation list")
    data, audit = {}, []
    for rid, pred in cache.items():
        ann = wfdb.rdann(str(DATA / rid), "atr")
        ann.sample = np.rint(ann.sample.astype(float) * FS / 257).astype(int)
        ref = np.array([s for s, t in zip(ann.sample, ann.symbol, strict=True) if t in BEATS], dtype=int)
        regions = exclusions(ann, N * STEP)
        fn, fp = evaluate_events(ref, pred["primary"], N * STEP, regions)
        audit.append(dict(record=rid, reference=len(ref), fn=fn.sum(), fp=fp.sum(),
                          blocked_samples=sum(b-a for a,b in regions)))
        data[rid] = pred["fusion"], fn + fp
    return data, audit


def previous(name):
    if name == "mitdb":
        src = ROOT / "validation" / "first"
        path = src / "windows.csv"
        require(sha(path) == json.loads((src / "receipt.json").read_text())["files"][path.name],
                "Changed holdout table")
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        data = {}
        for rid in sorted({r["record"] for r in rows}):
            group = sorted((r for r in rows if r["record"] == rid), key=lambda r: int(r["start_s"]))
            data[rid] = (np.array([float(r["fusion"]) for r in group]),
                         np.array([int(r["fn"]) + int(r["fp"]) for r in group]))
        return data
    from svdb_study import load_predictions, outcomes, files as svdb_files
    cache = load_predictions()
    svdb_files(labels=True)
    e, _ = outcomes(cache)
    return {rid: (cache[rid]["fusion"], e[i]) for i, rid in enumerate(cache)}


def replay(scores, tie, mode, cap, reveal):
    queue = AdaptiveQueue(scores, tie, mode, cap)
    mask = np.zeros(scores.shape, dtype=bool)
    while (choice := queue.propose()) is not None:
        i, j = choice.record, choice.window
        require(not mask[i, j], "Duplicate selection")
        mask[i, j] = True
        queue.observe(choice, int(reveal(i, j)))
    require(mask.sum() == 18 * len(scores) and min(queue.n) >= 9 and max(queue.n) <= cap, "Quota")
    if cap == 36 and mode in ("fixed", "static"):
        old = select(scores, tie, "fixed" if mode == "fixed" else "bounded")
        require(np.array_equal(mask, old), "Reference schedule mismatch")
    return mask


def paired(batches, seed):
    counts = np.asarray([x["errors"] for x in batches])
    diffs = np.asarray([x["posterior"] - x["static"] for x in batches])
    draws = np.random.default_rng(seed).integers(0, len(counts), (10000, len(counts)))
    den = counts[draws].sum(axis=1)
    pct = 100 * diffs[draws].sum(axis=1)[den > 0] / den[den > 0]
    return dict(errors=counts.sum(), delta=diffs.sum(), points=100*diffs.sum()/counts.sum(),
                ci95=np.quantile(pct, [.025, .975]).tolist(), valid=len(pct),
                gains=int(sum(diffs > 0)), ties=int(sum(diffs == 0)), losses=int(sum(diffs < 0)))


def run(name, data):
    out = RUN / name
    out.mkdir(exist_ok=True)
    ids = sorted(data)
    s, e = (np.stack([data[i][k] for i in ids]) for k in range(2))
    groups, seed0 = SETTING[name]
    require(s.shape == e.shape == (len(ids), N) and e.sum() > 0, "Invalid arrays")
    rounds, first, demo = [], [], []
    for seed in range(seed0, seed0 + 30):
        rng = np.random.default_rng([seed, 509])
        kept = rng.binomial(e, .7)
        extra = rng.poisson(.2, e.shape)
        reports = dict(exact=e, miss=kept, extra=e+extra, both=kept+extra)
        parts = np.array_split(np.random.default_rng(seed).permutation(len(ids)), groups)
        for cap in (36, 72):
            totals = {noise: dict.fromkeys(MODES, 0) for noise in NOISE}
            for g, idx in enumerate(parts, 1):
                tie = np.random.default_rng([seed, g]).random((len(idx), N))
                scores, truth = s[idx], e[idx]
                clean = {}
                for noise, matrix in reports.items():
                    def reveal(i, j):
                        return matrix[idx[i], j]
                    for mode in MODES:
                        if noise != "exact" and mode in ("fixed", "static"):
                            covered = clean[mode]
                        else:
                            mask = replay(scores, tie, mode, cap, reveal)
                            covered = int(truth[mask].sum())
                        if noise == "exact":
                            clean[mode] = covered
                        totals[noise][mode] += covered
                if seed == seed0 and cap == 36:
                    first.append(dict(batch=g, records=" ".join(ids[i] for i in idx),
                                      errors=int(truth.sum()), **clean))
                    demo.append([dict(id=ids[i], top=[[int(j), float(s[i,j]), int(e[i,j]),
                                  int(kept[i,j]), int(extra[i,j]), float(tie[k,j])]
                                  for j in np.lexsort((tie[k], -s[i]))[:72]]) for k,i in enumerate(idx)])
            for noise in NOISE:
                rounds.append(dict(seed=seed, cap=cap, noise=noise, selected=18*len(ids),
                                   errors=int(e.sum()), **totals[noise]))
    table(out / "rounds.csv", rounds)
    table(out / "batches.csv", first)
    summary = paired(first, seed0)
    save_json(out / "primary.json", summary)
    (out / "demo.json").write_text(json.dumps(demo, separators=(",", ":")), encoding="utf8")
    print(name, rounds[0], summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", choices=SETTING)
    parser.add_argument("--fetch-labels", action="store_true")
    args = parser.parse_args()
    name = args.database
    RUN.mkdir(parents=True, exist_ok=True)
    if name == "incart":
        data, audit = incart(args.fetch_labels)
        table(RUN / "audit.csv", audit)
    else:
        data = previous(name)
    run(name, data)
    out = RUN / name
    save_json(out / "receipt.json", dict(utc=now(), evaluation=sha(Path(__file__)),
              policy=sha(ROOT / "adaptive.py"), results={f:sha(out / f) for f in
              ["rounds.csv", "batches.csv", "primary.json", "demo.json"]}))


if __name__ == "__main__":
    main()
