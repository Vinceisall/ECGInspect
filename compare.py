"""Paired resampling of held-out subject predictions, without refitting."""
import csv
import json
import numpy as np
from study import RESULTS


def contrast(rows, seed=20261225, *, candidate="fusion", baseline="ratio", budget=10):
    def by_method(name):
        return {r["subject"]: r for r in rows if r["method"]==name and int(r["budget"])==budget}
    a,b = by_method(candidate), by_method(baseline)
    if a.keys() != b.keys() or any(float(a[k]["errors"]) != float(b[k]["errors"]) for k in a):
        raise ValueError("Unpaired subject results")
    ids = sorted(a)
    counts = np.array([float(a[i]["errors"]) for i in ids])
    diffs = np.array([float(a[i]["covered"])-float(b[i]["covered"]) for i in ids])
    valid = counts>0
    if not np.any(valid):
        raise ValueError("No error events to compare")
    draws = np.random.default_rng(seed).integers(0,len(ids),size=(10000,len(ids)))
    denom = counts[draws].sum(axis=1)
    delta = diffs[draws].sum(axis=1)[denom>0] / denom[denom>0]
    v=diffs[valid]
    return dict(seed=seed, samples=len(delta), micro_delta=diffs.sum()/counts.sum(),
        quantiles_025_975=np.quantile(delta,[0.025,0.975]).tolist(),
        better=int((v>1e-9).sum()),same=int((abs(v)<=1e-9).sum()),worse=int((v< -1e-9).sum()),
        no_errors=int((~valid).sum()),change_in_expected_errors=dict(zip(ids,diffs.tolist())))


if __name__=="__main__":
    with (RESULTS/"dev_subjects.csv").open(encoding="utf-8") as f:
        out=contrast(list(csv.DictReader(f)))
    raw=json.dumps(out,indent=2)
    (RESULTS/"dev_comparison.json").write_text(raw,encoding="utf-8")
    print(raw)
