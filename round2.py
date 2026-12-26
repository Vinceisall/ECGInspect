"""Development only: reference-free ranking, followed by retrospective auditing."""
import json
import numpy as np
from compare import contrast
from local_rr import EXTRA, local_features, simple_rules
from prepare import CACHE, FEATURES, N, SPLIT, check_split, subject
from study import BUDGETS, RESULTS, csv_out, evaluate, inclusion, read_set, train

BASE = list(range(len(FEATURES)))
DIRECTION = [11,12]
LOCAL = [13,14,15,16]
MODELS = dict(fusion=BASE, direction=BASE+DIRECTION, local=BASE+LOCAL,
              extended=BASE+DIRECTION+LOCAL)
METHODS = ["random","rr","disagreement","ratio","local_rule","ratio_local",*MODELS]


def expanded_dev():
    data = read_set(SPLIT["dev"])
    for rid, (x,fn,fp,lead) in data.items():
        with np.load(CACHE / f"{rid}.npz") as z:
            additions = local_features(z["primary"], z["secondary"])
        if not np.array_equal(additions[:,0]+additions[:,1], x[:,0]):
            raise ValueError(f"Inconsistent detection cache: {rid}")
        data[rid] = (np.column_stack([x,additions]),fn,fp,lead)
    return data


def audit(windows):
    """Only this post-prediction stage uses errors to compute an upper bound."""
    by_record = {}
    for row in windows:
        by_record.setdefault(row["record"],[]).append(row)
    out = []
    for rid,rows in by_record.items():
        e = np.array([r["fn"]+r["fp"] for r in rows])
        agreement = np.array([r["disagreement"]==0 for r in rows])
        assert len(rows)==N
        for budget in BUDGETS:
            k = budget*N//100
            ceiling = int(np.sort(e)[-k:].sum())
            for method in METHODS:
                scores = np.array([r[method] for r in rows])
                w = inclusion(scores,k)
                if not np.isclose(w.sum(), k) or w@e > ceiling + 1e-8:
                    raise ValueError("Invalid selection")
                out.append(dict(record=rid,subject=subject(rid),budget=budget,method=method,
                    errors=int(e.sum()),ceiling=ceiling,covered=w@e,
                    agree_windows=int(agreement.sum()),agree_errors=int(e@agreement),
                    agree_selected=w@agreement,agree_covered=w@(e*agreement),
                    disagree_selected=w@(~agreement),disagree_covered=w@(e*(~agreement))))
    return out


def summarize(tables,details):
    for row in tables["metrics"]:
        records = [r for r in details if r["budget"]==row["budget"] and r["method"]==row["method"]]
        for key in ("ceiling","covered","agree_windows","agree_errors","agree_selected",
                    "agree_covered","disagree_selected","disagree_covered"):
            row[key] = sum(r[key] for r in records)
        row["ceiling_rate"] = row["ceiling"]/(row["fn"]+row["fp"])
        row["of_ceiling"] = row["covered"]/row["ceiling"] if row["ceiling"] else None


def main():
    check_split()
    RESULTS.mkdir(exist_ok=True)
    data = expanded_dev()
    tables = evaluate(data, models=MODELS, extra_rules=simple_rules)
    details = audit(tables["windows"])
    summarize(tables,details)
    for row in tables["windows"]:
        x = data[row["record"]][0][row["start_s"]//10]
        row.update(zip(EXTRA,x[len(BASE):]))
    for name,rows in tables.items():
        csv_out("r2_"+name+".csv",rows)
    csv_out("r2_audit.csv",details)
    pairs = [(m,b) for m in ("extended","local","direction","ratio_local","fusion")
             for b in ("ratio","fusion") if m != b]
    comparison = {a+"_vs_"+b:contrast(tables["subjects"],candidate=a,baseline=b) for a,b in pairs}
    (RESULTS/"r2_comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    params = dict(features=FEATURES+EXTRA, columns=MODELS, training_records=SPLIT["dev"],
                  models=train(data,MODELS))
    (RESULTS/"r2_model.json").write_text(json.dumps(params,indent=2),encoding="utf-8")
    for row in tables["metrics"]:
        if row["budget"]==10:
            print(row["method"],*[round(row[key],4) for key in
                ("coverage","macro","covered","agree_covered","disagree_covered","of_ceiling")])


if __name__ == "__main__":
    main()
