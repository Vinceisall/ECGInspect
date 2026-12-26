"""Post-hoc sensitivity analysis. Refit after excluding the two largest error counts."""
from batch import SEED, report, simulate, sensitivity
from prepare import check_split
from round2 import expanded_dev
from study import csv_out


def main():
    check_split()
    data = expanded_dev()
    # This is a fixed post-hoc exclusion, not a general rule for removing difficult records.
    reduced = {k:v for k,v in data.items() if k not in {"108","208"}}
    results = []
    for seed in range(SEED,SEED+30):
        results.extend(report(simulate(reduced, seed)))
    csv_out("stress_rounds.csv",results)
    summary = sensitivity(results)
    csv_out("stress_sensitivity.csv",summary)
    for row in summary[:3]:
        print(row)


if __name__=="__main__":
    main()
