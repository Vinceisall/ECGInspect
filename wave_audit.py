"""Post-hoc robustness, calibration totals and warm CPU timing. Run after EDB scoring."""
import csv
from time import perf_counter
from scipy.signal import resample_poly
from confirm import processing, wfdb
from edb_fetch import DATA
from wave_eval import N, PRED, RUN, files, grouped, np, read
from wave_infer import symmetric
from wave_features import encode


def main():
    folder = RUN / "results"
    with (folder/"records.csv").open(encoding="utf8") as f:
        people = grouped(list(csv.DictReader(f)))
    people = [r for r in people if r["method"]=="wave" and r["budget"]==10]
    gains = read(folder/"comparisons.json")["pooled"]["change_in_expected_errors"]
    total = sum(r["errors"] for r in people)
    leave = [(100*(sum(gains.values())-gains[r["subject"]])/(total-r["errors"]),r["subject"])
             for r in people]
    counts = np.zeros(2)
    for rid in files():
        with np.load(PRED/(rid+".npz")) as z:
            counts += z["wave"].sum((0,2),dtype=np.float64)
    print("Omit-one range (pp)",min(leave),max(leave))
    print("Predicted totals FN, FP",counts)
    rid = "e0817"
    x = resample_poly(wfdb.rdrecord(str(DATA/rid), channels=[0], sampto=450000).p_signal[:,0],360,250)
    with np.load(PRED/(rid+".npz")) as z:
        p = z["primary"]
        expected = z["wave"]
    q = processing.gqrs_detect(sig=x,fs=360)
    elapsed = []
    for _ in range(31):
        start = perf_counter()
        y = symmetric(encode(x,p,q,N))
        elapsed.append((perf_counter()-start)*1000)
    np.testing.assert_allclose(y,expected,rtol=1e-5,atol=1e-5)
    print("30 warm runs (ms), median and P95",np.percentile(elapsed[1:],[50,95]))


if __name__=="__main__":
    main()
