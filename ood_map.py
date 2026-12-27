"""Export just assignment codes and model rankings for the replay, without waveforms."""
from guard_predict import LOCK, RUN, read, require, sha, fingerprint, np
from guard_study import SHIFT
import json


def export():
    stamp = read(LOCK)
    result = {}
    for rid,h in stamp["records"].items():
        with np.load(RUN/("follow-"+rid+".npz")) as f:
            data = dict(f)
        require(fingerprint(data)==h,"Changed prediction "+rid)
        result[rid] = dict(mask="".join(map(str,data["mask"])),
                           **{m:np.argsort(-data["shift_"+m],kind="stable").tolist() for m in SHIFT})
    (RUN/"locations.json").write_text(json.dumps(dict(lock=sha(LOCK),rows=result),
              separators=(",",":"))+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    export()
