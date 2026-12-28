"""Join documented same-source clusters, then exclude linked ST records as a sensitivity check."""
import csv
import re
from rank_study import st,edb,analyze,summarize,read,sha,save_json,require,RUN,BUDGETS
from rank_input import ROOT,PUB


def mapping():
    links = {}
    for rid in st.subjects():
        header = (st.src.DATA/(rid+".hea")).read_text(encoding="latin1")
        match = re.search(r"ST-T Database\s+\(record (e\d{4})\)",header)
        if match:
            links[rid] = match[1]
    require(len(links)==10,"Unexpected number of cross-database links")
    return links


def audit(rows,links):
    out = {}
    for action in ("linked","excluded"):
        corrected = []
        for r in rows:
            if r["record"] in links:
                if action=="excluded":
                    continue
                person = edb.person(links[r["record"]])
            else:
                person = r["person"]
            corrected.append(dict(r,person=person,db="pooled"))
        out[action] = {str(k):summarize([r for r in corrected if int(r["budget"])==k]) for k in BUDGETS}
    return out


if __name__=="__main__":
    links = mapping()
    rowsfile = RUN/"records.csv"
    require(read(RUN/"summary.json")["table"]==sha(rowsfile),"Results mismatch")
    with rowsfile.open(encoding="utf8") as f:
        result = audit(list(csv.DictReader(f)),links)
    save_json(RUN/"overlap.json",dict(links=links,table=sha(rowsfile),source=sha(ROOT/"rank_overlap.py"),
              note=sha(PUB/"overlap.md"),results=result))
