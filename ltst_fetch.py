"""Long-Term ST Database. Range requests contain minutes 60-90 only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
import time
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent / "data/ltstdb"
BASE = "https://physionet.org/files/ltstdb/1.0.0/"
AUTHOR = "https://lbcsi.fri.uni-lj.si/ltstdb/ltstdb/"
ARCHIVE = "https://archive.physionet.org/physiobank/database/ltstdb/"
MANIFEST = "88b8c6d17451d758defb3355526430d607f0eeccf7fc9bb7dc992cde212c220e"
RATE = 250


def size(rid):
    return int(rid[1])*RATE*1800*3//2


def get(name, digest, download):
    path = DATA/name
    signal = name.endswith(".dat")
    if signal:
        length = size(path.stem)
        span = f"{2*length}-{3*length-1}"
    if path.exists():
        if signal and path.stat().st_size==length:
            return path
        if not signal and sha256(path.read_bytes()).hexdigest()==digest:
            return path
    if not download:
        raise ValueError("Missing or invalid input "+name)
    for j in range(9):
        try:
            mirrors = (ARCHIVE,BASE,AUTHOR) if name.endswith(".hea") else (AUTHOR,ARCHIVE,BASE)
            host = BASE if name in ("SHA256SUMS.txt","RECORDS") else mirrors[j%3]
            req = Request(host+name, headers={"User-Agent":"ECGInspect/0.9 (research; WFDB)"})
            if signal:
                req.add_header("Range","bytes="+span)
            with urlopen(req,timeout=90) as r:
                if signal and (r.status!=206 or not r.headers.get("Content-Range","").startswith("bytes "+span+"/")):
                    raise ValueError("Invalid byte range")
                payload=r.read()
            if signal:
                if len(payload)!=length:
                    raise ValueError("Invalid excerpt "+name)
            elif sha256(payload).hexdigest()!=digest:
                raise ValueError("Invalid file "+name)
            path.write_bytes(payload)
            return path
        except (OSError,ValueError,IncompleteRead) as e:
            if j==8:
                raise
            if j>=2:
                print(name, str(e)[:64], flush=True)
            time.sleep(min(90,2**(j+2)))


def files(labels=False,download=False):
    DATA.mkdir(parents=True,exist_ok=True)
    manifest=get("SHA256SUMS.txt",MANIFEST,download)
    hashes={n:h for h,n in (s.split(maxsplit=1) for s in manifest.read_text().splitlines())}
    ids=sorted(get("RECORDS",hashes["RECORDS"],download).read_text().split())
    if len(ids)!=86 or len(set(ids))!=86 or len({i[:-1] for i in ids})!=80:
        raise ValueError("Unexpected LTST cohort")

    def check(rid):
        for ext in ([".atr"] if labels else [".hea",".dat"]):
            get(rid+ext,hashes[rid+ext],download)

    with ThreadPoolExecutor(4) as pool:
        for k,_ in enumerate(pool.map(check,ids),1):
            if download and (k%10==0 or k==len(ids)):
                print(k,len(ids),flush=True)
    return ids


if __name__=="__main__":
    files(download=True)

