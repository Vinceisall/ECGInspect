"""Download full MIT-BIH Long-Term ECG files with official checksums."""
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request,urlopen
import time
from hashlib import sha256

DATA=Path(__file__).resolve().parent/"data/ltdb"
HOSTS=("https://archive.physionet.org/physiobank/database/ltdb/",
       "https://physionet.org/files/ltdb/1.0.0/")
MANIFEST="c0819a5e588064a6bb7bbaa5b6e2e17e59cdb6c848cfa17b84e8c0f2db5311b1"


def get(name,digest,download):
    dest=DATA/name
    if dest.exists() and sha256(dest.read_bytes()).hexdigest()==digest:
        return dest
    if not download:
        raise ValueError("Missing or changed "+name)
    data=bytearray()
    total=None
    while total is None or len(data)<total:
        for attempt in range(6):
            try:
                host=HOSTS[1] if name=="SHA256SUMS.txt" else HOSTS[attempt%2]
                req=Request(host+name)
                if name.endswith(".dat"):
                    req.add_header("Range",f"bytes={len(data)}-{len(data)+3071999}")
                with urlopen(req,timeout=80) as f:
                    chunk=f.read()
                    if f.status==206:
                        span,size=f.headers["Content-Range"].split("/")
                        if span!=f"bytes {len(data)}-{len(data)+len(chunk)-1}":
                            raise ValueError("Unexpected range")
                        total=int(size)
                    else:
                        data.clear()
                        total=len(chunk)
                    if not chunk:
                        raise ValueError("Empty download")
                    data.extend(chunk)
                break
            except (OSError,ValueError,IncompleteRead):
                if attempt==5:
                    raise
                time.sleep(2**attempt)
    if sha256(data).hexdigest()!=digest:
        raise ValueError("Checksum mismatch "+name)
    dest.write_bytes(data)
    print("Verified",name,flush=True)
    return dest


def files(labels=False,download=False):
    DATA.mkdir(exist_ok=True,parents=True)
    manifest=get("SHA256SUMS.txt",MANIFEST,download)
    hashes={n:h for h,n in (line.split() for line in manifest.read_text().splitlines())}
    ids=get("RECORDS",hashes["RECORDS"],download).read_text().split()
    if len(set(ids))!=7 or len(ids)!=7:
        raise ValueError("Wrong recording count")
    def check(name):
        return get(name,hashes[name],download)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(check,[i+ext for ext in ([".atr"] if labels else [".hea",".dat"]) for i in ids]))
    return ids


if __name__=="__main__":
    files(download=True)
