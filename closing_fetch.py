"""Verified byte ranges for the final allocation study, separate from earlier waveform copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
import time
from urllib.request import Request, urlopen
import ltaf_fetch as af
from rank_later_fetch import subjects, src as st

ROOT = st.DATA.parents[1]
DATA = ROOT/"data/final-eval"
# first 30-min block (zero-based), length in blocks, Hz
CONFIG = {"st":(25,1,250),"af":(9,1,128)}


def cohort(db):
    return subjects() if db=="st" else af.files()


def source(db):
    return st if db=="st" else af


def bounds(db,rid):
    start,n,hz = CONFIG[db]
    size = st.size(rid) if db=="st" else af.SIZE//2
    return start*size, n*size


def fetch(db,rid,download):
    folder = DATA/db
    name = rid+".dat"
    path = folder/name
    header = source(db).DATA/(rid+".hea")
    start,length = bounds(db,rid)
    span = f"{start}-{start+length-1}"
    if download:
        (folder/header.name).write_bytes(header.read_bytes())
    if (folder/header.name).read_bytes()!=header.read_bytes():
        raise ValueError("Header changed "+rid)
    if path.exists() and path.stat().st_size==length:
        return
    if not download:
        raise ValueError("Missing range "+rid)
    hosts = (st.AUTHOR,st.ARCHIVE,st.BASE) if db=="st" else (
        af.BASE,"https://archive.physionet.org/physiobank/database/ltafdb/")
    for i in range(8):
        try:
            req = Request(hosts[i%len(hosts)]+name,headers={"Range":"bytes="+span})
            with urlopen(req,timeout=80) as resp:
                if resp.status!=206 or not resp.headers.get("Content-Range","").startswith("bytes "+span+"/"):
                    raise ValueError("Wrong range "+rid)
                b = resp.read()
            if len(b)!=length:
                raise ValueError("Truncated file "+rid)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(b)
            tmp.replace(path)
            return
        except (ValueError,OSError,IncompleteRead) as err:
            if i==7:
                raise
            if i>=2:
                print(db,rid,str(err)[:60],flush=True)
            time.sleep(min(30,2**i))


def files(db,download=False):
    (DATA/db).mkdir(exist_ok=True,parents=True)
    ids = cohort(db)
    with ThreadPoolExecutor(4) as pool:
        pending = [pool.submit(fetch,db,r,download) for r in ids]
        for j,f in enumerate(as_completed(pending),1):
            f.result()
            if download and (j%10==0 or j==len(ids)):
                print(db,j,flush=True)
    return ids


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db",choices=CONFIG)
    files(parser.parse_args().db,True)
