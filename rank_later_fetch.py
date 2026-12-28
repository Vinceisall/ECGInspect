"""Get the 540–570 min slice for the first record of each LTST participant."""
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from urllib.request import Request, urlopen
import time
import ltst_fetch as src

DATA=src.DATA.parent/"ltst-ranking2"


def subjects():
    ids={}
    for rid in src.files():
        ids.setdefault(rid[:-1],rid)
    if len(ids)!=80:
        raise ValueError("Unexpected number of participants")
    return list(ids.values())


def fetch(rid):
    # Keep the original study's inputs untouched; use the published header.
    path=DATA/(rid+".dat")
    length=src.size(rid)
    span=f"{18*length}-{19*length-1}"
    if path.is_file() and path.stat().st_size==length:
        return
    for j in range(7):
        try:
            base=(src.AUTHOR,src.ARCHIVE,src.BASE)[j%3]
            request=Request(base+rid+".dat",headers={"Range":"bytes="+span})
            with urlopen(request,timeout=90) as res:
                if res.status!=206 or not res.headers.get("Content-Range","").startswith("bytes "+span+"/"):
                    raise ValueError("Unexpected response for "+rid)
                v=res.read()
            if len(v)!=length:
                raise ValueError("Truncated file "+rid)
            path.write_bytes(v)
            return
        except (ValueError,OSError,IncompleteRead):
            if j==6:
                raise
            time.sleep(2**j)


def files(download=False):
    ids=subjects()
    DATA.mkdir(exist_ok=True,parents=True)
    for rid in ids:
        name=rid+".hea"
        (DATA/name).write_bytes((src.DATA/name).read_bytes())
    if download:
        with ThreadPoolExecutor(4) as pool:
            for i,_ in enumerate(pool.map(fetch,ids),1):
                if i%10==0:
                    print(i,flush=True)
    for rid in ids:
        if (DATA/(rid+".dat")).stat().st_size!=src.size(rid):
            raise ValueError("Incorrect range "+rid)
    return ids


if __name__=="__main__":
    files(download=True)
