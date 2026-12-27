"""Separate contiguous 30-minute excerpt for follow-up evaluation."""
from ltaf_fetch import (DATA, BASE, SIZE, ThreadPoolExecutor, Request, urlopen,
                        IncompleteRead, time, files)


def get_later(rid):
    out = DATA / (rid+".later")
    if out.exists() and out.stat().st_size == SIZE//2:
        return rid
    span = f"{SIZE}-{SIZE+SIZE//2-1}"
    for j in range(5):
        try:
            req = Request(BASE+rid+".dat", headers={"Range": "bytes="+span})
            with urlopen(req,timeout=90) as r:
                if r.status != 206 or not r.headers.get("Content-Range","").startswith("bytes "+span+"/"):
                    raise ValueError("Unexpected range")
                payload = r.read()
            if len(payload) != SIZE//2:
                raise ValueError("Wrong number of bytes")
            out.write_bytes(payload)
            return rid
        except (ValueError, OSError, IncompleteRead):
            if j==4:
                raise
            time.sleep(2**j)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        for k, _ in enumerate(pool.map(get_later, files()), 1):
            if k%7 == 0:
                print(k,flush=True)

