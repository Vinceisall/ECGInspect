"""Use just the three source noise records in the public PhysioNet NSTDB archive."""
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import json
import time

from confirm import ROOT, wfdb, np, sha, require

DATA = ROOT/"data/nstdb"
ARCHIVE = "https://archive.physionet.org/physiobank/database/nstdb/"
NOISE = ("bw", "ma", "em")


def fetch(name):
    path = DATA/name
    if path.is_file():
        return
    for attempt in range(5):
        try:
            with urlopen(ARCHIVE+name, timeout=65) as f:
                data = f.read()
            if name.endswith(".dat"):
                require(len(data)==1950000, "Invalid noise length")
            else:
                require(data.startswith(name[:2].encode()+b" "), "Invalid noise header")
            path.write_bytes(data)
            return
        except (ValueError, OSError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def noise(name):
    require(name in NOISE, "Unknown artifact")
    rec = wfdb.rdrecord(str(DATA/name), physical=False)
    x = rec.d_signal.astype(np.int64)
    require(x.shape==(650000,2) and rec.fs==360 and
            np.array_equal(x.sum(0)%65536, np.array(rec.checksum)%65536) and
            np.array_equal(x[0], rec.init_value), "Check full WFDB noise record "+name)
    return x[:,0].astype(float)


def files(download=False):
    DATA.mkdir(parents=True, exist_ok=True)
    names = [k+ext for k in NOISE for ext in (".hea",".dat")]
    if download:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch, names))
    for k in NOISE:
        noise(k)
    hashes = {n:sha(DATA/n) for n in names}
    lock = ROOT/"ood/noise.json"
    if lock.exists():
        require(hashes==json.loads(lock.read_bytes()), "Noise file digest mismatch")
    return hashes


if __name__=="__main__":
    print(files(download=True))
