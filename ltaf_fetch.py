"""Retrieve the Long-Term AF Database, first hour and verified headers/annotations."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import Request, urlopen
from http.client import IncompleteRead

SIZE = 128 * 3600 * 2 * 2

DATA = Path(__file__).resolve().parent / "data" / "ltafdb"
BASE = "https://physionet.org/files/ltafdb/1.0.0/"
MANIFEST = "9ad85f6b46d896b7a5579c70fd05bef1e39b8e2b1aeb2b2bdfde465c4aec3ad1"


def get(name, digest, download):
    path = DATA / name
    prefix = name.endswith(".dat")
    if prefix and path.is_file() and path.stat().st_size == SIZE:
        return path
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    if not download:
        raise ValueError("Absent or corrupted LTAFDB input: " + name)
    for attempt in range(5):
        try:
            req = Request(BASE + name)
            if prefix:
                req.add_header("Range", f"bytes=0-{SIZE-1}")
            with urlopen(req, timeout=90) as response:
                if prefix and (response.status != 206 or not response.headers.get(
                        "Content-Range", "").startswith(f"bytes 0-{SIZE-1}/")):
                    raise ValueError("Unexpected range")
                payload = response.read()
            if (len(payload) != SIZE if prefix else sha256(payload).hexdigest() != digest):
                raise ValueError("Invalid checksum: " + name)
            path.write_bytes(payload)
            return path
        except (ValueError, OSError, IncompleteRead):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def files(labels=False, download=False):
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = get("SHA256SUMS.txt", MANIFEST, download)
    hashes = {n: d for d, n in (s.split() for s in manifest.read_text().splitlines())}
    def checked(name):
        return get(name, hashes[name], download)
    ids = checked("RECORDS").read_text().split()
    if len(set(ids)) != 84 or len(ids) != 84:
        raise ValueError("Unexpected LTAFDB group structure")
    cohort = sorted(ids)
    names = [i + ext for ext in ([".atr"] if labels else [".hea", ".dat"]) for i in cohort]
    with ThreadPoolExecutor(5) as pool:
        for k, _ in enumerate(pool.map(checked, names), 1):
            if download and k % 4 == 0:
                print(k, "/", len(names), flush=True)
    return cohort


if __name__ == "__main__":
    files(download=True)
