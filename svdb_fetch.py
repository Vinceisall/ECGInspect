"""Fetch only the PhysioNet SVDB files required by svdb_study.py."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data" / "svdb"
BASE = "https://physionet.org/files/svdb/1.0.0/"
MANIFEST = "59791a754f68ac6889424a22aced4bffc90b6d03389f9f49ae95b6e345be3552"


def get(name, digest, download):
    path = DATA / name
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    if not download:
        raise ValueError("Missing or invalid SVDB file: " + name)
    for attempt in range(5):
        try:
            with urlopen(BASE + name, timeout=40) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Checksum failed for " + name)
            path.write_bytes(payload)
            return path
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def files(labels=False, download=False):
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = get("SHA256SUMS.txt", MANIFEST, download)
    hashes = {n: d for d, n in (line.split() for line in manifest.read_text().splitlines())}
    ids = sorted(get("RECORDS", hashes["RECORDS"], download).read_text().split())
    if len(set(ids)) != 78 or len(ids) != 78:
        raise ValueError("Unexpected record list")
    names = [i + ext for ext in ([".atr"] if labels else [".hea", ".dat"]) for i in ids]
    with ThreadPoolExecutor(6) as pool:
        for k, _ in enumerate(pool.map(lambda n: get(n, hashes[n], download), names), 1):
            if download and k % 13 == 0:
                print(k, "/", len(names), flush=True)
    return ids


if __name__ == "__main__":
    files(download=True)
