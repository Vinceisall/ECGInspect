"""Retrieve the European ST-T Database, with SHA-256 verification."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data" / "edb"
BASE = "https://physionet.org/files/edb/1.0.0/"
MANIFEST = "c091f227f1efc88d560519dd624d052397a8a26289ee0231a8752fde6c5fe994"


def get(name, digest, download):
    path = DATA / name
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    if not download:
        raise ValueError("Absent or corrupted EDB input: " + name)
    for attempt in range(5):
        try:
            with urlopen(BASE + name, timeout=75) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Invalid checksum: " + name)
            path.write_bytes(payload)
            return path
        except (ValueError, OSError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def person(rid):
    # Only records in RECORDS are used. e0120 is absent.
    for block in [(118,119,121,122), (123,124,125,126), (129,133), (136,139),
                  (147,148), (154,155), (162,163)]:
        if int(rid[1:]) in block:
            return f"e{block[0]:04d}"
    return rid


def files(labels=False, download=False):
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = get("SHA256SUMS.txt", MANIFEST, download)
    hashes = {n: d for d, n in (s.split() for s in manifest.read_text().splitlines())}
    def checked(name):
        return get(name, hashes[name], download)
    ids = checked("RECORDS").read_text().split()
    if len(set(ids)) != 90 or len(ids) != 90 or len(set(map(person, ids))) != 79:
        raise ValueError("Unexpected EDB group structure")
    cohort = sorted(ids)
    names = [i + ext for ext in ([".atr"] if labels else [".hea", ".dat"]) for i in cohort]
    with ThreadPoolExecutor(5) as pool:
        for k, _ in enumerate(pool.map(checked, names), 1):
            if download and k % 4 == 0:
                print(k, "/", len(names), flush=True)
    return cohort


if __name__ == "__main__":
    files(download=True)
