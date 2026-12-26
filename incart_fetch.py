"""Retrieve the first INCART recording per source Holter, with SHA-256 verification."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
import time
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data" / "incart"
BASE = "https://physionet.org/files/incartdb/1.0.0/"
MANIFEST = "73464e360b982c521c144c67dff4899a09a5caf2110c6d98be6115c0d79120e7"


def get(name, digest, download):
    path = DATA / name
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    if not download:
        raise ValueError("Absent or corrupted INCART input: " + name)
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


def files(labels=False, download=False):
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = get("SHA256SUMS.txt", MANIFEST, download)
    hashes = {n: d for d, n in (s.split() for s in manifest.read_text().splitlines())}
    def checked(name):
        return get(name, hashes[name], download)
    ids = checked("RECORDS").read_text().split()
    mapping = checked("files-patients-diagnoses.txt").read_text(encoding="latin1")
    groups = [s.split() for s in mapping.splitlines() if re.match(r"^I\d\d\b", s)]
    if len(groups) != 32 or [i for g in groups for i in g] != ids or len(set(ids)) != 75:
        raise ValueError("Unexpected INCART group structure")
    cohort = [g[0] for g in groups]
    names = [i + ext for ext in ([".atr"] if labels else [".hea", ".dat"]) for i in cohort]
    with ThreadPoolExecutor(5) as pool:
        for k, _ in enumerate(pool.map(checked, names), 1):
            if download and k % 4 == 0:
                print(k, "/", len(names), flush=True)
    return cohort


if __name__ == "__main__":
    files(download=True)
