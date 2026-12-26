"""Check live inference against cached development signals, detections and scores."""
from unittest.mock import patch

import numpy as np

from inference import MODEL, VERSION, analyze, identify
from prepare import CACHE, DATA, N, SPLIT, STEP, check_split
from study import predict


def verify(rid):
    wave = (DATA / (rid + ".dat")).read_bytes()
    _, clean, fs, n, known = identify((DATA / (rid + ".hea")).read_bytes(), wave, rid)
    if known != rid:
        raise ValueError(f"Unexpected source signal for {rid}")
    with patch("wfdb.rdann", side_effect=AssertionError("Annotation access during inference")):
        meta, blob = analyze(clean, wave, fs, n, known)
    rows = meta["segments"]
    with np.load(CACHE / (rid + ".npz")) as cached:
        np.testing.assert_equal(len(rows), N)
        np.testing.assert_array_equal(np.frombuffer(blob, dtype="<f4"),
                                      cached["signal"][:N * STEP].astype("<f4"))
        for field in ("primary", "secondary"):
            actual = [b for row in rows for b in row[field]]
            expected = cached[field]
            np.testing.assert_array_equal(actual, expected[expected < N * STEP])
        scores = np.array([row["score"] for row in rows])
        expected = predict(MODEL["models"]["fusion"], cached["features"])
        np.testing.assert_allclose(scores, expected, rtol=1e-8, atol=1e-12)
        return float(np.max(np.abs(scores - expected)))


if __name__ == "__main__":
    check_split()
    dev = SPLIT["dev"]
    differences = [verify(rid) for rid in dev]
    print(f"{VERSION}: {len(dev)} records, {N * len(dev)} segments. "
          f"Max absolute score difference: {max(differences):.3g}")

