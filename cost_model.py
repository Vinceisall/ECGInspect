"""Portable models. No labels, subject identity, or assumed density at inference."""
from pathlib import Path
from rank_model import context, scores

ROOT = Path(__file__).resolve().parent
PUB = ROOT/"cost"
RUN = ROOT/"runtime/cost"
SEEDS = (7411,7412,7413)
TRAIN = ("equal","sqrt","linear","count")
MODELS = (*TRAIN,"base","prior")
THRESHOLD = 45


def paths(m):
    if m=="base":
        return [ROOT/f"robust/single-{i}.json" for i in SEEDS]
    if m=="prior":
        return [ROOT/f"ranking/later/ftpure-{i}.json" for i in SEEDS]
    if m not in TRAIN:
        raise ValueError(m)
    return [PUB/f"{m}-{i}.json" for i in SEEDS]


def predict(ch,s):
    return {m:scores(ch,s,paths(m)) for m in MODELS}


def explain(ch,signal):
    return {"cost_"+m:v.mean(0).tolist() for m,v in predict(ch,context(signal,len(ch))).items()}
