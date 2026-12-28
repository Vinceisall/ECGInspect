"""Budget-trained ranking. Deploy with hard top-k, never use labels or treat scores as counts."""
from pathlib import Path
import numpy as np
from multi_model import context, forward

PUB = Path(__file__).resolve().parent/"ranking"
ARMS = ("count","pair","soft","pure")
SEEDS = (7511,7512,7513)


def scores(ch,s,paths):
    other = ch.copy()
    other[:,0] *= -1
    out = []
    for path in paths:
        a,b = [forward(x,s,path)[0] for x in (ch,other)]
        out.append(((a+b)*.5).sum((1,2)))
    return np.stack(out)


def compare(ch,s):
    return {m:scores(ch,s,[PUB/f"{m}-{i}.json" for i in SEEDS]) for m in ARMS}


def explain(ch,signal):
    return {m:v.mean(0).tolist() for m,v in compare(ch,context(signal,len(ch))).items()}
