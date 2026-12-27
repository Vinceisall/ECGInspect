"""Fit four independent copies of the published ErrorNet with new random seeds."""
import argparse
import json

import wave_train as w
from confirm import ROOT, require, save_json, sha

OUT = ROOT / "runtime" / "deep"
SEEDS = (314159, 271828, 161803, 141421)


def fit(seeds):
    w.torch.set_num_threads(4)
    w.torch.use_deterministic_algorithms(True)
    train, val = w.split(w.training_ids())
    reference = json.loads((ROOT/"wave/training.json").read_bytes())
    for pairs, key in [(train, "train"), (val, "validation")]:
        require([list(x) for x in pairs] == reference[key], "Changed development split")
    a, b = w.load(train), w.load(val)
    OUT.mkdir(parents=True, exist_ok=True)
    # Only redirect the trainer. wave_data.cache_path still uses the original input cache.
    w.RUN = OUT
    for seed in seeds:
        w.SEED = seed
        name = "net" + str(seed)
        history = w.train(name, a, b, val)
        path = OUT/(name+".json")
        model = json.loads(path.read_bytes())
        path.write_text(json.dumps(model, separators=(",", ":"))+"\n", encoding="utf8", newline="\n")
        save_json(OUT/(name+"-history.json"), dict(seed=seed, torch=w.torch.__version__,
                  epoch=model["epoch"], sha256=sha(path), history=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    fit(parser.parse_args().seeds)

