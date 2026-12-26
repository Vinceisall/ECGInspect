"""Plot the paired allocation effects in the published stage-three tables."""
import csv
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(out):
    fig, axes = plt.subplots(1,3,figsize=(7.5,2.45),sharey=True)
    for ax, name, label in zip(axes, ["incart","mitdb","svdb"],["INCART","MIT-BIH","SVDB"]):
        with (ROOT/"adaptive"/name/"rounds.csv").open(encoding="utf8") as f:
            delta = [100*(int(r["posterior"])-int(r["static"]))/int(r["errors"])
                     for r in csv.DictReader(f) if r["cap"]=="36" and r["noise"]=="exact"]
        ax.axhline(0, color="#5b6b73", lw=1)
        ax.bar(np.arange(1,31),delta,width=.85,color=["#00796b" if d>=0 else "#b65228" for d in delta])
        ax.set_title(label, fontsize=11, fontweight="bold", color="#173748")
        ax.set_xticks([1,10,20,30])
        ax.set_ylim(-4.5,3.5)
        ax.spines[["top","right","bottom","left"]].set_visible(False)
        ax.tick_params(length=0,labelsize=9)
        ax.yaxis.grid(True,alpha=.21)
    axes[0].set_ylabel("Coverage change (pp)",fontsize=9)
    axes[1].set_xlabel("Grouping index",fontsize=9)
    fig.tight_layout(pad=.45)
    fig.savefig(out,dpi=250)
    plt.close(fig)


if __name__=="__main__":
    (ROOT/"runtime").mkdir(exist_ok=True)
    plot(ROOT/"runtime"/"feedback.png")
