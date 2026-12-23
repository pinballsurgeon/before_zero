from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/smollm2-360m-zero-v9"
OUT = ROOT / "figures"
BASE, ORIGINAL, GUARDED = "#52677c", "#bb543c", "#157a75"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def cohort(groups, target):
    selected = [value for key, value in groups.items()
                if key.endswith("/subtraction/target") == target]
    return sum(len(x["lost"]) for x in selected), sum(x["baseline_correct"] for x in selected)


def results():
    held = read("evaluation.json")
    decoded = read("generation.json")
    confirmation = read("guard_evaluation.json")
    confirmed_text = read("guard_generation.json")
    return {
        "original_test": {
            label: {role: cohort(groups, role == "target") for role in ("target", "protected")}
            for label, groups in (("two_choice", held["transitions"]), ("greedy", decoded["transitions"]))
        },
        "fresh_confirmation": {
            mode: {
                name: {role: cohort(groups, role == "target") for role in ("target", "protected")}
                for name, groups in arms.items()
            } for mode, arms in (("two_choice", confirmation["forced"]), ("greedy", confirmed_text["greedy"]))
        }
    }


def format_axes(axes):
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dce6ed", linewidth=.65)
        axis.set_axisbelow(True)


def outcome_figure(summary):
    fresh = summary["fresh_confirmation"]["greedy"]
    frames = read("equation_frames.json")
    target = [r["id"] for r in frames["rows"] if r["role"] == "target"]
    protected = [r["id"] for r in frames["rows"] if r["role"] == "control"]
    fig, axes = plt.subplots(1, 2, figsize=(11,4), layout="constrained")
    for i,(name,color) in enumerate((("original",ORIGINAL),("guarded",GUARDED))):
        ratios = [fresh[name][role] for role in ("target","protected")]
        bars = axes[0].bar(np.arange(2)+(i-.5)*.34,[k/n for k,n in ratios],.32,
                           color=color,label=name.capitalize())
        axes[0].bar_label(bars,labels=[f"{k}/{n}" for k,n in ratios],padding=4)
    axes[0].set(xticks=[0,1],xticklabels=["Zero-result targets","Protected"],ylim=(0,1.17),
                ylabel="Previously correct answers lost",title="Fresh confirmation · greedy")
    axes[0].legend(frameon=False,loc="upper right")
    for i,(group,color,label) in enumerate(((target,ORIGINAL,"Expected 0"),(protected,GUARDED,"Expected 1"))):
        for key in group:
            vals = [np.exp(frames[m][key]["logp"][0]) for m in ("baseline","edited")]
            axes[1].plot([0,1],vals,marker="o",color=color,alpha=.65,label=label if key==group[0] else None)
    axes[1].set(xticks=[0,1],xticklabels=["Baseline","Guarded"],ylim=(0,.82),
                ylabel="Complete continuation probability",title="Fixed equation prefixes")
    axes[1].legend(frameon=False,loc="center left")
    format_axes(axes)
    fig.savefig(OUT/"outcomes.png",dpi=180)
    plt.close(fig)


def weight_figure():
    names = ("original","guarded")
    patches = {name:load_file(ROOT/"checkpoints"/name/"factors.safetensors") for name in names}
    matrices = {name:p["layer_31_left"]@p["layer_31_right"] for name,p in patches.items()}
    old,new = matrices.values()
    grid = [m.reshape(30,32,40,64).transpose(0,2,1,3).reshape(30,40,2048) for m in (old,new,new-old)]
    signed = [np.take_along_axis(t,np.abs(t).argmax(-1)[...,None],axis=-1)[...,0] for t in grid]
    limit = max(float(np.abs(t).max()) for t in signed)
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout="constrained",sharey=True)
    for axis,values,title in zip(axes,signed,("Original ΔW","Guarded ΔW","Guarded − original"),strict=True):
        image=axis.imshow(values,extent=(0,2560,0,960),origin="lower",aspect="auto",
                          cmap="RdBu_r",vmin=-limit,vmax=limit)
        axis.set(title=title,xlabel="MLP input channel")
    axes[0].set_ylabel("Residual output channel")
    fig.colorbar(image,ax=axes,label="Signed peak per 32 × 64 tile",shrink=.82)
    fig.savefig(OUT/"weight-edits.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    summary=results()
    (OUT/"outcomes.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    outcome_figure(summary)
    weight_figure()
