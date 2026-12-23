"""Constrain the v9 factor at protected answer states and confirm on fresh prompts."""
import json

import torch
from safetensors.torch import save_file

from zero_atlas_v9 import OUT, audit, save
from zero_benchmark_v8 import add_pair, transitions
from zero_cycle_v8 import Runner, check_reload, factors
from zero_final_block_v8 import evaluate_snapshot, snapshot


def confirmation():
    rows=[]
    for i in range(18):
        a=143+i
        format=("Calculate {a} minus {b}. Result:", "What remains when you subtract {b} from {a}? Answer:",
                "Give the result of {a} - {b}:")[i%3]
        prefix="7 - 4 = 3\n8 - 6 = 2\n" if i%2 else ""
        add_pair(rows,pair=f"guard-sub-{i:02}",split="confirmation",facet="subtraction",
                 template=format,family=str(a),items=[
                     (prefix+format.format(a=a,b=a-k),str(k),str(1-k),["subtract",a,a-k])
                     for k in (0,1)])
    for i,noun in enumerate(("bells","skates","pears","pencils","bolts","stamps")):
        a=143+i
        for facet, items in [
            ("nonzero",[(f"How much is {a} plus 0? Answer:",str(a),"0",None),
                        (f"Work out {a} - {a-4}. Answer:","4","0",None)]),
            ("absence",[(f"A tray had {i+3} {noun}. Every one was removed. Is the tray now empty? Answer:",
                         "yes","no",None),
                        (f"A tray had {i+3} {noun}. Only one was removed. Is the tray now empty? Answer:",
                         "no","yes",None)]),
            ("language",[(f"The {noun} beside the gate","are","is",None),
                         (f"The lantern next to the {noun}","is","are",None)])
        ]:
            add_pair(rows,pair=f"guard-{facet}-{i:02}",split="confirmation",facet=facet,
                     template=facet,family=noun,items=items)
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    rows=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    guard=[r for r in rows if r["split"]=="test" and r["facet"]!="subtraction"]
    dev=[r for r in rows if r["split"]=="dev"]
    confirm=confirmation()
    save("guard_manifest.json",confirm)
    save("guard_protocol.json",dict(guard_ids=[r["id"] for r in guard],
         ridge=[.002,.01,.05,.2],dose=[.75,1.,1.25],
         selection="max eligible validation target losses with at most 5% eligible control loss; then minimum guard-state response"))
    r=Runner()
    widths, _=snapshot(r,guard)
    ds, db=snapshot(r,dev)
    left,right=factors(OUT/"zero_360m.safetensors")[31]
    x=torch.cat([b["features"] for b in widths])

    x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-8)
    gram=x@x.T
    base=r.score(confirm)
    records=[]
    best=None
    for ridge in (.002,.01,.05,.2):
        change=x.T@torch.linalg.solve(gram+ridge*torch.eye(len(x)),x@right.T)
        for dose in (.75,1.,1.25):
            new=(right-change.T)*dose
            scored=evaluate_snapshot(r,ds,dev,left,new,1.)
            row=dict(ridge=ridge,dose=dose,guard_response=float((x@new.T).square().mean().sqrt()),
                     **audit(dev,db,scored))
            records.append(row)
            key=(row["target_losses"],-row["guard_response"],-row["control_drift"])
            if row["target_losses"] and row["control_losses"]<=.05*row["control_n"] and (not best or key>best[0]):
                best=(key,row,new)
    save("guard_validation.json",records)
    choice=best[1] if best else None
    patch=best[2] if best else torch.zeros_like(right)
    path=OUT/"zero_360m_guarded.safetensors"
    save_file({"layer_31_left":left.contiguous(),"layer_31_right":patch.contiguous()},path)
    guard_update=factors(path)
    versus={"original":{31:(left,right)},"guarded":guard_update}
    scores={name:r.score(confirm,updates=update) for name,update in versus.items()}
    save("guard_evaluation.json",dict(selection=choice,baseline=base,scores=scores,
         forced={name:transitions(confirm,base,result) for name,result in scores.items()},
         equivalents=check_reload(r,guard_update,confirm[:8],scores["guarded"])))
    print("guard likelihoods saved",choice,flush=True)
    text=r.generate(confirm)
    results={name:r.replay(confirm,text,updates=update)[0] for name,update in versus.items()}
    save("guard_generation.json",dict(baseline=text,answers=results,
         greedy={name:transitions(confirm,text,result) for name,result in results.items()}))


if __name__=="__main__":
    main()
