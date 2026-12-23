"""Fit and audit a final-block arithmetic edit with frozen validation selection."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from zero_benchmark_v8 import RESULTS, add_pair, transitions
from zero_cycle_v8 import BASE, Runner, check_reload, factors, unit
from zero_final_block_v8 import LAYER, snapshot, evaluate_snapshot

OUT = RESULTS / "smollm2-360m-zero-v9"
STEPS = (0, 5, 15, 35, 70, 120)
DOSES = (.5, 1., 1.5, 2.)
FORMS = {
    "train": ("{a} - {b} =", "What is {a} minus {b}? Answer:",
              "Subtract {b} from {a}. Result:", "Compute {a} - {b}. Answer:"),
    "dev": ("{a} minus {b} equals", "{a} take away {b} gives"),
    "test": ("Evaluate {a} minus {b}. Result:", "Work out {a} - {b}. The answer is",
             "The difference between {a} and {b} is"),
}


def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    temp.replace(path)


def manifest():
    rows = []
    for split, (start, n) in {"train":(12, 42), "dev":(56, 24), "test":(101, 30)}.items():
        for i in range(n):
            a = start+i
            form = FORMS[split][i % len(FORMS[split])]

            prefix = "8 - 3 = 5\n9 - 7 = 2\n" if (i//len(FORMS[split]))%2 else ""
            add_pair(rows, pair=f"{split}-{i:02}", split=split, facet="subtraction",
                     template=form, family=f"minuend-{a}",
                     items=[(prefix+form.format(a=a,b=a-k), str(k), str(1-k),
                             ["subtract",a,a-k]) for k in (0,1)])
            for row in rows[-2:]:
                row["scaffold"] = bool(prefix)
        if split != "train":
            for i, noun in enumerate(("keys", "coins", "shells", "pins", "cups", "cards")):
                a = start+i
                forms = [
                    ("nonzero", f"{a} - {a-3} =", "3", "0", f"{a} + 0 =", str(a), "0"),
                    ("absence", f"A box held {i+2} {noun}. All were taken out. Are any still inside? Answer:",
                     "no", "yes", f"A box held {i+2} {noun}. One was taken out. Are any still inside? Answer:", "yes", "no"),
                    ("language", f"The {noun} near the {['door','desk','wall'][i%3]}",
                     "are", "is", f"The {['book','cup','hat','pen','coin','ring'][i]} near the {noun}",
                     "is", "are"),
                ]
                for facet,p,e,f,q,g,h in forms:
                    prefix = "Quick check. " if split == "dev" else ""
                    add_pair(rows, pair=f"{split}-{facet}-{i}", split=split, facet=facet,
                             template=facet, family=noun,
                             items=[(prefix+p,e,f,None),(prefix+q,g,h,None)])
                    for row in rows[-2:]:
                        row["scaffold"] = False
    assert len({r["prompt"] for r in rows}) == len(rows)
    return rows


def digit_points(batches):
    xx, zz = [], []
    for batch in batches:
        points, tokens, lengths = batch["layout"]
        off = 0
        for a,b in zip(lengths[::2], lengths[1::2], strict=True):
            assert points[off:off+a] == points[off+a:off+a+b]
            j = points[off+a-1]
            xx.append(batch["features"][j])
            zz.append(batch["residual"][j])
            off += a+b
    return torch.stack(xx), torch.stack(zz)


def fit(runner, train, batches, baseline, penalty):
    x,z = digit_points(batches)
    selectable = torch.tensor([baseline[r["id"]]["correct"] for r in train])
    target = torch.tensor([r["role"]=="target" for r in train]) & selectable
    control = torch.tensor([r["role"]=="control" for r in train])
    zero,one = [runner.encode(" "+v)[-1] for v in ("0","1")]
    diff = (runner.model.lm_head.weight[zero]-runner.model.lm_head.weight[one]).detach()
    rms = runner.model.model.norm.weight.detach()
    return fit_frozen(x,z,target,control,diff,rms,runner.model.config.rms_norm_eps,penalty,STEPS)


def fit_frozen(x,z,target,control,diff,rms,eps,penalty,steps):
    """Fit the original rank-one update from frozen training features."""
    left = unit(-rms*diff)[:,None]

    gram = x@x.T
    reg = .15*gram.diag().mean()
    basis = torch.linalg.solve_triangular(torch.linalg.cholesky(gram+reg*torch.eye(len(x))),
                                         x, upper=False)
    feature = x@basis.T
    def margin(h):
        return (h*torch.rsqrt(h.square().mean(-1,keepdim=True)+eps)*rms)@diff
    base = margin(z)
    theta = torch.zeros(len(x), requires_grad=True)
    opt = torch.optim.Adam([theta], lr=.045)
    history, updates = [], {}
    for step in range(max(steps)+1):
        opt.zero_grad()
        shift = feature@theta
        m = margin(z+shift[:,None]*left.T)
        target_loss = torch.nn.functional.softplus(m[target]+1.75).mean()
        preservation = (m[control]-base[control]).square().mean()
        loss = target_loss+penalty*preservation+.012*theta.square().sum()
        loss.backward()
        if step in steps:
            right = (theta.detach()@basis)[None,:]
            updates[step] = (left,right)
            g = (theta.grad@basis).detach()
            history.append(dict(step=step, loss=float(loss.detach()), target=float(target_loss.detach()),
                                preservation=float(preservation.detach()), weight_norm=float(right.norm()),
                                coefficient_gradient_norm=float(theta.grad.norm()),
                                right=right[0].tolist(), coefficient_gradient=theta.grad.tolist(),
                                search_direction=g.tolist()))
        opt.step()
    return updates, history


def audit(dev, before, after):
    parts = transitions(dev,before,after)
    target = [v for k,v in parts.items() if k.endswith("/subtraction/target")]
    controls = [v for k,v in parts.items() if not k.endswith("/subtraction/target")]
    return dict(target_losses=sum(len(v["lost"]) for v in target),
                target_n=sum(v["baseline_correct"] for v in target),
                control_losses=sum(len(v["lost"]) for v in controls),
                control_n=sum(v["baseline_correct"] for v in controls),
                control_drift=sum(abs(after[r["id"]]["margin"]-before[r["id"]]["margin"])
                                  for r in dev if r["role"]=="control") /
                              sum(r["role"]=="control" for r in dev))


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    rows=manifest()
    save("manifest.json",rows)
    save("protocol.json",dict(selection="maximize validation target losses subject to <= 5% baseline-correct protected losses, then minimize control drift",
                               steps=STEPS,doses=DOSES,penalties=[.1,1.,8.],layer=LAYER,
                               eligibility="forced-choice correct at baseline",heldout="disjoint subtraction templates and three-digit minuends"))
    runner=Runner()
    train,dev,test=([r for r in rows if r["split"]==s] for s in ("train","dev","test"))
    ts,tbase=snapshot(runner,train)
    ds,dbase=snapshot(runner,dev)
    records,paths,best=[],[],None
    for penalty in (.1,1.,8.):
        fits,history=fit(runner,train,ts,tbase,penalty)
        paths.append(dict(penalty=penalty,steps=history))
        save("optimization.json",paths)
        for step,(left,right) in fits.items():
            for dose in DOSES if step else (0.,):
                with torch.inference_mode():
                    scored=evaluate_snapshot(runner,ds,dev,left,right,dose)
                row=dict(penalty=penalty,step=step,dose=dose,**audit(dev,dbase,scored))
                records.append(row)
                key=(row["target_losses"],-row["control_drift"],-float(right.norm())*dose)
                if row["target_losses"] and row["control_losses"]<=.05*row["control_n"] and (best is None or key>best[0]):
                    best=(key,row,left,right*dose,scored)
        save("validation.json",dict(baseline=dbase,trials=records))
        print("sweep",penalty,"best",best[1] if best else None,flush=True)
    if best:
        _,chosen,left,right,scored=best
    else:
        chosen=None
        left,right=fits[0]
    path=OUT/"zero_360m.safetensors"
    save_file({"layer_31_left":left.clone().contiguous(),"layer_31_right":right.clone().contiguous()},path)
    update=factors(path)
    reloaded=runner.score(dev[:16],updates=update)
    equiv=check_reload(runner,update,dev[:16],reloaded)
    if best:
        assert max(abs(reloaded[k]["margin"]-scored[k]["margin"]) for k in reloaded)<.002
    with (BASE/"model.safetensors").open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    w=runner.modules[LAYER].weight.detach()
    save("selection.json",dict(chosen=chosen,equivalence=equiv,checkpoint_sha256=digest,
                               factor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               left=left[:,0].tolist(),right=right[0].tolist(),
                               relative_norm=float(left.norm()*right.norm()/w.norm()),
                               weight_rows=w[::30].tolist(),
                               weight_row_indices=list(range(0,w.shape[0],30))))
    bas=runner.score(test)
    ed=runner.score(test,updates=update)
    lex=runner.score(test,lexical=True)
    save("evaluation.json",dict(baseline=bas,edited=ed,lexical=lex,
                                transitions=transitions(test,bas,ed)))
    from zero_transfer_v8 import traces
    viz=[r for i,r in enumerate(test) if i<36 or i%6==0]
    btrace=traces(runner,viz)
    etrace=traces(runner,viz,updates=update)
    xx,zz=digit_points(ts)
    payload={}
    for tag,data in (("base",btrace),("edited",etrace)):
        payload[tag]=torch.stack([data[i,"residual"][:,1] for i in range(32)]).numpy()
    import numpy as np
    np.savez_compressed(OUT/"geometry.npz",ids=[r["id"] for r in viz],
                        train_features=xx.numpy(),train_residual=zz.numpy(),**payload)
    print("held-out likelihood and latent geometry saved",flush=True)
    btext=runner.generate(test)
    etext,replay=runner.replay(test,btext,updates=update)
    save("generation.json",dict(baseline=btext,edited=etext,replay=replay,
                                transitions=transitions(test,btext,etext)))


if __name__=="__main__":
    main()
