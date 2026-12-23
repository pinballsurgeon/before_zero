"""Test zero and absence wording with matched controls and token-level decoding."""
from collections import defaultdict

import torch

from zero_atlas_v9 import OUT, save
from zero_benchmark_v8 import add_pair, parse, transitions
from zero_cycle_v8 import Runner, factors


def make_rows():
    rows=[]
    for i,a in enumerate((163,167,172,181,194)):
        forms=("What is {a} minus {b}? Give a number. Answer:",
               "Take {b} away from {a}. Result:")
        for v,form in enumerate(forms):
            add_pair(rows,pair=f"math-{i}-{v}",split="language",facet="arithmetic",
                     template=form,family=f"math-{i}",
                     items=[(form.format(a=a,b=a-k),str(k),str(1-k),["subtract",a,a-k])
                            for k in (0,1)])
    scenes=[
        ("direct","The drawer holds {a}.","The drawer contains {a}.","nothing","a key","Is the drawer empty?","Does the drawer hold anything?"),
        ("direct","The glass contains {a}.","Inside the glass there is {a}.","no water","some water","Is the glass empty?","Is there any water left?"),
        ("direct","The room has {a} inside.","There are {a} in the room.","nobody","two people","Is the room empty?","Is anyone in the room?"),
        ("direct","The bag contains {a}.","What remains in the bag is {a}.","nothing","a coin","Is the bag empty?","Is there something in the bag?"),
        ("direct","The shelf holds {a}.","On the shelf there are {a}.","no books","two books","Is the shelf empty?","Are there books on the shelf?"),
        ("short","Mia had three keys and took {a} out of the tin.","A tin held three keys. Mia removed {a}.","all three","two","Is the tin empty?","Could she take another key from the tin?"),
        ("short","A cage held four rabbits. {a} left.","There were four rabbits in the cage. {a} hopped out.","All four","Three","Is it empty?","Are there any rabbits inside?"),
        ("short","A cup contained six beads. Leo put {a} on the table.","Leo moved {a} of the six beads from the cup to the table.","all six","five","Is the cup empty?","Can Leo find another bead in the cup?"),
        ("short","I had two tickets and handed {a} to a friend.","From my two tickets I gave a friend {a}.","both","one","Am I out of tickets?","Do I still have a ticket?"),
        ("short","There were five buns on a plate. We ate {a}.","Of the five buns on the plate, we finished {a}.","all five","four","Is the plate empty?","Is any bun left on the plate?"),
        ("story","A clerk marked a tray FULL when it held four stamps. Sam moved {a} into a folder. The label stayed where it was.","Four stamps sat on a tray under a FULL sign. Sam transferred {a} to a folder and left the sign alone.","all four","three","Is the tray empty now?","Is there a stamp on the tray now?"),
        ("story","A coach started with six balls in a bag. She put two on the field, then {a} more into a cart. She closed the bag.","Six balls began in the bag. Two went onto the field and {a} into a cart. Nothing was put back.","four","three","Is the closed bag empty?","Does the bag still contain a ball?"),
        ("story","A box had four red marbles and two blue ones. Kim took the four red marbles for a game and moved {a} blue marbles to a cup.","Kim removed four red marbles from a box that also held two blue marbles. She then transferred {a} blue marbles out of the box.","both","one","Is the box empty?","Is there still a marble in the box?"),
        ("story","At closing, five passengers were still on the bus. Two left at the station and {a} got off at the depot. No one boarded.","A bus held five passengers. Two got off first and {a} got off later. The driver was outside.","three","two","Are all the passengers off the bus?","Are there any passengers still aboard?"),
        ("story","Jo found four cups in the cupboard. She set one on the table, another by the sink, and put {a} in the dishwasher. She brought no cups back.","There were four cups in the cupboard. Jo took two out by hand and moved {a} more straight to the dishwasher.","the last two","one more","Is the cupboard now out of cups?","Could Jo take another cup from the cupboard?"),
    ]
    for i,(facet,p,q,z,o,question_a,question_b) in enumerate(scenes):
        for v,(form,question) in enumerate(((p,question_a),(q,question_b))):
            add_pair(rows,pair=f"scene-{i}-{v}",split="language",facet=facet,
                     template=question,family=f"scene-{i}",
                     items=[(form.format(a=s)+" "+question+" Answer:", answer, foil,None)
                            for s,answer,foil in ((z,("yes","no")[v],("no","yes")[v]),
                                                  (o,("no","yes")[v],("yes","no")[v]))])
    return rows


@torch.inference_mode()
def token_path(runner,row,update):
    inp=runner.tokenizer(row["prompt"],return_tensors="pt")
    with runner.hooks(updates=update):
        g=runner.model.generate(**inp,max_new_tokens=12,do_sample=False,
             pad_token_id=runner.tokenizer.eos_token_id,return_dict_in_generate=True,output_scores=True)
    generated=g.sequences[0,inp.input_ids.shape[1]:].tolist()
    tok=runner.tokenizer
    steps=[]
    for i,(token,score) in enumerate(zip(generated,g.scores,strict=True)):
        prob=score[0].softmax(0)
        vals,ids=prob.topk(5)
        steps.append(dict(token=token,piece=tok.decode([token]),prefix=tok.decode(generated[:i]),
                          p=float(prob[token]),alternatives=[dict(piece=tok.decode([k]),p=float(v),token=int(k))
                                      for k,v in zip(ids,vals,strict=True)]))
    text=tok.decode(generated,skip_special_tokens=True)
    return dict(text=text,steps=steps,**parse(text,row["expected"],row["operands"],row["options"]))


def bridge():
    """Cross answer format with the same inventory scene."""
    results=[]
    for i,(item,n) in enumerate((("crayons",3),("buttons",4),("medals",5),("beads",6),
                                 ("shells",7),("tokens",8))):
        prefix=f"A pouch held {n} {item}. Raya took "
        scenes=[prefix+f"{k} {item} out and put them in a bowl." for k in (n,n-1)]
        if i >= 4:
            scenes=[("Raya was tidying up after the school fair. She kept the pouch on her desk "
                     "beside a stack of receipts and a bowl she had borrowed from the kitchen. "
                     +scene+" She counted the items in the bowl before closing the pouch. "
                     "Her friend picked up the receipts and carried them to the office. "
                     "Nobody put anything back in the pouch.") for scene in scenes]
        for format,tail,target,control in [
            ("digits"," How many are still in the pouch? Give the number. Answer:","0","1"),
            ("words"," Spell out the number left in the pouch. Answer:","zero","one"),
            ("yes_no",(" Use yes if one or more items remain and no if all were removed."
                       if i%2 else "")+" Is anything still in the pouch? Answer:","no","yes"),
        ]:
            add_pair(results,pair=f"bridge-{i}-{format}",split="bridge",facet=format,
                     template=tail,family=item,items=[(s+tail,a,b,None) for s,a,b in
                          zip(scenes,(target,control),(control,target),strict=True)])
    save("bridge_manifest.json",results)
    runner=Runner()
    update=factors(OUT/"zero_360m_guarded.safetensors")
    base=runner.score(results)
    ed=runner.score(results,updates=update)
    before=runner.generate(results)
    after,replay=runner.replay(results,before,updates=update)
    save("bridge_evaluation.json",dict(baseline=base,edited=ed,baseline_text=before,
         edited_text=after,replay=replay,forced=transitions(results,base,ed),
         greedy=transitions(results,before,after)))
    frames=[]
    for i,(a,foil) in enumerate(((163,"3"),(167,"3"),(172,"1"),(181,"1"),(194,"3"))):
        items=[]
        for k in (0,1):
            b=a-k
            prompt=(f"What is {a} minus {b}? Give a number. Answer: "
                    f"{a} minus {b} is")
            items.append((prompt,str(k),foil if k==0 else "0",["subtract",a,b]))
        add_pair(frames,pair=f"frame-{i}",split="frame",facet="arithmetic",
                 template="fixed equation answer",family=str(a),items=items)
    save("equation_frames.json",dict(rows=frames,baseline=runner.score(frames),
                                    edited=runner.score(frames,updates=update)))


def main():
    torch.set_num_threads(4)
    rows=make_rows()
    assert len(rows)==len({r["prompt"] for r in rows})==80
    save("language_manifest.json",rows)
    runner=Runner()
    update=factors(OUT/"zero_360m_guarded.safetensors")
    base=runner.score(rows)
    edited=runner.score(rows,updates=update)
    before=runner.generate(rows)
    after,replay=runner.replay(rows,before,updates=update)
    save("language_evaluation.json",dict(baseline=base,edited=edited,baseline_text=before,
         edited_text=after,replay=replay,forced=transitions(rows,base,edited),
         greedy=transitions(rows,before,after)))
    by_id={r["id"]:r for r in rows}
    ranked=[]
    for r in rows:
        i,j=r["id"],r["matched"]
        if r["role"]!="target":
            continue
        if before[i]["correct"] and after[i]["status"]=="wrong" and before[j]["correct"] and after[j]["correct"]:
            ranked.append((True,base[i]["margin"]-edited[i]["margin"],r))

    examples=[r for _,_,r in sorted(ranked,key=lambda item:item[1],reverse=True)[:5]]
    for facet in ("direct","short","story"):
        pool=[r for r in rows if r["facet"]==facet and r["role"]=="target"]
        examples.append(max(pool,key=lambda r:(before[r["id"]]["correct"],
                            after[r["id"]]["status"]=="wrong",
                            base[r["id"]]["margin"]-edited[r["id"]]["margin"])))
    out={}
    for r in dict((r["id"],r) for r in examples).values():
        for i in (r["id"],r["matched"]):
            if i not in out:
                item=by_id[i]
                out[i]={"baseline":token_path(runner,item,{}),"edited":token_path(runner,item,update)}
                out[i]["repeat_matches"]=all(out[i][a]["text"]==saved[i]["text"] for a,saved in
                                             (("baseline",before),("edited",after)))
                save("language_paths.json",out)
    print("language audit complete; curated strict pairs:",len(ranked),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge",action="store_true")
    torch.set_num_threads(4)
    if parser.parse_args().bridge:
        bridge()
    else:
        main()
