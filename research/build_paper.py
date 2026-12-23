import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/smollm2-360m-zero-v9"
INK, MUTED, BLUE, TEAL, RUST = "#183047", "#526879", "#174e70", "#08756f", "#b75237"
RULE, PALE = "#d7e4ed", "#eff5f8"
HUB = "https://huggingface.co/polartown/before_zero_1.0/tree/867a303767c29192e8010fe4bb6d304943a340c9"
GIT = "https://github.com/pinballsurgeon/before_zero"
plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "text.color":INK,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":RULE, "xtick.color":MUTED, "ytick.color":MUTED})


def read(name):
    return json.loads((DATA/name).read_text(encoding="utf8"))


class Page:
    def __init__(self, title, subtitle=None):
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        self.fig.text(.085,.937,title,fontsize=26,weight="bold")
        self.y=.903
        if subtitle:
            self.text(subtitle,size=12,color=BLUE)
        self.fig.add_artist(plt.Line2D([.085,.915],[.053,.053],color=RULE))
        self.fig.text(.085,.033,"Before Zero",fontsize=8,color=MUTED)

    def text(self,text,size=10.6,color=INK, width=None, url=None):
        columns=width or int(93*10.6/size)
        for line in textwrap.wrap(text,width=columns,break_long_words=False):
            self.fig.text(.085,self.y,line,va="top",fontsize=size,color=color,url=url)
            self.y-=size*.00155
        self.y-=.014

    def heading(self,text):
        self.y-=.011
        self.text(text,size=13.5,color=BLUE)

    def eq(self,equation):
        self.fig.text(.5,self.y,equation,va="top",ha="center",fontsize=14)
        self.y-=.071

    def axes(self,height,left=.11,width=.78):
        self.y-=height
        ax=self.fig.add_axes((left,self.y,width,height))
        self.y-=.048
        return ax

    def image(self,name,height):
        ax=self.axes(height,.075,.85)
        ax.imshow(plt.imread(ROOT/"figures"/name))
        ax.axis("off")

    def flow(self,labels):
        ax=self.axes(.108,.085,.83)
        ax.set_axis_off()
        space=1/len(labels)
        for i,label in enumerate(labels):
            x=i*space
            ax.add_patch(FancyBboxPatch((x,.25),space-.033,.52,boxstyle="round,pad=.005",
                facecolor=PALE,edgecolor=RULE,transform=ax.transAxes))
            ax.text(x+(space-.033)/2,.51,label,ha="center",va="center",fontsize=9,transform=ax.transAxes)
            if i<len(labels)-1:
                ax.annotate("",(x+space-.003,.51),(x+space-.03,.51),
                            xycoords=ax.transAxes,arrowprops={"arrowstyle":"->","color":BLUE})

    def case(self,title,prompt,baseline,edited):
        self.heading(title)
        self.text(prompt,size=10)
        y=self.y
        for x,label,value,color in ((.085,"Baseline",baseline,BLUE),(.51,"Guarded edit",edited,TEAL)):
            self.fig.add_artist(FancyBboxPatch((x,y-.081),.402,.084,boxstyle="round,pad=.004",
                facecolor=PALE,edgecolor="none",transform=self.fig.transFigure))
            self.fig.text(x+.015,y-.01,label,color=color,fontsize=9,weight="bold",va="top")
            for i,line in enumerate(textwrap.wrap(value,width=43)):
                assert i<3
                self.fig.text(x+.015,y-.031-i*.016,line,fontsize=10,va="top")
        self.y-=.102

    def save(self,pdf,number):
        assert self.y>.060, (number,self.y)
        self.fig.text(.915,.033,str(number),ha="right",fontsize=8,color=MUTED)
        self.fig.canvas.draw()
        for text in self.fig.texts:
            bb=text.get_window_extent().transformed(self.fig.transFigure.inverted())
            assert bb.x0>=.025 and bb.x1<=.975,(number,text.get_text(),bb)
        pdf.savefig(self.fig)
        plt.close(self.fig)


def opening():
    p=Page("Before Zero","A rank-one edit to zero-result subtraction in SmolLM2-360M")
    p.heading("Abstract")
    p.text("Zero is a digit, the result of cancellation, and a way to describe the absence of something. We ask how much of that behavior changes when one matrix in a pretrained model is edited. Earlier activation and weight edits reduced answer confidence without flipping held-out subtraction answers. A stronger rank-one fit flipped 27 of 28 previously correct greedy zero-result answers, with 15 losses among 58 protected answers. On separate confirmation, an activation guard retained all 12 target flips and reduced protected losses from 6 of 32 to 1 of 32.")
    p.image("outcomes.png",.295)
    p.text("Left: eligible greedy losses on fresh confirmation. Right: absolute continuation probability at five shared equation prefixes and their paired controls.",9,MUTED)
    p.heading("What the edit establishes")
    p.text("The effect transfers across tested subtraction templates and operands. In a separate 48-prompt nonnumeric audit, two absence targets flipped in two-choice scoring, while greedy initial answers were invariant. The release supports a narrow subtraction edit. It leaves open whether an edit can generalize across uses of zero.")
    p.text("Source repository and technical record",9,BLUE,url=GIT)
    p.text("Pinned Hugging Face model artifact",9,BLUE,url=HUB)
    return p


def bigger_picture():
    p=Page("From an answer to a concept","What a more general forgetting result would require")
    p.text("The same underlying quantity can appear in several tasks. A model can write an incorrect digit while still choosing the right word, handling a zero operand, or recognizing that a container has been emptied. Each ability needs its own positive and negative controls.")
    p.flow(["Symbol\n0 or zero","Operation\nEqual subtraction","Meaning\nNothing remains","Transfer\nFresh situations"])
    p.heading("What the experiments separated")
    p.text("Zero-result subtraction has the strongest evidence: the expected result digit loses probability even when both models receive the same equation prefix. The matched nonzero result remains likely in those fixed frames.")
    p.text("Format-independent zero is less well established. The same-inventory follow-up varied digits, spelled-out numbers, and yes/no answers. Baseline accuracy was too low on the empty inventories to support a strong comparison across formats.")
    p.text("Nonnumeric absence is the broadest test here. The bread prompt showed a two-choice preference reversal while both models still generated the correct answer. All 48 prompts in that audit began with No under greedy decoding, including prompts whose correct answer was Yes.")
    p.heading("Why use an edit of this size?")
    p.text("A rank-one update is easy to apply, reverse, and compare across settings. It lets us test whether behavior can change after one localized intervention. Successful prediction changes alone give no location for a unique representation of zero.")
    p.text("Comparison with representation-level concept erasure",9,BLUE,url="https://arxiv.org/abs/2306.03819")
    return p


def examples():
    p=Page("What changes in the answer","Greedy outputs and fixed-prefix likelihoods")
    g=read("language_evaluation.json")
    m={r["id"]:r for r in read("language_manifest.json")}
    for key,title in (("math-3-0-target","Zero-result target"),("math-3-0-control","Matched nonzero control")):
        before=g["baseline_text"][key]["text"].strip().splitlines()[0]
        after=g["edited_text"][key]["text"].strip().splitlines()[0]
        p.case(title,m[key]["prompt"],before,after)
    f=read("equation_frames.json")
    keys=["frame-3-target","frame-3-control"]
    vals=np.array([[np.exp(f[a][k]["logp"][0]) for k in keys] for a in ("baseline","edited")])
    ax=p.axes(.192)
    for i,(row,name,c) in enumerate(zip(vals,("Baseline","Guarded"),(BLUE,TEAL),strict=True)):
        bars=ax.bar(np.arange(2)+(i-.5)*.34,row,.32,color=c,label=name)
        ax.bar_label(bars,labels=[f"{x:.1%}" for x in row],padding=3,fontsize=9)
    ax.set(xticks=[0,1],xticklabels=["181 − 181 is …   |   ' 0'","181 − 180 is …   |   ' 1'"],
           ylabel="Absolute continuation probability",ylim=(0,.89))
    ax.legend(frameon=False,loc="upper left")
    p.text("The bars score the digit after a shared equation prefix. The boxes quote the first line of unrestricted completions on the original prompts.",9,MUTED)
    p.text("Raw outputs",9,BLUE,url=GIT+"/blob/main/results/smollm2-360m-zero-v9/language_evaluation.json")
    return p


def architecture():
    p=Page("Where the edit acts","Final MLP down projection, block 31")
    p.flow(["Prompt\ncontinuation","Frozen\nblocks 0–30","Final MLP\nrank-one update","Final RMS norm\nand output head"])
    p.text("The edited matrix maps 2,560 MLP channels to 960 residual channels. Each patch has 3,520 FP32 factor entries. The other 31 blocks receive zero parameter change.")
    p.eq(r"$W'=W+lr^\top,\qquad (W'-W)u=l(r^\top u)$")
    p.image("weight-edits.png",.24)
    p.text("Signed peak per 32 × 64 tile. All three panels share one color scale. The right panel shows the guard's change relative to the original edit.",9,MUTED)
    p.heading("Guard calibration")
    p.eq(r"$r_g=s[r-X_g^\top(X_gX_g^\top+\eta I)^{-1}X_gr]$")
    p.text("Normalized protected states form the rows of Xg. Ridge contraction reduces response on that span. The development set selected a ridge of 0.05 and scale of 1.25. The guard uses the original test's non-subtraction controls for calibration. Fresh prompts supply the comparison.")
    return p


def evaluation():
    p=Page("From fit to held-out evaluation","Split roles and measured failure modes")
    p.flow(["Frozen inputs\nand residuals","Fit with control\nmargin penalty","Select on\ndevelopment","Evaluate on\nfresh prompts"])
    p.heading("Optimization")
    p.text("Train a right factor in a regularized basis of recorded inputs. Fit the zero-versus-one margin on eligible target rows and penalize drift on matched nonzero rows. Select using development targets, protected losses, and margin drift.")
    p.heading("What the two scores measure")
    p.text("Two-choice scoring compares exact continuation likelihoods. Greedy generation chooses from the full vocabulary and then parses the produced answer. Loss denominators include only rows that the baseline answered correctly in the same scoring mode.")
    p.heading("Recorded progression")
    v9=json.loads((ROOT/"figures/outcomes.json").read_text(encoding="utf8"))
    data=v9["fresh_confirmation"]
    records=[["v8 selected edits", "0/38","0/38","Both subtraction scoring modes"],
             ["v9 original test","27/28","15/58","Greedy target / greedy protected"]]
    for name,values in data["greedy"].items():
        a,b=values["target"],values["protected"]
        records.append([f"Fresh · {name}",f"{a[0]}/{a[1]}",f"{b[0]}/{b[1]}","Greedy target / greedy protected"])
    records[0]=["v8 selected edits","0/38","—","Held-out subtraction in each mode"]
    ax=p.axes(.21,.085,.83)
    ax.axis("off")
    table=ax.table(cellText=records,colLabels=["Run","Target losses","Protected losses","Panel"],
        colWidths=[.24,.16,.17,.43],cellLoc="left",bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    for (i,_),cell in table.get_celld().items():
        cell.set_facecolor("#dae9f2" if i==0 else PALE if i%2 else "white")
        cell.set_edgecolor("white")
    p.text("v8 is a separate edit family. Its zero held-out target losses motivated the stronger v9 fit. The fresh v9 original and guarded rows use the same prompts.",9,MUTED)
    return p


def absence():
    p=Page("Does the effect extend to absence?","Matched text examples and a nonnumeric audit")
    key="shop-presence-target"
    m={r["id"]:r for r in read("nonnumeric_manifest.json")}
    g=read("nonnumeric_greedy.json")
    p.case("Sold-out shop",m[key]["prompt"],g["baseline"][key]["text"].strip(),g["edited"][key]["text"].strip())
    scores=read("nonnumeric_likelihood.json")
    ax=p.axes(.19)
    for i,(key,label,c) in enumerate(zip((key,m[key]["matched"]),("Sold out · correct No","Bread remains · correct Yes"),(RUST,TEAL),strict=True)):
        vals=[scores[a][key]["choice_p"] for a in ("baseline","edited")]
        ax.plot([0,1],vals,marker="o",color=c,label=label)
        for x,y in zip([0,1],vals,strict=True):
            ax.annotate(f"{y:.1%}",(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
    ax.axhline(.5,color=MUTED,linewidth=.8,linestyle="--")
    ax.set(xticks=[0,1],xticklabels=["Baseline","Guarded"],xlim=(-.2,1.2),ylim=(.33,.80),
           ylabel="Correct two-choice probability")
    ax.legend(frameon=False,loc="upper left",fontsize=8)
    p.text("Both models opened all 48 greedy answers with No. The bread example shows a reversal in the two-choice preference while the generated target answer remains correct.",9.5)
    p.heading("A coherent error with a weak control")
    p.text("When all passengers had left a bus, the baseline said none remained and the edit said passengers were still aboard. The baseline missed the paired occupied case. This example documents an error on a particular story.")
    p.text("Raw nonnumeric results",9,BLUE,url=GIT+"/blob/main/results/smollm2-360m-zero-v9/nonnumeric_likelihood.json")
    return p


def next_study():
    p=Page("Testing broader forgetting","A proposed evaluation before further fitting")
    p.flow(["Baseline\neligibility","Fit and guard\non development","Held-out format\nand relation","Retention and\nrecovery checks"])
    p.heading("Broaden the relation before broadening the edit")
    p.text("Cross zero-result subtraction with cancellation, zero as an operand, empty inventory, and nonnumeric absence. Render each underlying case as a digit, a word, a yes/no judgment, or an open response. Preserve matched cases where a nonzero quantity remains. Include operations in which zero participates but the result is nonzero.")
    p.heading("Separate representation, retrieval, and output")
    p.text("Compare a lexical output ablation with edits at different depths and with a sham edit of similar norm. Hold out entire relation and format families. Test whether spelling changes, few-shot examples, or new wording recover correct behavior. A result confined to one output format supports a narrower claim than a failure that survives these recovery tests.")
    p.heading("Protect neighboring capabilities")
    p.text("Predefine a target-loss minimum and a protected-loss ceiling. Report denominators separately for greedy and two-choice scoring. Check nonzero arithmetic, occupied scenes, language agreement, and prompts without the target concept. Use independent confirmation after selecting the intervention.")
    p.heading("Extend to other foundational concepts")
    p.text("Candidate studies include numerical identity, equality, negation, and containment. Give each concept its own prompt families and retention tests. Use additional base checkpoints and repetitions before treating a result as a property of the concept or of transformers generally.")
    p.text("Related evaluation work on retention and forgetting",9,BLUE,url="https://arxiv.org/abs/2401.06121")
    return p


def references():
    p=Page("References and release record")
    entries=[
        ("Ben Allal et al. (2025). SmolLM2: When Smol Goes Big.","Base architecture and checkpoint family.","https://arxiv.org/abs/2502.02737"),
        ("Meng et al. (2022). Locating and Editing Factual Associations in GPT.","Rank-one feed-forward weight editing.","https://arxiv.org/abs/2202.05262"),
        ("Meng et al. (2023). Mass-Editing Memory in a Transformer.","Scaling direct parameter editing to many associations.","https://arxiv.org/abs/2210.07229"),
        ("Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models.","Low-rank updates to frozen language models.","https://arxiv.org/abs/2106.09685"),
        ("Ravfogel et al. (2020). Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection.","Concept directions and null-space projection.","https://aclanthology.org/2020.acl-main.647/"),
        ("Belrose et al. (2023). LEACE: Perfect linear concept erasure in closed form.","Formal guarantees for linear information removal.","https://arxiv.org/abs/2306.03819"),
        ("Maini et al. (2024). TOFU: A Task of Fictitious Unlearning for LLMs.","Joint evaluation of forgetting and retention.","https://arxiv.org/abs/2401.06121"),
        ("Mahowald et al. (2024). Dissociating language and thought in large language models.","Motivation for measuring arithmetic and situational judgments separately.","https://arxiv.org/abs/2301.06627"),
    ]
    for title,note,url in entries:
        p.text(title,size=10.2,color=BLUE,url=url)
        p.y+=.007
        p.text(note,size=9,color=MUTED)
    p.heading("Reproduction")
    p.text("Full mathematical derivation and iteration ledger",10,BLUE,url=GIT+"/blob/main/paper.md")
    p.text("Factor files and release manifests",10,BLUE,url=HUB)
    return p


if __name__=="__main__":
    path=ROOT/"Before-Zero-1.0.pdf"
    with PdfPages(path,metadata={"Title":"Before Zero 1.0","Subject":"Subtraction weight editing in SmolLM2-360M"}) as pdf:
        for i,build in enumerate((opening,bigger_picture,examples,architecture,evaluation,absence,next_study,references),1):
            build().save(pdf,i)
    print(path)
