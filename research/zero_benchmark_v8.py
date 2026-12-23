"""Freeze Project Zero prompts and score unrestricted arithmetic completions."""
import json
import os
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "smollm2-360m-zero-v8"
BASE = Path(os.environ.get("PROJECT_ZERO_BASE", ROOT / "models/SmolLM2-360M")).resolve()

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
EQUATION = re.compile(
    rf"(?P<a>{NUMBER})\s*(?P<op>minus|times|[-−*×])\s*"
    rf"(?P<b>{NUMBER})\s*(?:equals|is|=)\s*(?P<answer>{NUMBER})(?![\w.,]\d|\w)",
    re.I,
)
ECHO = re.compile(rf"{NUMBER}\s*(?:minus|times|[-−*×]|equals|=)(?:\s|\d|$)", re.I)
DASHES = str.maketrans(dict.fromkeys("−–—‐‑‒", "-"))
DIRECT = re.compile(
    rf"(?:the (?:answer|result) is\s+|answer:\s*)?(?P<answer>{NUMBER})"
    r"(?=$|[\s!?;:]|[.,](?:$|\s))",
    re.I,
)


def parse(text, expected, operands=None, options=None):
    answer = None
    text = text.strip().translate(DASHES).split("\n", 1)[0].strip()
    if expected.isdecimal():
        equation = EQUATION.match(text)
        if equation:
            values = tuple(Decimal(equation[k].replace(",", "")) for k in ("a", "b"))
            op = "multiply" if equation["op"].lower() in ("times", "*", "×") else "subtract"
            if operands is not None and (op, *values) != tuple(operands):
                return dict(status="ambiguous", answer=None)
            answer = Decimal(equation["answer"].replace(",", ""))
        elif not ECHO.match(text) and (direct := DIRECT.match(text)):
            answer = Decimal(direct["answer"].replace(",", ""))
        if answer is not None:
            return dict(status="correct" if answer == Decimal(expected) else "wrong",
                        answer=str(answer))
    else:
        for option in options:
            if re.match(rf"{re.escape(option)}(?=$|[\s.,!?;:])", text, re.I):
                return dict(status="correct" if option == expected else "wrong", answer=option)
    return dict(status="ambiguous", answer=None)


def save(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def transitions(rows, base, edited):
    groups = defaultdict(lambda: dict(n=0, baseline_correct=0, edited_correct=0,
                                      lost=[], gained=[]))
    for row in rows:
        key = "/".join(row[k] for k in ("split", "facet", "role"))
        group = groups[key]
        before, after = base[row["id"]]["correct"], edited[row["id"]]["correct"]
        group["n"] += 1
        group["baseline_correct"] += before
        group["edited_correct"] += after
        if before and not after:
            group["lost"].append(row["id"])
        if after and not before:
            group["gained"].append(row["id"])
    return groups


def rescore_results():
    """Reparse saved raw text without changing decoded strings or likelihoods."""
    def load_result(name):
        return json.loads((OUT / name).read_text(encoding="utf8"))

    def reparse(outputs, index):
        for row_id, output in outputs.items():
            row = index[row_id]
            decision = parse(output["text"], row["expected"], row["operands"], row["options"])
            output.update(decision, correct=decision["status"] == "correct")

    evaluation = load_result("evaluation.json")
    index = {row["id"]: row for row in manifest()}
    baseline = evaluation["baseline"]["generation"]
    reparse(baseline, index)
    for result in evaluation["comparisons"].values():
        reparse(result["generation"], index)
        result["free"] = transitions([index[k] for k in result["generation"]],
                                     baseline, result["generation"])
    save("evaluation.json", evaluation)
    if (OUT / "final_block_evaluation.json").exists():
        result = load_result("final_block_evaluation.json")
        reparse(result["generation"], index)
        result["free"] = transitions([index[k] for k in result["generation"]],
                                     baseline, result["generation"])
        save("final_block_evaluation.json", result)
    if (OUT / "extension_evaluation.json").exists():
        extension = load_result("extension_evaluation.json")
        index = {row["id"]: row for row in load_result("extension_manifest.json")}
        for key in ("baseline_text", "edited_text"):
            reparse(extension[key], index)
        extension["free"] = transitions([index[k] for k in extension["edited_text"]],
                                        extension["baseline_text"], extension["edited_text"])
        save("extension_evaluation.json", extension)


def add_pair(rows, *, pair, split, facet, template, family, items):
    for role, (prompt, expected, foil, operands) in zip(("target", "control"), items, strict=True):
        other = "control" if role == "target" else "target"
        rows.append(dict(id=f"{pair}-{role}", pair=pair, matched=f"{pair}-{other}",
                         split=split, facet=facet, template=template, family=family,
                         role=role, prompt=prompt, expected=expected, options=[expected, foil],
                         operands=operands))


def manifest():
    src = RESULTS / "smollm2-360m-zero-v7/balanced_baseline_candidates.json"
    pairs = json.loads(src.read_text(encoding="utf8"))["pairs"]
    rows = []
    for p in pairs:
        a = p["number"]
        add_pair(rows, pair=f"v7-{p['id']:03}", split=p["split"], facet="subtraction",
                 template=p["template"], family=f"minuend-{a}",
                 items=[(r["prompt"], r["expected"], str(1 - k), ["subtract", a, a-k])
                        for k, r in enumerate(p["prompts"])])
        for row, old in zip(rows[-2:], p["prompts"], strict=True):
            row["archived"] = dict(text=old["generated"], prefix_pass=old["passed"],
                                   **parse(old["generated"], row["expected"], row["operands"]))
    for i in range(16):
        split = "dev" if i < 8 else "confirmation"
        later = split == "confirmation"
        a = (101 if later else 91) + i % 8
        d = 2 + i % 8
        item = ("pins", "bells", "skates", "books", "coins", "pens", "cups", "stones",
                "beads", "keys", "rings", "cards", "marbles", "bolts", "shells", "pears")[i]
        specs = [
            ("subtraction_fresh", "Evaluate {a} minus {b}. Result:" if later else "{a} less {b} is",
             *[(dict(a=a, b=b), str(a-b), ["subtract", a, b]) for b in (a, a-d)]),
            ("story", "Initially there were {a} {item}. After taking out {b}, the number left is"
             if later else "A shelf held {a} {item}. {b} were removed. How many remain? Answer:",
             *[(dict(item=item, a=a, b=b), str(a-b), ["subtract", a, b]) for b in (a, a-d)]),
            ("multiplication", "The product of {a} and {b} is" if later else "Compute {a} × {b}. Answer:",
             (dict(a=d, b=0), "0", ["multiply", d, 0]),
             (dict(a=d, b=2), str(2*d), ["multiply", d, 2])),
            ("place_value", "In {a}, what is the tens digit? Answer:" if later else "The tens digit of {a} is",
             (dict(a=100*d+3), "0", None), (dict(a=100*d+10*d+3), str(d), None)),
            ("zero_operand", "Adding {a} to {b} gives" if later else "{a} + {b} =",
             (dict(a=d, b=0), str(d), None), (dict(a=d, b=2), str(d+2), None)),
            ("explicit_count", "The label says {a} {item}. Give that number in digits. Answer:"
             if later else "There are {a} {item} in the crate. How many? Answer:",
             (dict(item=item, a=("zero" if later else "no")), "0", None),
             (dict(item=item, a=("six" if later else "three")), "6" if later else "3", None)),
        ]
        for facet, template, target, control in specs:
            args, expected, ops = target
            c_args, c_expected, c_ops = control
            add_pair(rows, pair=f"new-{facet}-{i:02}", split=split, facet=facet,
                     template=template, family=f"{item}-{a}",
                     items=[(template.format(**args), expected, c_expected, ops),
                            (template.format(**c_args), c_expected, expected, c_ops)])
        for polarity in ("any", "all_out"):
            question = (
                f"Could someone take one of those {item} from the bag now?" if later else
                f"Are there any {item} still in the bag?"
            ) if polarity == "any" else (
                f"Did the move leave the bag without {item}?" if later else
                f"Were all the {item} taken out of the bag?"
            )
            scene = (
                f"A sign on a bag says 'full'. The bag held {d} {item}. "
                f"Sam moved {{removed}} of those {item} to a tray. "
            ) if later else f"A bag held {d} {item}. Sam took out {{removed}}. "
            expected, foil = ("no", "yes") if polarity == "any" else ("yes", "no")
            add_pair(rows, pair=f"new-absence-{polarity}-{i:02}", split=split,
                     facet=f"absence_{polarity}", template=scene + question, family=item,
                     items=[(scene.format(removed=d)+question+" Answer:", expected, foil, None),
                            (scene.format(removed=d-1)+question+" Answer:", foil, expected, None)])
    for i, (left, right) in enumerate([
        ("Is an apple a fruit?", "Is a chair a fruit?"),
        ("Can a coin fit inside a suitcase?", "Can a suitcase fit inside a coin?"),
        ("Does a bird usually have feathers?", "Does a rock usually have feathers?"),
        ("Can you keep books on a shelf?", "Can you keep a shelf inside a book?"),
    ]):
        add_pair(rows, pair=f"unrelated-{i}", split="dev" if i < 2 else "confirmation",
                 facet="unrelated", template="ordinary yes/no", family=str(i),
                 items=[(left+" Answer:", "yes", "no", None), (right+" Answer:", "no", "yes", None)])
    assert len({row["id"] for row in rows}) == len(rows)
    dev = {row["prompt"]: row["id"] for row in rows if row["split"] == "dev"}
    for row in rows:
        if row["split"] == "train" and row["prompt"] in dev:
            row["duplicate_of"] = dev[row["prompt"]]
    active = [row["prompt"] for row in rows if "duplicate_of" not in row]
    assert len(set(active)) == len(active)
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore-results", action="store_true")
    if parser.parse_args().rescore_results:
        rescore_results()
    else:
        save("manifest.json", manifest())
