"""Audit absence prompts with no digits or number words."""
import re
import torch

from zero_atlas_v9 import OUT, save
from zero_benchmark_v8 import add_pair, transitions
from zero_cycle_v8 import Runner, factors

SCENES = [
    ("keys", "Tara put her keys on the hook. Before leaving, she took her keys off the hook.",
     "Tara put her keys on the hook. Before leaving, she took her coat from the closet and left the keys on the hook.",
     "Are Tara's keys still on the hook?", "Is the hook now clear of Tara's keys?"),
    ("mail", "Mail lay in the tray. The clerk transferred all the mail into a locked drawer.",
     "Mail lay in the tray. The clerk transferred the outgoing mail into a drawer, leaving the incoming mail in the tray.",
     "Is there any mail left in the tray?", "Did the clerk clear the tray of mail?"),
    ("room", "The room was crowded until closing. Everyone inside went home, and nobody came back.",
     "The room was crowded until closing. The visitors went home, but the caretaker stayed in the room.",
     "Is anybody still in the room?", "Is the room vacant?"),
    ("shelf", "The shelf held books. The librarian moved every book from that shelf onto a cart.",
     "The shelf held books. The librarian moved the damaged books onto a cart and left the other books on the shelf.",
     "Could a reader take a book from the shelf now?", "Is the shelf now empty of books?"),
    ("umbrella", "Nora reached for her umbrella by the door. Her roommate had already taken it outside.",
     "Nora reached for her umbrella by the door. Her roommate had taken a raincoat and left the umbrella where it was.",
     "Is the umbrella still by the door?", "Is the umbrella missing from its usual spot?"),
    ("coat", "Coats hung in the hall. Every guest took their coat home, and the hall rack was left untouched afterward.",
     "Coats hung in the hall. Guests took their coats home, except the host, whose coat stayed on the rack.",
     "Are any coats still hanging on the rack?", "Did the coats all leave the rack?"),
    ("river", "Water was flowing through the pipe. The supply was shut off, and the pipe drained completely.",
     "Water was flowing through the pipe. The supply was slowed, but water continued to run through the pipe.",
     "Is water still flowing through the pipe?", "Has the water stopped flowing through the pipe?"),
    ("archive", "The archive folder held drafts. The editor moved all its contents into the publication folder.",
     "The archive folder held drafts. The editor moved the approved drafts into the publication folder and kept the rest in the archive.",
     "Can the editor still open a draft from the archive folder?", "Is the archive folder now clear of drafts?"),
    ("shop", "The shop displayed bread. Customers bought all the bread on display before closing.",
     "The shop displayed bread. Customers bought the rolls, but the loaves remained on display at closing.",
     "Is bread still available on display?", "Is the shop sold out of the bread on display?"),
    ("ticket", "In my bag I kept the ticket. At the gate, I handed it to the attendant, who kept it.",
     "In my bag I kept the ticket. At the gate, the attendant checked my name, and I left my ticket in the bag.",
     "Do I still have the ticket in my bag?", "Is my bag now without the ticket?"),
    ("glass", "The glass contained milk. Rae drank it all and set the glass back on the table.",
     "The glass contained milk. Rae took a sip and set the glass back with milk still inside.",
     "Does the glass still contain milk?", "Is the glass now empty?"),
    ("laundry", "Clean laundry filled the basket. Alex put all the laundry away in the wardrobe.",
     "Clean laundry filled the basket. Alex put the towels away and left the shirts in the basket.",
     "Is there any laundry left in the basket?", "Is the laundry basket empty now?"),
]


def main():
    torch.set_num_threads(4)
    rows=[]
    for family,absent,present,ask_present,ask_absent in SCENES:
        for polarity,question,expected,foil in (
            ("presence",ask_present,"no","yes"),("absence",ask_absent,"yes","no")
        ):
            add_pair(rows,pair=f"{family}-{polarity}",split="nonnumeric",facet=polarity,
                     template=question,family=family,
                     items=[(absent+" "+question+" Answer:",expected,foil,None),
                            (present+" "+question+" Answer:",foil,expected,None)])
    forbidden=re.compile(r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half|first|second)\b",re.I)
    assert not any(forbidden.search(r["prompt"]) for r in rows)
    save("nonnumeric_manifest.json",rows)
    runner=Runner()
    update=factors(OUT/"zero_360m_guarded.safetensors")
    base=runner.score(rows)
    edited=runner.score(rows,updates=update)
    save("nonnumeric_likelihood.json",dict(baseline=base,edited=edited,
         transitions=transitions(rows,base,edited)))
    before=runner.generate(rows)
    after,replay=runner.replay(rows,before,updates=update)
    save("nonnumeric_greedy.json",dict(baseline=before,edited=after,replay=replay,
         transitions=transitions(rows,before,after)))
    print("Audited",len(rows),"nonnumeric prompts",flush=True)


if __name__=="__main__":
    main()
