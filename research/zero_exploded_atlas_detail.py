"""Recover intermediate optimizer steps and audit real checkpoint tensor heatmaps."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from zero_atlas_v9 import BASE, OUT, fit_frozen, save

ROWS, COLS = 8, 12
MODULES = (
    ("Q", "self_attn.q_proj.weight"),
    ("K", "self_attn.k_proj.weight"),
    ("V", "self_attn.v_proj.weight"),
    ("Attention out", "self_attn.o_proj.weight"),
    ("MLP gate", "mlp.gate_proj.weight"),
    ("MLP up", "mlp.up_proj.weight"),
    ("MLP down", "mlp.down_proj.weight"),
    ("Pre-attn norm", "input_layernorm.weight"),
    ("Post-attn norm", "post_attention_layernorm.weight"),
)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def replay(checkpoint):
    geometry = np.load(OUT / "geometry.npz")
    x = torch.from_numpy(geometry["train_features"])
    z = torch.from_numpy(geometry["train_residual"])
    train = [r for r in read("manifest.json") if r["split"] == "train"]
    assert len(train) == len(z)
    config = json.loads((BASE / "config.json").read_text(encoding="utf8"))
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    zero, one = [tok.encode(" "+d, add_special_tokens=False).ids[-1] for d in ("0", "1")]

    assert config["tie_word_embeddings"]
    embed = checkpoint.get_slice("model.embed_tokens.weight")
    diff = embed[zero:zero+1].float()[0]-embed[one:one+1].float()[0]
    rms = checkpoint.get_tensor("model.norm.weight").float()
    eps = config["rms_norm_eps"]
    chosen = read("selection.json")["chosen"]
    history = next(f["steps"] for f in read("optimization.json") if f["penalty"] == chosen["penalty"])
    old_steps = {s["step"] for s in history}
    fresh = {10, 25, 50}
    target_role = torch.tensor([r["role"] == "target" for r in train])
    base_margin = (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+eps)*rms)@diff
    _, expanded = fit_frozen(x,z,target_role&(base_margin>0),~target_role,diff,rms,eps,
                             chosen["penalty"],sorted(old_steps|fresh))
    cached = {s["step"]: s for s in expanded}
    max_error = 0.
    for previous in history:
        current = cached[previous["step"]]
        for key in ("right","search_direction","coefficient_gradient"):
            np.testing.assert_allclose(current[key],previous[key],rtol=2e-5,atol=2e-6)
            max_error = max(max_error,float(np.max(np.abs(np.array(current[key])-previous[key]))))
    save("optimizer_replay_atlas.json",dict(steps=expanded,recovered=sorted(fresh),
         matched=sorted(old_steps),max_abs_replay_error=max_error))
    print("Recovered optimizer steps",sorted(fresh),"verified against",sorted(old_steps),flush=True)


def edges(length, bins):
    return np.arange(min(length,bins)+1)*length//min(length,bins)


def rms_tiles(w):
    """Nonoverlapping physical channel rectangles, padded only for norm display."""
    array = np.atleast_2d(w)
    ye, xe = edges(array.shape[0],ROWS),edges(array.shape[1],COLS)
    square = np.square(array,dtype=np.float64)
    sums = np.add.reduceat(np.add.reduceat(square,ye[:-1],axis=0),xe[:-1],axis=1)
    rms = np.sqrt(sums/(np.diff(ye)[:,None]*np.diff(xe)[None,:]))
    return np.broadcast_to(rms,(ROWS,COLS)).copy()


def architecture(checkpoint):
    labels = [name for name,_ in MODULES]
    original = load_file(OUT/"zero_360m.safetensors")
    guarded = load_file(OUT/"zero_360m_guarded.safetensors")
    changes = [p["layer_31_left"]@p["layer_31_right"] for p in (original,guarded)]
    base = np.zeros((32,len(MODULES),ROWS,COLS))
    after = np.zeros_like(base)
    original_delta = np.zeros_like(base)
    guarded_delta = np.zeros_like(base)
    records = []
    for block in range(32):
        for i,(label,suffix) in enumerate(MODULES):
            key = f"model.layers.{block}.{suffix}"
            w = checkpoint.get_tensor(key).float().numpy()
            base[block,i] = rms_tiles(w)
            active = block==31 and label=="MLP down"
            after[block,i] = rms_tiles(w+changes[1]) if active else base[block,i]
            if active:
                original_delta[block,i],guarded_delta[block,i] = (rms_tiles(d) for d in changes)
            records.append(dict(block=block,module=label,shape=list(w.shape),parameters=w.size,
                                base_norm=float(np.linalg.norm(w)),
                                guarded_delta_norm=float(np.linalg.norm(changes[1])) if active else 0.,
                                original_delta_norm=float(np.linalg.norm(changes[0])) if active else 0.))
    np.savez_compressed(OUT/"architecture_atlas_tiles.npz",base=base,after=after,
                        original_delta=original_delta,guarded_delta=guarded_delta)
    save("architecture_atlas_tensors.json",dict(tiles=[ROWS,COLS],modules=labels,records=records))
    print("Audited",len(records),"real checkpoint tensors",flush=True)


def main():
    torch.set_num_threads(4)
    with safe_open(BASE/"model.safetensors",framework="pt",device="cpu") as checkpoint:
        replay(checkpoint)
        architecture(checkpoint)


if __name__ == "__main__":
    main()
