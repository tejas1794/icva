#!/usr/bin/env python3
"""Gate and residual trajectories over training (Section 4.2).

Step 1 (GPU, once): cache the Gemma-4 projector outputs, i.e. the coupler inputs,
for the 574 two-image BLINK items, with images resized to 448x448 as in evaluation.

    python analysis/gate_trajectory.py cache --blink_tsv $LMUData/BLINK.tsv --out feats.pt

Step 2 (CPU): load each saved checkpoint of a run and measure, on the cached features,
the mean mixing weight on the refined path and the relative change of the visual
tokens ||out - X_B|| / ||X_B||.

    python analysis/gate_trajectory.py eval --feats feats.pt --run_dir <run> \
        --steps 0,5000,10000,20000,40000 --mixing convex --out results/gate_trajectory/<run>.json

For mixing='residual' (I-CVA) the reported weight is the residual scale alpha.
Step 0 is the untrained module (seed 42) for the default convex gate; for the
identity-start gate pass --gate_bias_init -6.
"""
import argparse, ast, base64, io, json, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))


def cache(args):
    import pandas as pd
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForMultimodalLM
    d = pd.read_csv(args.blink_tsv, sep="\t")
    rows = []
    for _, r in d.iterrows():
        v = r["image"]
        if isinstance(v, str) and v.startswith("["):
            imgs = ast.literal_eval(v)
            if len(imgs) == 2:
                rows.append((r["index"], r["category"], imgs))
    print("two-image items:", len(rows))
    mid = "google/gemma-4-E4B-it"
    model = AutoModelForMultimodalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    proc = AutoProcessor.from_pretrained(mid)
    cap = []
    mod = [m for n, m in model.named_modules() if "embed_vision.embedding_projection" in n][0]
    mod.register_forward_hook(lambda m, i, o: cap.append((o[0] if isinstance(o, tuple) else o).detach().to("cpu", torch.float16)))
    feats, meta = [], []
    for idx, cat, imgs in rows:
        ims = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB").resize((448, 448)) for b in imgs]
        content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Describe."}]
        text = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inp = proc(text=text, images=ims, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
        cap.clear()
        with torch.inference_mode():
            model(**inp)
        if cap[0].shape[0] != 512:
            print("skip", idx, tuple(cap[0].shape)); continue
        feats.append(cap[0]); meta.append((str(idx), cat))
    torch.save({"feats": torch.stack(feats), "meta": meta}, args.out)
    print("saved", len(feats))


def evaluate(args):
    from model_gca_v3 import RecurrentCrossViewCoupler
    D = torch.load(args.feats)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for st in [int(s) for s in args.steps.split(",")]:
        torch.manual_seed(42)
        c = RecurrentCrossViewCoupler(2560, mixing=args.mixing, gate_bias_init=args.gate_bias_init)
        if st > 0:
            state = torch.load(os.path.join(args.run_dir, f"checkpoint_{st}", "training_state.pt"), map_location="cpu")
            c.load_state_dict(state["coupler_state"])
        c.eval()
        cap = {}
        if args.mixing == "convex":
            c.global_highway.register_forward_hook(lambda m, i, o: cap.__setitem__("g", o))
        gs, frac, rel, percat = [], [], [], {}
        with torch.no_grad():
            for x, (idx, cat) in zip(D["feats"], D["meta"]):
                x = x.float(); a, b = x[:256][None], x[256:][None]
                out = c(a, b)
                g = cap["g"] if args.mixing == "convex" else c.output_scale.detach()
                gs.append(g.mean().item()); frac.append((g > 0.5).float().mean().item())
                rel.append(((out - b).norm() / b.norm()).item())
                percat.setdefault(cat, []).append(g.mean().item())
        n = len(gs)
        res[str(st)] = {"mean_g": sum(gs) / n, "frac_g_gt_0.5": sum(frac) / n, "rel_change": sum(rel) / n,
                        "per_cat": {k: sum(v) / len(v) for k, v in percat.items()}}
        print(st, {k: round(v, 4) for k, v in res[str(st)].items() if k != "per_cat"}, flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache"); c.add_argument("--blink_tsv", required=True); c.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    for a in ("--feats", "--run_dir", "--steps", "--out"):
        e.add_argument(a, required=True)
    e.add_argument("--mixing", choices=["residual", "convex"], default="convex")
    e.add_argument("--gate_bias_init", type=float, default=None)
    a = p.parse_args()
    cache(a) if a.cmd == "cache" else evaluate(a)
