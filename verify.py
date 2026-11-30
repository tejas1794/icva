#!/usr/bin/env python3
"""Recompute reported numbers in the paper directly from the shipped per-question logs.

Usage:  python verify.py
Requires: pandas, numpy, openpyxl  (no GPU, no model weights)
"""
import glob, os, sys
import numpy as np, pandas as pd
from math import comb

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
SINGLE = {"Counting","IQ_Test","Object_Localization",
          "Relative_Depth","Relative_Reflectance","Spatial_Relation"}
rng = np.random.default_rng(20260722)

def load(arm, bench="BLINK"):
    hits = [f for f in glob.glob(os.path.join(LOGS, arm, "*.xlsx")) if bench in os.path.basename(f)]
    hits.sort(key=lambda f: "matching" not in os.path.basename(f))  # scored files (with `hit`) first
    if not hits:
        return None
    df = pd.read_excel(hits[0]).set_index("index").sort_index()
    df["hit"] = df["hit"].astype(float).round().astype(int)
    return df

def paired(a, b, mask=None, reps=100_000):
    """a minus b on matched items; returns delta, CI, wins, losses."""
    i = a.index.intersection(b.index)
    a, b = a.loc[i], b.loc[i]
    if mask is not None:
        m = mask(b)
        a, b = a[m], b[m]
    ah, bh = a["hit"].values, b["hit"].values
    d = (ah - bh).astype(float)
    bt = d[rng.integers(0, len(d), (reps, len(d)))].mean(axis=1) * 100
    wins = int(((bh == 0) & (ah == 1)).sum())
    losses = int(((bh == 1) & (ah == 0)).sum())
    return d.mean()*100, np.percentile(bt,2.5), np.percentile(bt,97.5), wins, losses, len(d)

def show(label, res, expect=None):
    if res is None:
        print(f"  {label:<44} [logs not present]"); return
    d, lo, hi, w, l, n = res
    tag = ""
    if expect is not None:
        tag = "  OK" if abs(d - expect) < 0.02 else f"  <-- paper says {expect:+.2f}"
    print(f"  {label:<44} n={n:>5}  {d:+6.2f}  CI[{lo:+.2f},{hi:+.2f}]  W/L={w}/{l}{tag}")

print("=" * 88)
print("I-CVA -- verification of reported numbers from per-question logs")
print("=" * 88)

print("\nSection 4.1  Negative transfer under LoRA (Gemma-4, BLINK)")
gb, gl = load("gemma_base"), load("gemma_lora_only")
if gb is not None and gl is not None:
    show("LoRA - base, all BLINK", paired(gl, gb), -9.26)
    show("LoRA - base, Multi-view Reasoning",
         paired(gl, gb, lambda d: d["category"] == "Multi-view_Reasoning"))

print("\nSection 4.2  Convex gate vs base (Gemma-4, BLINK; trained with the I-CVA recipe, seed 42)")
gg = load("gemma_gate")
if gb is not None and gg is not None:
    show("gate - base, all BLINK", paired(gg, gb), -7.05)
    show("gate - base, Multi-view Reasoning",
         paired(gg, gb, lambda d: d["category"] == "Multi-view_Reasoning"), -4.51)
    show("gate - base, Visual Correspondence",
         paired(gg, gb, lambda d: d["category"] == "Visual_Correspondence"), -36.63)
    show("gate - base, six bypassed categories",
         paired(gg, gb, lambda d: d["category"].isin(SINGLE)), 0.00)

print("\nSection 4.3  I-CVA vs base on the predeclared BLINK populations")
for bk, base_arm, icva_arm in [("Qwen", "qwen_base", "qwen_icva"),
                               ("Gemma", "gemma_base", "gemma_icva")]:
    b, a = load(base_arm), load(icva_arm)
    if b is None or a is None:
        print(f"  {bk}: logs not present"); continue
    show(f"{bk}: target (Multi-view Reasoning)",
         paired(a, b, lambda d: d["category"] == "Multi-view_Reasoning"), +2.26)
    show(f"{bk}: retention (six single-image cats)",
         paired(a, b, lambda d: d["category"].isin(SINGLE)), 0.00)
    show(f"{bk}: non-target multi-image",
         paired(a, b, lambda d: ~d["category"].isin(SINGLE) & (d["category"] != "Multi-view_Reasoning")))

print("\nSection 4.4  Avoided damage on the second backbone (Qwen)")
for bench, exp_lora, exp_icva in [("MindCube", -4.33, +3.94),
                                  ("EmbSpatial", None, -0.08),
                                  ("ViewSpatial", None, -0.05)]:
    b = load("qwen_base", bench); l = load("qwen_lora_only", bench); a = load("qwen_icva", bench)
    if b is None or l is None or a is None:
        print(f"  {bench}: logs not present"); continue
    show(f"{bench}: LoRA - base", paired(l, b), exp_lora)
    show(f"{bench}: I-CVA - LoRA", paired(a, l), exp_icva)
    show(f"{bench}: I-CVA - base", paired(a, b))

print("\nSection 4.6  Matched control: coupler enabled vs bypassed, weights fixed")
on, off = load("qwen_cotrained_on"), load("qwen_cotrained_off")
if on is not None and off is not None:
    show("Qwen: single-image items (expect exactly 0)",
         paired(on, off, lambda d: d["category"].isin(SINGLE)), 0.00)
    # the reported population pools BLINK Multi-view Reasoning with all of MMSI-Bench
    mon, moff = load("qwen_cotrained_on", "MMSI"), load("qwen_cotrained_off", "MMSI")
    if mon is not None and moff is not None:
        bi = on.index.intersection(off.index)
        bm = on.loc[bi][on.loc[bi]["category"] == "Multi-view_Reasoning"]
        bo = off.loc[bm.index]
        mi = mon.index.intersection(moff.index)
        ah = np.concatenate([bm["hit"].values, mon.loc[mi]["hit"].values])
        bh = np.concatenate([bo["hit"].values, moff.loc[mi]["hit"].values])
        d = (ah - bh).astype(float)
        bt = d[rng.integers(0, len(d), (100_000, len(d)))].mean(axis=1) * 100
        w = int(((bh == 0) & (ah == 1)).sum()); l = int(((bh == 1) & (ah == 0)).sum())
        show("Qwen: pooled MVR + MMSI (reported population)",
             (d.mean()*100, np.percentile(bt,2.5), np.percentile(bt,97.5), w, l, len(d)), +0.44)

print("\nSection 4.8  Refinement depth (Qwen, BLINK)")
qb = load("qwen_base")
ks = sorted(glob.glob(os.path.join(LOGS, "qwen_ksweep", "*BLINK*.xlsx")))
if qb is not None and ks:
    for f in ks:
        k = os.path.basename(f).split("_K")[-1][0] if "_K" in os.path.basename(f) else "?"
        df = pd.read_excel(f).set_index("index").sort_index()
        df["hit"] = df["hit"].astype(float).round().astype(int)
        show(f"K={k}: Multi-view Reasoning vs base",
             paired(df, qb, lambda d: d["category"] == "Multi-view_Reasoning"))

# ---------------------------------------------------------------------------
# Revision experiments (J. Imaging revision): repeated runs, controls, ablations
# ---------------------------------------------------------------------------
import re

def load_any(arm, bench):
    """Like load(), but Gemma I-CVA MindCube for the original run lives in gemma_matched."""
    if arm == "gemma_icva" and bench == "MindCube":
        hits = [f for f in glob.glob(os.path.join(LOGS, "gemma_matched", "*with_LoRA*.xlsx")) if bench in os.path.basename(f)]
        if not hits:
            return None
        df = pd.read_excel(hits[0]).set_index("index").sort_index()
        df["hit"] = df["hit"].astype(float).round().astype(int)
        return df
    return load(arm, bench)

def n_option(arm, option="A", cat="Multi-view_Reasoning"):
    df = load(arm)
    if df is None:
        return None
    p = df[df["category"] == cat]["prediction"].astype(str)
    first = p.map(lambda t: (re.findall(r"[A-D]", t.strip()) or ["?"])[0])
    return int((first == option).sum()), len(p)

def show_count(label, res, expect=None):
    if res is None:
        print(f"  {label:<44} [logs not present]"); return
    k, n = res
    tag = "" if expect is None else ("  OK" if k == expect else f"  <-- paper says {expect}")
    print(f"  {label:<44} {k}/{n}{tag}")

NONTARGET = lambda d: ~d["category"].isin(SINGLE) & (d["category"] != "Multi-view_Reasoning")
MVR = lambda d: d["category"] == "Multi-view_Reasoning"

def row(arm, base_arm):
    """BLINK, MVR, non-target, MMSI, MindCube differences (points) of arm minus base."""
    out = []
    b, a = load(base_arm), load(arm)
    for m in (None, MVR, NONTARGET):
        out.append(paired(a, b, m, reps=1)[0] if a is not None and b is not None else None)
    for bench in ("MMSI", "MindCube"):
        bb, aa = load_any(base_arm, bench), load_any(arm, bench)
        out.append(paired(aa, bb, reps=1)[0] if aa is not None and bb is not None else None)
    return out

def show_row(label, vals, expect):
    cells = []
    ok = True
    for v, e in zip(vals, expect):
        if v is None:
            cells.append("   n/a"); continue
        cells.append(f"{v:+6.2f}")
        if e is not None and abs(v - e) >= 0.02:
            ok = False
    print(f"  {label:<26} " + " ".join(cells) + ("  OK" if ok else f"  <-- paper says {expect}"))

def t_p_df2(x):
    """Two-sided one-sample t-test against zero for three values (df = 2, closed form)."""
    x = np.asarray(x, float); m, sd = x.mean(), x.std(ddof=1)
    if sd == 0:
        return m, sd, float("nan")
    t = m / (sd / np.sqrt(len(x)))
    return m, sd, 1 - abs(t) / np.sqrt(2 + t * t)

print("\nSection 4.1.1  LoRA learning rate, stopping point, capacity and seeds (Gemma-4, BLINK)")
for arm, a_exp, d_exp in [("gemma_lora_only_step1000", 130, -2.89),
                          ("gemma_lora_only_step2500", 133, -4.42),
                          ("gemma_lora_only_step5000", 133, -6.10),
                          ("gemma_lora_only_step5000_seed42", 133, -6.47),
                          ("gemma_lora_only_step5000_seed43", 133, -7.15),
                          ("gemma_lora_only_lr5e-6_step2500", 115, -2.74),
                          ("gemma_lora_only_lr5e-6_step5000", 132, -4.94),
                          ("gemma_lora_only_lr5e-6_step10000", 133, -5.37),
                          ("gemma_lora_only_r144_step5000", 133, -9.26)]:
    show_count(f"{arm}: MVR answered A", n_option(arm), a_exp)
    la = load(arm)
    if gb is not None and la is not None:
        show(f"{arm}: BLINK vs base", paired(la, gb), d_exp)
print("  I-CVA at the lower learning rate (seed 42, 40k steps)")
show("gemma_icva_lr5e-6: BLINK vs base", paired(load("gemma_icva_lr5e-6"), gb) if gb is not None and load("gemma_icva_lr5e-6") is not None else None, -0.32)
for bench, e in [("MMSI", +0.20), ("MindCube", 0.00)]:
    a, b = load("gemma_icva_lr5e-6", bench), load("gemma_base", bench)
    show(f"gemma_icva_lr5e-6: {bench} vs base", paired(a, b) if a is not None and b is not None else None, e)
show_count("gemma_icva_lr5e-6: MVR answered A", n_option("gemma_icva_lr5e-6"), 96)

print("\nSection 4.1.1  Image-removal control (every image replaced by one gray image)")
show_count("LoRA 40k, gray images: MVR answered A", n_option("gemma_lora_only_gray"), 133)
show_count("LoRA 5k, gray images: MVR answered A", n_option("gemma_lora_only_step5000_gray"), 133)
show_count("pretrained, gray images: MVR answered A", n_option("gemma_base_gray"), 133)
bg, gr = load("gemma_base"), load("gemma_base_gray")
if bg is not None and gr is not None:
    i = bg[bg["category"] == "Multi-view_Reasoning"].index.intersection(gr.index)
    changed = int((bg.loc[i, "prediction"].astype(str).str.strip() != gr.loc[i, "prediction"].astype(str).str.strip()).sum())
    print(f"  {'pretrained: MVR answers changed by gray images':<44} {changed}/{len(i)}" + ("  OK" if changed == 36 else "  <-- paper says 36"))

print("\nSection 4.2  Convex gate: other benchmarks, and the identity-start gate (seed 42)")
for arm, exp in [("gemma_gate", {"MMSI": +2.00, "MindCube": -7.79}),
                 ("gemma_gate_identity_init", {"MMSI": +1.20, "MindCube": -8.27})]:
    for bench, e in exp.items():
        a, b = load(arm, bench), load("gemma_base", bench)
        show(f"{arm}: {bench} vs base", paired(a, b) if a is not None and b is not None else None, e)
gi = load("gemma_gate_identity_init")
if gb is not None and gi is not None:
    show("gate (id.) - base, all BLINK", paired(gi, gb), -6.00)
    show("gate (id.) - base, six bypassed categories", paired(gi, gb, lambda d: d["category"].isin(SINGLE)), 0.00)
    acc = gi[gi["category"] == "Multi-view_Reasoning"]["hit"].mean() * 100
    print(f"  {'gate (id.): MVR accuracy':<44} {acc:.2f}" + ("  OK" if abs(acc - 54.89) < 0.02 else "  <-- paper says 54.89"))
show_count("gate: MVR answered A", n_option("gemma_gate"), 129)

print("\nSection 4.3  Table 6: repeated training, I-CVA minus base")
print(f"  {'':<26} {'BLINK':>6} {'MVR':>6} {'NonTg':>6} {'MMSI':>6} {'MCube':>6}")
T6 = {"qwen": [("qwen_icva", [-0.26, +2.26, -0.82, +0.70, -0.38]),
               ("qwen_icva_seed42", [-0.05, +0.75, -0.21, +0.10, -0.10]),
               ("qwen_icva_seed43", [-0.05, +1.50, -0.31, +0.10, -0.48])],
      "gemma": [("gemma_icva", [-0.11, +2.26, -0.51, +0.20, -0.19]),
                ("gemma_icva_seed42", [+0.47, 0.00, +0.92, -0.30, -0.29]),
                ("gemma_icva_seed43", [+0.37, 0.00, +0.72, -0.10, -0.67])]}
for bk, runs in T6.items():
    vals = []
    for arm, exp in runs:
        v = row(arm, f"{bk}_base"); vals.append(v); show_row(arm, v, exp)
    if all(None not in v for v in vals):
        stats = [t_p_df2([v[j] for v in vals]) for j in range(5)]
        print(f"  {bk + ' mean+-SD (p)':<26} " + "  ".join(f"{m:+.2f}+-{sd:.2f}({p:.2f})" for m, sd, p in stats))

print("\nSection 4.7  Table 9: component ablations on Qwen (seed 42), minus base")
for arm, exp in [("qwen_icva_seed42", [-0.05, +0.75, -0.21, +0.10, -0.10]),
                 ("qwen_coupler_only", [+0.11, +1.50, 0.00, +0.20, -0.87]),
                 ("qwen_ablation_no_aux", [-0.21, +0.75, -0.51, +0.40, -0.48]),
                 ("qwen_ablation_no_relation", [-0.26, +1.50, -0.72, +0.40, -0.29]),
                 ("qwen_ablation_no_cross_view", [+0.05, -0.75, +0.21, +1.40, -0.48])]:
    show_row(arm, row(arm, "qwen_base"), exp)
    a = load(arm)
    if a is not None and qb is not None:
        d = paired(a, qb, lambda d: d["category"].isin(SINGLE), reps=1)
        if abs(d[0]) > 1e-9 or d[3] or d[4]:
            print(f"    single-image categories changed: {d}")

print("\n" + "=" * 88)
print("Every number above is derived only from the shipped logs. No weights required.")
