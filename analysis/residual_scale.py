#!/usr/bin/env python3
"""Residual-scale trajectory (Section 4.10): the learned alpha at every saved checkpoint.

    python analysis/residual_scale.py <run_dir> [<run_dir> ...]
"""
import glob, os, re, sys
import torch

for run in sys.argv[1:]:
    ckpts = sorted(glob.glob(os.path.join(run, "checkpoint_*", "training_state.pt")),
                   key=lambda p: int(re.search(r"checkpoint_(\d+)", p).group(1)))
    for p in ckpts:
        step = int(re.search(r"checkpoint_(\d+)", p).group(1))
        alpha = torch.load(p, map_location="cpu")["coupler_state"]["output_scale"].float().item()
        print(f"{os.path.basename(run.rstrip('/'))}\t{step}\t{alpha:.6g}")
