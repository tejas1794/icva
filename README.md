# I-CVA: Identity-Initialized Cross-View Adaptation for Compact Multimodal Models

Code and per-question predictions for the paper *I-CVA: Identity-Initialized
Cross-View Adaptation for Compact Multimodal Models* (Journal of Imaging,
under review).

I-CVA is a recurrent gated cross-attention module placed between the vision
encoder and the language model of a frozen multimodal backbone. Its output is
added through a residual whose scale is initialized to zero, so training starts
from exactly the pretrained model, and inputs with fewer than two images bypass
it. The paper evaluates it on Gemma-4-E4B-it and Qwen2.5-VL-3B-Instruct against
the pretrained models and an independently trained LoRA baseline.

## Contents

```
verify.py                     recomputes the paper's reported numbers from logs/
code/
  model_gca_v3.py             the coupler (Sections 3.2-3.3), with the convex-gate and
                              ablation options used in Sections 4.2 and 4.7
  train_v3.py                 coupler training over a frozen backbone
  train_lora_only.py          the LoRA baseline
  measure_latency.py          inference memory and latency measurement
  vlmeval_hooks/
    qwen_coupler_hook.py      where the coupler attaches on Qwen2.5-VL
    gemma_coupler_hook.py     where the coupler attaches on Gemma-4
    blank_image_control.py    image-removal control (Section 4.1.1)
latency/                      paired latency and peak-memory measurement
analysis/
  paired_analysis.py          paired bootstrap, McNemar and sign tests
  suite_matched_pairs.py      matched coupler-on/off comparison across benchmarks
  sat_answer_prior.py         training-corpus answer distribution audit
  eval_sat_v2.py              training-distribution accuracy harness
  gate_trajectory.py          gate and residual trajectories over training (Section 4.2)
  residual_scale.py           residual-scale trajectory from saved checkpoints (Section 4.10)
results/
  gate_trajectory/            gate values and token change per checkpoint (Section 4.2)
  residual_scale.json         residual scale per checkpoint (Section 4.10)
scripts/                      evaluation driver scripts
logs/                         per-question predictions, one directory per condition
```

## Verifying the reported numbers

No GPU and no model weights are required:

```bash
pip install pandas numpy openpyxl
python verify.py
```

This recomputes, directly from `logs/`, the LoRA regression and its
learning-rate, stopping-point, capacity, seed and image-removal checks (Section
4.1), the convex-gate comparison including the identity-start gate (4.2), the
predeclared BLINK populations and the repeated runs of Table 6 (4.3), the avoided
damage on Qwen (4.4), the matched inference-path control (4.6), the component
ablations of Table 9 (4.7) and the refinement-depth sweep (4.8). Rows marked `OK`
match the value reported in the paper.

Point estimates and win/loss counts reproduce exactly. Bootstrap interval
endpoints may differ from the paper by one resampling lattice step: the paper's
intervals come from `analysis/paired_analysis.py`, which draws from a single RNG
stream shared across all contrasts, and `verify.py` does not replicate that draw
order. On small populations the effect is visible (at n=133 a percentile moves
in steps of 1/133 = 0.75 points). For example, the Gemma target interval reads
[-3.01,+8.27] here against [-3.76,+8.27] in the paper; a few other endpoints
(Gemma non-target in Table 5, gate (id.) MindCube in Table 4, the Qwen pooled
interval of Section 4.6) differ by one step in the same way. No point estimate,
win/loss count or test outcome changes. `analysis/paired_analysis.py` reads the
full evaluator output directories, which are not shipped, so it documents the
procedure rather than running on `logs/` directly.

## Per-question predictions

Each condition directory holds the evaluator's outputs per benchmark:

- `*_acc.csv`: per-category accuracy
- `*_exact_matching_result.xlsx` / `*_extract_matching.xlsx`: one row per
  question, with `index`, `category`, the question and options, the model's
  `prediction`, the ground-truth `answer` and `hit`

Conditions are joined by `index`, never by row position. All differences in the
paper are paired at the item level over the intersection of two conditions'
indices. Benchmark images are not redistributed; all benchmarks are available
through the EASI evaluation suite.

| Directory | Condition |
|---|---|
| `qwen_base`, `gemma_base` | pretrained model |
| `qwen_lora_only`, `gemma_lora_only` | independently trained rank-16 LoRA, no coupler |
| `gemma_lora_only_step5000` | Gemma LoRA at 5,000 steps (Section 4.1.1) |
| `qwen_icva`, `gemma_icva` | I-CVA: coupler over a frozen backbone |
| `qwen_icva_seed42`, `qwen_icva_seed43`, `gemma_icva_seed42`, `gemma_icva_seed43` | I-CVA, repeated training runs (Table 6) |
| `gemma_lora_only_step5000_seed42`, `gemma_lora_only_step5000_seed43` | Gemma LoRA at 5,000 steps, repeated training runs (Table 6) |
| `qwen_cotrained_on` / `_off` | same checkpoint, coupler enabled / bypassed (Section 4.6) |
| `qwen_coupler_only` | Qwen I-CVA trained with no co-trained LoRA (Sections 4.6 and 4.7) |
| `gemma_matched` | Gemma matched suite on MindCube, EmbSpatialBench and ViewSpatialBench |
| `qwen_ablation_no_aux`, `qwen_ablation_no_relation`, `qwen_ablation_no_cross_view` | component ablations (Section 4.7, Table 9) |
| `qwen_ksweep` | refinement depth K in {1, 2, 5} at fixed weights (Section 4.8); K = 3 is the trained setting, in `qwen_icva` |
| `gemma_gate` | convex gate, trained with the I-CVA recipe (Section 4.2) |
| `gemma_gate_identity_init` | convex gate initialized at the pretrained path, g ~ 0.0025 (Section 4.2) |
| `gemma_lora_only_step1000`, `gemma_lora_only_step2500` | Gemma LoRA, earlier stopping points (Section 4.1.1) |
| `gemma_lora_only_lr5e-6_step2500` / `_step5000` / `_step10000` | Gemma LoRA at a four times lower learning rate (Section 4.1.1) |
| `gemma_icva_lr5e-6` | Gemma I-CVA at the same lower learning rate (Section 4.1.1) |
| `gemma_lora_only_r144_step5000` | capacity-matched rank-144 LoRA (Section 4.1.1) |
| `gemma_base_gray`, `gemma_lora_only_gray`, `gemma_lora_only_step5000_gray` | image-removal control: every image replaced by one gray image (Section 4.1.1) |

On Gemma, the I-CVA results for MindCube, EmbSpatialBench and ViewSpatialBench
are the `*_with_LoRA_*` files in `gemma_matched`. They come from the same
checkpoint as `gemma_icva`; the co-trained LoRA is inert on Gemma (Section 3.4.1).
`gemma_gate` replaces the convex-gate predictions of the first release of this
repository.

## Checkpoints

Checkpoint identifiers for every arm reported in the paper (Table 1 and Table 6),
given as run directory / training step. A training step processes one sample;
the optimizer updates every four steps.

| Arm | Backbone | Run | Checkpoint | Active at evaluation |
|---|---|---|---|---|
| LoRA | Qwen2.5-VL-3B | original | `qwen3b_lora_only/10000` | LoRA |
| LoRA | Gemma-4-E4B-it | original | `gemma4b_lora_only/40000`, `gemma4b_lora_only/5000` | LoRA |
| LoRA | Gemma-4-E4B-it | seeds 42, 43 | `gemma4b_lora_only_seed42/5000`, `gemma4b_lora_only_seed43/5000` | LoRA |
| LoRA, earlier stopping | Gemma-4-E4B-it | seed 42 | `gemma4b_lora_early_seed42/1000`, `/2500` | LoRA |
| LoRA, LR 5e-6 | Gemma-4-E4B-it | seed 42 | `gemma4b_lora_lr5e-6_seed42/2500`, `/5000`, `/10000` | LoRA |
| LoRA, rank 144 | Gemma-4-E4B-it | seed 42 | `gemma4b_lora_r144_seed42/5000` | LoRA |
| I-CVA | Qwen2.5-VL-3B | original | `qwen3b_posegca_v3_local/10000` | coupler only |
| I-CVA (Section 4.6 matched control) | Qwen2.5-VL-3B | original | `qwen3b_posegca_v3_local/10000` | coupler + co-trained LoRA |
| I-CVA | Qwen2.5-VL-3B | seeds 42, 43 | `qwen3b_icva_seed42/10000`, `qwen3b_icva_seed43/10000` | coupler only |
| I-CVA, coupler-only training | Qwen2.5-VL-3B | seed 42 | `qwen3b_coupleronly_seed42/10000` | coupler only |
| I-CVA, no auxiliary loss | Qwen2.5-VL-3B | seed 42 | `qwen3b_noaux_seed42/10000` | coupler only |
| I-CVA, no relation branches | Qwen2.5-VL-3B | seed 42 | `qwen3b_norel_seed42/10000` | coupler only |
| I-CVA, no cross-view input | Qwen2.5-VL-3B | seed 42 | `qwen3b_nocross_seed42/10000` | coupler only |
| I-CVA | Gemma-4-E4B-it | original | `gemma4b_posegca_v3_local/40000` | coupler (co-trained LoRA inert) |
| I-CVA | Gemma-4-E4B-it | seeds 42, 43 | `gemma4b_icva_seed42/40000`, `gemma4b_icva_seed43/40000` | coupler (co-trained LoRA inert) |
| I-CVA, LR 5e-6 | Gemma-4-E4B-it | seed 42 | `gemma4b_icva_lr5e-6_seed42/40000` | coupler (co-trained LoRA inert) |
| Convex gate | Gemma-4-E4B-it | seed 42 | `gemma4b_convexgate/40000` | gated coupler |
| Convex gate, identity start | Gemma-4-E4B-it | seed 42 | `gemma4b_convexgate_identinit/40000` | gated coupler |

## Training

Training runs on a single 24 GB GPU. The common settings are

```bash
COMMON="--dataset array/SAT-v2 --checkpoint_interval 5000 --val_interval 2000 --val_samples 50 \
  --lr 2e-5 --warmup_ratio 0.05 --accumulation_steps 4 --gradient_checkpointing"
```

and the arms are, for example:

```bash
# I-CVA (Qwen: stop at 10k; Gemma: --model_id google/gemma-4-E4B-it --stop_after 40000)
python code/train_v3.py --hf_token $HF_TOKEN --model_id Qwen/Qwen2.5-VL-3B-Instruct \
  --steps 50000 --stop_after 10000 --seed 42 $COMMON
# LoRA baseline (Gemma, 5k steps)
python code/train_lora_only.py --hf_token $HF_TOKEN --model_id google/gemma-4-E4B-it \
  --steps 40000 --stop_after 5000 --seed 42 $COMMON
```

`--stop_after` ends training at that step while the learning-rate schedule still
spans `--steps`. In `train_v3.py` the scheduler advances once per optimizer update
(every `--accumulation_steps` training steps), so `--warmup_ratio 0.05` with
`--steps 50000` warms up over 2,500 updates, i.e. the first 10,000 training steps
(Section 3.4.4). The revision arms add one option each to these commands:

| Arm | Script | Option |
|---|---|---|
| coupler-only training | `train_v3.py` | `--no_lora` |
| no auxiliary loss | `train_v3.py` | `--aux_weight 0` |
| no relation branches | `train_v3.py` | `--no_relation` |
| no cross-view input | `train_v3.py` | `--no_cross_view` |
| convex gate | `train_v3.py` | `--mixing convex` |
| convex gate, identity start | `train_v3.py` | `--mixing convex --gate_bias_init -6` |
| lower learning rate | either | `--lr 5e-6` |
| rank-144 LoRA | `train_lora_only.py` | `--lora_r 144 --lora_alpha 288` |

Weights & Biases logging defaults to offline; set `WANDB_MODE=online` and
`WANDB_PROJECT` to enable it.

## Evaluation

Evaluation uses VLMEvalKit under the EASI benchmark suite. The coupler-specific
evaluator code is in `code/vlmeval_hooks/`: it attaches the coupler to the
visual token stream and leaves the input unchanged when fewer than two images
are present (the single-image bypass of Section 3.2.4). Every Gemma-4 arm resizes
input images to 448x448 (256 visual tokens per image). The driver scripts in
`scripts/` read `PROJECT_ROOT`, `LMUData` and `PYTHON_BIN` from the environment.

## Model weights

Model weights are not included in this repository (a single coupler checkpoint
is 357-469 MB). They are available from the authors on request, by the
identifiers above.

## Notes

- The central comparisons are repeated over three training runs (the original
  run and seeds 42 and 43; Table 6). Seeds change parameter initialization and
  dropout; the data order is fixed. The other revision arms are single runs with
  seed 42.
- The training scripts stream `array/SAT-v2` by name, in stored order without
  shuffling. A cached reconstruction (dataset revision
  `77d83da806d0a31f837be7b36d0dfbda230d8864`) contains 172,384 rows, of which
  20,660 are multi-image eligible, every one with exactly two images.

## License

MIT License; see `LICENSE`.
