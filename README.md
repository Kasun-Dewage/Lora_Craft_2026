# LoRA-CRAFT: Cross-layer Rank Adaptation via Frozen Tucker Decomposition

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/🤗%20Transformers-4.x-yellow" alt="Transformers">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

> **Note:** As promised to researchers at COLM 2026, I am releasing the code as it was moved from our cluster. I will clean up the repository in February 2027( I am sorry I am occupied until end of jan ) and will also publish a YouTube video explaining the tensor mathematics behind this work. In the meantime, please email any questions or issues to KasunTharuka.Dewage@ucf.edu.

**CRAFT** (**C**ross-layer **R**ank **A**daptation via **F**rozen **T**ucker) is an extremely parameter-efficient fine-tuning (PEFT) method. Instead of decomposing per-layer weight *updates* (LoRA) or per-layer *weights* (PiSSA), CRAFT stacks the pre-trained attention weights of each projection type across **all** transformer layers into a 3D tensor, applies a full **Tucker-3 decomposition via HOSVD**, **freezes every resulting factor** (core tensor, factor matrices, and reconstruction residual), and trains only three tiny square adaptation matrices `J⁽¹⁾, J⁽²⁾, J⁽³⁾` per projection type.

At fixed Tucker ranks, the trainable parameter count `n_p · (r₁² + r₂² + r₃²)` is **independent of both model dimension and depth** — e.g. only **0.067M** parameters for LLaMA3-8B, roughly **850× fewer than LoRA**, while surpassing LoRA's average accuracy on eight commonsense-reasoning benchmarks.

## Highlights

- **Cross-layer structure.** Weights for each projection type (Q, V by default; optionally K, O) are stacked across layers and decomposed jointly, capturing correlations across layers, output dimensions, and input dimensions simultaneously.
- **Exact weight preservation at initialization.** - **Residual-preserving parametrization.** The HOSVD truncation residual is stored as a frozen buffer, so with `J⁽ⁿ⁾ = I` the model reproduces the pre-trained weights exactly, regardless of the Tucker ranks. In practice `J⁽ⁿ⁾` is initialized near identity (`I + 10⁻³·E`, `E ~ N(0, 1)`), so training starts close to, but not exactly at, the pre-trained weights (see Remark 1 and Theorem 3 of the paper). At startup the training script checks the exact-recovery property at `J⁽ⁿ⁾ = I` (tolerance `1e-6`) and logs the relative deviation of the actual initialization from the pre-trained weights.
- **Tiny, dimension-independent budget.** Ranks `(32, 128, 128)` on two projection types give `2 × (32² + 128² + 128²) = 67,584` trainable parameters — for a 7B/8B model.
- **Memory-efficient reconstruction.** Adapted per-layer weights are reconstructed on demand through a PyTorch parametrization hook; the full adapted tensor is never materialized.

## Repository structure

```
Lora_Craft_2026/
├── src/
│   ├── tucker_lora_utils.py            # HOSVD, Tucker reconstruction, TuckerLoRAParametrization
│   ├── tucker_lora_llama.py            # Default CRAFT wrapper: adapts Q, V (K, O frozen) — used for most experiments
│   ├── tucker_lora_llama_qkvo.py       # CRAFT★ wrapper: adapts all four projections Q, K, V, O
│   └── tucker_lora_commonsense_170k.py # Commonsense-170K fine-tuning + generative evaluation (LLM-Adapters protocol)
├── scripts/
│   ├── run_commonsense_170k_32_250_250.slurm  # Example SLURM job (LLaMA3-8B, ranks 32,250,250)
│   └── download_commonsense_data.sh           # Fetch Commonsense-170K training + eval data (LLM-Adapters)
├── results/
│   └── commonsense_170k/               # Full training/evaluation logs for the reported runs
│       ├── llama2_7b/
│       └── llama3_8b/
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/Kasun-Dewage/Lora_Craft_2026.git
cd Lora_Craft_2026

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A single GPU with bfloat16 support (e.g. A100 / H100) is sufficient; all reported LLaMA runs used one H100 (80 GB) with gradient checkpointing.

> LLaMA-2 and LLaMA-3 weights are gated on the Hugging Face Hub — request access and run `huggingface-cli login` before training.

## Data

Training uses the **Commonsense-170K** instruction-tuning corpus and the eight held-out evaluation sets from the [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters) repository:

```bash
bash scripts/download_commonsense_data.sh
```

This populates:

```
data/
├── ft-training_set/commonsense_170k.json   # training corpus
└── dataset/                                # boolq, piqa, social_i_qa, hellaswag,
                                            # winogrande, ARC-Challenge, ARC-Easy, openbookqa
```

## Usage

### Fine-tune LLaMA3-8B with CRAFT (ranks 32, 128, 128 → 0.067M params)

```bash
python src/tucker_lora_commonsense_170k.py \
    --model_name_or_path meta-llama/Meta-Llama-3-8B \
    --train_data data/ft-training_set/commonsense_170k.json \
    --eval_data_root data/dataset \
    --tucker_ranks 32,128,128 \
    --lora_alpha 1.0 \
    --lora_dropout 0.005 \
    --learning_rate 3e-4 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --cutoff_len 256 \
    --warmup_ratio 0.06 \
    --weight_decay 0.0 \
    --eval_num_beams 4 \
    --max_new_tokens 32 \
    --bf16 \
    --gradient_checkpointing \
    --output_dir ./output/llama3_craft_r32_128_128
```

Key arguments:

| Argument | Meaning | Default |
|---|---|---|
| `--tucker_ranks r1,r2,r3` | Tucker multilinear ranks (layer, d_out, d_in modes) | `32,128,128` |
| `--lora_alpha` | Adaptation scaling λ | `1.0` |
| `--lora_dropout` | Dropout applied to `J⁽ⁿ⁾` before reconstruction | `0.0` |
| `--max_train_examples N` | Debug cap on training examples | off |

Evaluation is **generative** (LLM-Adapters protocol): beam search with 4 beams, ≤32 new tokens, regex answer extraction per task. Accuracy is computed after each epoch; the best-average checkpoint is saved to `output_dir/best_checkpoint/adaptation_weights.pt` (only the `J⁽ⁿ⁾` matrices and the config — a few hundred KB).

### Two variants: CRAFT (Q, V) and CRAFT★ (Q, K, V, O)

The repository ships two wrapper implementations, selected via `--adapt_projections`:

| Variant | Flag | Adapted projections | File | Params (P size) |
|---|---|---|---|---|
| **CRAFT** (default) | `--adapt_projections qv` | Q, V (K, O frozen) | `src/tucker_lora_llama.py` | `2·(r₁²+r₂²+r₃²)` |
| **CRAFT★** | `--adapt_projections qkvo` | Q, K, V, O | `src/tucker_lora_llama_qkvo.py` | `4·(r₁²+r₂²+r₃²)` |

The Q,V default follows the standard LoRA convention and was used for most experiments (all provided logs are Q,V runs). CRAFT★ decomposes each of the four projection types into its own cross-layer tensor — grouped-query attention models like LLaMA3-8B are handled without modification, since K/V stacks are decomposed separately from Q/O. Example CRAFT★ run (ranks (32, 360, 360) → `4·(32²+360²+360²) ≈ 1.0M` params):

```bash
python src/tucker_lora_commonsense_170k.py \
    --model_name_or_path meta-llama/Meta-Llama-3-8B \
    --adapt_projections qkvo \
    --tucker_ranks 32,360,360 \
    --train_data data/ft-training_set/commonsense_170k.json \
    --eval_data_root data/dataset \
    --bf16 --gradient_checkpointing \
    --output_dir ./output/llama3_craft_star_r32_360_360
```

### SLURM

An example single-GPU job for the largest rank configuration is provided:

```bash
sbatch scripts/run_commonsense_170k_32_250_250.slurm
```

Edit `MODEL`, `RANKS`, and the cache/data paths at the top of the script for your cluster.

### Rank → parameter budget cheat sheet (P = {Q, V})

| Tucker ranks `(r₁, r₂, r₃)` | Trainable params `2·(r₁²+r₂²+r₃²)` |
|---|---|
| (32, 64, 64)   | 18,432  (~0.018M) |
| (32, 128, 128) | 67,584  (~0.067M) |
| (32, 250, 250) | 252,048 (~0.252M) |

## Results — Commonsense Reasoning (8 tasks)

Accuracy (%) on BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, and OBQA. Baseline numbers are reported directly from their original papers (LoRA & LoRA-XS: Bałazy et al., 2024; DoRA: Liu et al., 2024; PiSSA & MiLoRA: Wang et al., 2024). CRAFT adapts Q and V only; CRAFT★ adapts Q, K, V, O with ranks (32, 360, 360).

### LLaMA2-7B

| Method | # Params | BoolQ | PIQA | SIQA | Hella | Wino | ARC-e | ARC-c | OBQA | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|---|
| LoRA | 56M | 69.8 | 79.9 | 79.5 | 83.6 | 82.6 | 79.8 | 64.7 | 81.0 | 77.6 |
| PiSSA | 56M | 67.6 | 78.1 | 78.4 | 76.6 | 78.0 | 75.8 | 60.2 | 75.6 | 73.8 |
| MiLoRA | 56M | 67.6 | 83.8 | 80.1 | 88.2 | 82.0 | 82.8 | 68.8 | 80.6 | 79.2 |
| DoRA | 56M | 71.8 | 83.7 | 76.0 | 89.1 | 82.6 | 83.7 | 68.2 | 82.4 | 79.7 |
| LoRA-XS | 3.67M | 72.1 | 83.7 | 80.5 | 86.0 | 83.9 | 86.0 | 71.2 | 81.0 | 80.5 |
| LoRA-XS | 0.92M | 70.4 | 83.0 | 80.2 | 82.3 | 82.7 | 84.4 | 68.6 | 80.8 | 79.0 |
| LoRA-XS | 0.23M | 67.2 | 81.8 | 78.1 | 75.4 | 80.8 | 81.2 | 65.9 | 74.6 | 75.6 |
| **CRAFT** | **0.018M** | 66.0 | 78.2 | 73.0 | 66.0 | 73.2 | 80.3 | 60.1 | 64.6 | 70.2 |
| **CRAFT** | **0.067M** | 68.3 | 81.1 | 77.3 | 80.1 | 77.5 | 83.5 | 63.9 | 73.6 | 75.7 |
| **CRAFT** | **0.252M** | 70.1 | 82.2 | 79.9 | 85.5 | 82.0 | 85.5 | 70.0 | 82.6 | **79.7** |
| **CRAFT★** | **1.0M** | 71.8 | 83.1 | 82.5 | 85.6 | 84.0 | 85.6 | 69.5 | 82.2 | **80.5** |

### LLaMA3-8B

| Method | # Params | BoolQ | PIQA | SIQA | Hella | Wino | ARC-e | ARC-c | OBQA | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|---|
| LoRA | 57M | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | 80.8 |
| PiSSA | 57M | 67.1 | 81.1 | 77.2 | 83.6 | 78.9 | 77.7 | 63.2 | 74.6 | 75.4 |
| MiLoRA | 57M | 68.8 | 86.7 | 77.2 | 92.9 | 85.6 | 86.8 | 75.5 | 81.8 | 81.9 |
| DoRA | 57M | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | 85.2 |
| LoRA-XS | 3.67M | 73.2 | 88.3 | 82.5 | 94.1 | 87.1 | 90.9 | 80.5 | 85.6 | 85.3 |
| LoRA-XS | 0.92M | 72.8 | 87.4 | 81.5 | 94.2 | 87.4 | 91.3 | 79.2 | 85.0 | 84.8 |
| LoRA-XS | 0.23M | 66.6 | 85.8 | 79.4 | 90.1 | 85.2 | 87.0 | 76.5 | 81.8 | 81.6 |
| **CRAFT** | **0.018M** | 68.5 | 85.7 | 75.8 | 85.7 | 78.3 | 88.9 | 77.9 | 78.2 | 79.9 |
| **CRAFT** | **0.067M** | 71.0 | 87.1 | 78.9 | 91.0 | 83.2 | 90.3 | 79.2 | 82.4 | **82.9** |
| **CRAFT** | **0.252M** | 73.0 | 87.6 | 80.5 | 93.4 | 87.2 | 91.8 | 80.4 | 85.4 | **84.9** |
| **CRAFT★** | **1.0M** | 73.7 | 88.2 | 82.2 | 94.0 | 86.5 | 92.4 | 80.6 | 86.8 | **85.6** |

With only **0.067M** trainable parameters, CRAFT surpasses LoRA (80.8 → 82.9 avg.) on LLaMA3-8B while using **~850× fewer** parameters.

Full training/evaluation logs for the LLaMA runs are provided under [`results/commonsense_170k/`](results/commonsense_170k/) — see the [results README](results/commonsense_170k/README.md) for the log-to-configuration mapping.

## How it works (short version)

For each adapted projection type α ∈ P:

1. **Stack** the pre-trained weights across all `N_L` layers into a tensor `W_α ∈ ℝ^{N_L × d_out × d_in}`.
2. **Decompose** via HOSVD into a core `G_α` and orthonormal factor matrices `U⁽¹⁾, U⁽²⁾, U⁽³⁾` at ranks `(r₁, r₂, r₃)`; store the truncation residual `E_α = W_α − R_α`. **Freeze everything.**
3. **Adapt** with trainable near-identity matrices `J⁽ⁿ⁾ ∈ ℝ^{rₙ×rₙ}`:

   `Ŵ_α = E_α + G_α ×₁ (U⁽¹⁾J⁽¹⁾) ×₂ (U⁽²⁾J⁽²⁾) ×₃ (U⁽³⁾J⁽³⁾)`

   Per-layer slices are reconstructed lazily inside a `torch.nn.utils.parametrize` hook, so memory never exceeds one weight matrix beyond the frozen buffers. All factors are held in float32 for SVD stability and cast back to the model dtype (bfloat16) on the fly.

## Citation

The paper is currently under review. A BibTeX entry will be added once a public preprint is available:

```bibtex
@article{dewage2026craft,
  title   = {LoRA-CRAFT: Cross-layer Rank Adaptation via Frozen Tucker
             Decomposition of Pre-trained Attention Weights},
  author  = {Dewage, Kasun and Pensky, Marianna and De Silva, Suranadi and Mondal, Shankadeep},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgments

- The commonsense-reasoning training/evaluation protocol and data follow [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters).
- Baseline results are quoted from the LoRA-XS, DoRA, PiSSA, and MiLoRA papers.
- Partial support by NSF grant DMS-2014928.

## License

This project is released under the [MIT License](LICENSE).
