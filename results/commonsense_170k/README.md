# Commonsense-170K training logs

Complete stdout logs (training loss, per-epoch generative evaluation, and final per-task
accuracies) for the LLaMA runs. All runs: 3 epochs, lr 3e-4, dropout 0.005, effective
batch size 16, cutoff length 256, seed 25, bfloat16, single H100 GPU.

Runs marked **CRAFT** use P = {Q, V}; runs marked **CRAFT★** (filenames containing `QKVO`)
adapt all four projections P = {Q, K, V, O}.

The reported checkpoint is the epoch with the best average accuracy across the eight tasks
(printed at the end of each log). In every released run this was the final (third) epoch,
so the reported numbers coincide with a fixed three-epoch protocol.

> Note on epoch indexing: epochs are logged 0-indexed, so `Best epoch: 2` is the third
> (final) epoch.

## Log → configuration mapping

> Note: logs whose filename contains no rank tag correspond to the default ranks **(32, 128, 128)**.

### LLaMA2-7B (`llama2_7b/`)

| Log file | Variant | Tucker ranks | Trainable params | Best avg. acc |
|---|---|---|---|---|
| `llama2_cs170k_r32_64_64_lr3e-4_d0_005_s25_training.log`         | CRAFT  | (32, 64, 64)   | 0.018M | 70.2 |
| `llama2_cs170k_lr3e-4_d0_005_s25_training.log`                   | CRAFT  | (32, 128, 128) | 0.067M | 75.7 |
| `llama2_cs170k_r32_250_250_lr3e-4_d0_005_s25_training.log`       | CRAFT  | (32, 250, 250) | 0.252M | 79.7 |
| `llama2_cs170k_QKVO_r32_360_360_lr3e-4_d0_005_s25_training.log`  | CRAFT★ | (32, 360, 360) | 1.041M | 80.5 |

### LLaMA3-8B (`llama3_8b/`)

| Log file | Variant | Tucker ranks | Trainable params | Best avg. acc |
|---|---|---|---|---|
| `llama3_cs170k_r32_64_64_lr3e-4_d0_005_s25_training.log`         | CRAFT  | (32, 64, 64)   | 0.018M | 79.9 |
| `llama3_cs170k_lr3e-4_d0_005_s25_training.log`                   | CRAFT  | (32, 128, 128) | 0.067M | 82.9 |
| `llama3_cs170k_r32_250_250_lr3e-4_d0_005_s25_training.log`       | CRAFT  | (32, 250, 250) | 0.252M | 84.9 |
| `llama3_cs170k_QKVO_r32_360_360_lr3e-4_d0_005_s25_training.log`  | CRAFT★ | (32, 360, 360) | 1.041M | 85.6 |

### Per-task accuracies of the CRAFT★ runs (ranks 32, 360, 360)

| Model | BoolQ | PIQA | SIQA | Hella | Wino | ARC-e | ARC-c | OBQA | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|
| LLaMA2-7B | 71.8 | 83.1 | 82.5 | 85.6 | 84.0 | 85.6 | 69.5 | 82.2 | **80.5** |
| LLaMA3-8B | 73.7 | 88.2 | 82.2 | 94.0 | 86.5 | 92.4 | 80.6 | 86.8 | **85.6** |

Both CRAFT★ runs train `4 · (32² + 360² + 360²) = 1,040,896` parameters
(0.0154% of LLaMA2-7B, 0.0130% of LLaMA3-8B), as printed in the parameter summary block
near the top of each log.

> Known cosmetic logging quirk in the CRAFT★ logs: the line
> `Applying Tucker-LoRA ranks=(32, 360, 360) to Q, V projections` is a hard-coded string in
> the launcher. The authoritative record is the block immediately below it, which reports
> `Applied Tucker-LoRA to 128 projections (Q, K, V, O)` and `Tucker-LoRA applied to: Q, K, V, O`
> — i.e. 4 projection types × 32 layers.

Each log ends with a summary block, e.g.:

```
COMMONSENSE-170K TRAINING COMPLETED
Best epoch:   2
Best avg acc: 0.8555
--- Per-task best accuracies ---
             boolq: 0.7373
              piqa: 0.8819
       ...
```
