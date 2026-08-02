# Commonsense-170K training logs

Complete stdout logs (training loss, per-epoch generative evaluation, and final per-task
accuracies) for the LLaMA runs. All runs: 3 epochs, lr 3e-4, dropout 0.005, effective
batch size 16, cutoff length 256, seed 25, bfloat16, single H100 GPU, P = {Q, V}.

The reported checkpoint is the epoch with the best average accuracy across the eight tasks
(printed at the end of each log).

## Log → configuration mapping

> Note: logs whose filename contains no rank tag correspond to the default ranks **(32, 128, 128)**.

### LLaMA2-7B (`llama2_7b/`)

| Log file | Tucker ranks | Trainable params | Best avg. acc |
|---|---|---|---|
| `llama2_cs170k_r32_64_64_lr3e-4_d0_005_s25_training.log`   | (32, 64, 64)   | 0.018M | 70.2 |
| `llama2_cs170k_lr3e-4_d0_005_s25_training.log`             | (32, 128, 128) | 0.067M | 75.7 |
| `llama2_cs170k_r32_250_250_lr3e-4_d0_005_s25_training.log` | (32, 250, 250) | 0.252M | 79.7 |

### LLaMA3-8B (`llama3_8b/`)

| Log file | Tucker ranks | Trainable params | Best avg. acc |
|---|---|---|---|
| `llama3_cs170k_r32_64_64_lr3e-4_d0_005_s25_training.log`   | (32, 64, 64)   | 0.018M | 79.9 |
| `llama3_cs170k_lr3e-4_d0_005_s25_training.log`             | (32, 128, 128) | 0.067M | 82.9 |
| `llama3_cs170k_r32_250_250_lr3e-4_d0_005_s25_training.log` | (32, 250, 250) | 0.252M | 84.9 |

Each log ends with a summary block, e.g.:

```
COMMONSENSE-170K TRAINING COMPLETED
Best epoch:   2
Best avg acc: 0.8287
--- Per-task best accuracies ---
             boolq: 0.7095
              piqa: 0.8705
       ...
```
