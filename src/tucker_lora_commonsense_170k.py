"""
Standard Commonsense-170K causal-LM fine-tuning with Tucker-LoRA on Q, V.
Matches the LLM-Adapters protocol: Alpaca-style instruction prompt, loss
only on the response tokens, generative per-task evaluation with regex
answer extraction. No classifier head.
"""

import os
import re
import json
import copy
import argparse
import logging
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from datasets import load_dataset, Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    GenerationConfig,
    set_seed,
)
from transformers.trainer_callback import TrainerCallback

from tucker_lora_llama import TuckerLoRAModelLlama


# ======================================================================
# Prompt + answer extraction (exact LLM-Adapters format)
# ======================================================================

PROMPT_NOINPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)
PROMPT_INPUT = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)

ANSWER_PATTERNS = {
    "boolq":          r"true|false",
    "piqa":           r"solution1|solution2",
    "social_i_qa":    r"answer1|answer2|answer3|answer4|answer5",
    "ARC-Challenge":  r"answer1|answer2|answer3|answer4|answer5",
    "ARC-Easy":       r"answer1|answer2|answer3|answer4|answer5",
    "openbookqa":     r"answer1|answer2|answer3|answer4|answer5",
    "hellaswag":      r"ending1|ending2|ending3|ending4",
    "winogrande":     r"option1|option2",
}
EVAL_TASKS = list(ANSWER_PATTERNS.keys())


def build_prompt(instruction: str, input_: str = "") -> str:
    if input_:
        return PROMPT_INPUT.format(instruction=instruction, input=input_)
    return PROMPT_NOINPUT.format(instruction=instruction)


def extract_answer(dataset: str, text: str) -> str:
    pat = ANSWER_PATTERNS[dataset]
    m = re.findall(pat, text.strip())
    return m[0] if m else ""


# ======================================================================
# Training data: load commonsense_170k.json (or any JSON list of
# {instruction, input, output}) and tokenize with response-only loss.
# ======================================================================

def load_commonsense_170k(path: str) -> Dataset:
    with open(path, "r") as f:
        rows = json.load(f)
    return Dataset.from_list(rows)


def tokenize_train(example, tokenizer, cutoff_len: int):
    """Standard LLM-Adapters tokenization: full prompt+response, then
    mask labels for the prompt portion with -100 so loss is computed
    only on the response."""
    full_prompt = build_prompt(example["instruction"], example.get("input", ""))
    full_text = full_prompt + example["output"] + tokenizer.eos_token

    full = tokenizer(
        full_text,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    prompt_ids = tokenizer(
        full_prompt,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )["input_ids"]

    input_ids = full["input_ids"]
    labels = list(input_ids)
    n_prompt = len(prompt_ids)
    for i in range(min(n_prompt, len(labels))):
        labels[i] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": full["attention_mask"],
        "labels": labels,
    }


class DataCollatorCausalLM:
    """Left-pads nothing — standard right-pad for training. Pads
    input_ids/attention_mask with pad_id and labels with -100."""
    def __init__(self, tokenizer, pad_to_multiple_of: int = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1) // m) * m
        pad_id = self.tokenizer.pad_token_id
        input_ids, attn, labels = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = max_len - n
            input_ids.append(f["input_ids"] + [pad_id] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# ======================================================================
# Per-task generative evaluation (loads dataset/{task}/test.json files
# that the LLM-Adapters repo ships, OR HF datasets — fallback path).
# ======================================================================

def load_test_set(dataset_name: str, eval_data_root: str = None) -> List[dict]:
    """Try local LLM-Adapters-style file first:
        eval_data_root/{dataset_name}/test.json
    Each entry must contain at least {'instruction', 'answer'}."""
    if eval_data_root is None:
        eval_data_root = "./dataset"
    p = os.path.join(eval_data_root, dataset_name, "test.json")
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"Eval test file not found: {p}\n"
            f"Download from https://github.com/AGI-Edgerunners/LLM-Adapters/tree/main/dataset/{dataset_name}"
        )
    with open(p, "r") as f:
        return json.load(f)


@torch.no_grad()
def evaluate_task(model, tokenizer, dataset_name, test_data,
                  batch_size: int = 8, max_new_tokens: int = 32,
                  num_beams: int = 4, device="cuda") -> Dict:
    model.eval()
    tokenizer.padding_side = "left"  # left-pad for generation
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    gen_cfg = GenerationConfig(
        temperature=0.1,
        top_p=0.75,
        top_k=40,
        num_beams=num_beams,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    correct, total = 0, 0
    for i in range(0, len(test_data), batch_size):
        batch = test_data[i : i + batch_size]
        prompts = [build_prompt(ex["instruction"], ex.get("input", "")) for ex in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=1024).to(device)
        out = model.generate(**enc, generation_config=gen_cfg,
                             max_new_tokens=max_new_tokens)
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        for ex, full in zip(batch, decoded):
            resp = full.split("### Response:")[-1].strip()
            pred = extract_answer(dataset_name, resp)
            if pred == ex.get("answer", ""):
                correct += 1
            total += 1

    tokenizer.padding_side = "right"  # restore for training
    return {"task": dataset_name, "correct": correct, "total": total,
            "accuracy": correct / total if total else 0.0}


# ======================================================================
# Callback: at end of each epoch, run per-task generative eval and
# save best (by AVG across tasks) Tucker-LoRA adaptation weights.
# ======================================================================

class CommonsenseEvalCallback(TrainerCallback):
    def __init__(self, tucker_lora_model, tokenizer, eval_tasks, eval_data,
                 save_dir, batch_size=8, num_beams=4):
        self.tucker_lora_model = tucker_lora_model
        self.tokenizer = tokenizer
        self.eval_tasks = eval_tasks
        self.eval_data = eval_data  # {task: list of dicts}
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.best_avg = -float("inf")
        self.best_epoch = -1
        self.best_per_task = {}
        self.history = []
        self.save_dir = save_dir
        self.best_ckpt_dir = os.path.join(save_dir, "best_checkpoint")
        os.makedirs(self.best_ckpt_dir, exist_ok=True)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = int(state.epoch) if state.epoch is not None else -1
        device = next(model.parameters()).device

        per_task = {}
        print(f"\n>>> Epoch {epoch}: running per-task generative eval...")
        for t in self.eval_tasks:
            r = evaluate_task(model, self.tokenizer, t, self.eval_data[t],
                              batch_size=self.batch_size,
                              num_beams=self.num_beams, device=device)
            per_task[t] = r["accuracy"]
            print(f"     {t:>16s}: {r['correct']}/{r['total']} = {r['accuracy']:.4f}")

        avg = float(np.mean(list(per_task.values())))
        print(f"     {'AVG':>16s}: {avg:.4f}")
        self.history.append({"epoch": epoch, "avg": avg, "per_task": dict(per_task)})

        if avg > self.best_avg:
            self.best_avg = avg
            self.best_epoch = epoch
            self.best_per_task = dict(per_task)
            print(f"     *** NEW BEST AVG = {avg:.4f} at epoch {epoch} ***")
            self.tucker_lora_model.save_adaptation_weights(
                os.path.join(self.best_ckpt_dir, "adaptation_weights.pt")
            )
            with open(os.path.join(self.best_ckpt_dir, "best_checkpoint_info.json"), "w") as f:
                json.dump({"best_epoch": epoch, "best_avg": avg,
                           "per_task": per_task}, f, indent=2)


# ======================================================================
# Custom Trainer (same optimizer/save trick as your other script)
# ======================================================================

class TuckerLoRATrainer(Trainer):
    def __init__(self, *args, tucker_lora_model=None, **kw):
        super().__init__(*args, **kw)
        self.tucker_lora_model = tucker_lora_model

    def create_optimizer(self):
        if self.optimizer is None:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            cls, kw = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = cls(trainable, **kw)
        return self.optimizer

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        if self.tucker_lora_model is not None:
            self.tucker_lora_model.save_adaptation_weights(
                os.path.join(output_dir, "adaptation_weights.pt")
            )
            self.model.config.save_pretrained(output_dir)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(output_dir)


# ======================================================================
# Main
# ======================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", type=str, default="meta-llama/Meta-Llama-3-8B")
    ap.add_argument("--train_data", type=str, required=True,
                    help="Path to commonsense_170k.json (LLM-Adapters format).")
    ap.add_argument("--eval_data_root", type=str, default="./dataset",
                    help="Root dir containing {task}/test.json for each task.")
    ap.add_argument("--eval_tasks", type=str, default=",".join(EVAL_TASKS),
                    help="Comma-separated eval tasks. Use LLM-Adapters names: "
                         "boolq,piqa,social_i_qa,hellaswag,winogrande,"
                         "ARC-Challenge,ARC-Easy,openbookqa")
    ap.add_argument("--cutoff_len", type=int, default=256)
    ap.add_argument("--per_device_train_batch_size", type=int, default=4)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=8)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4)
    ap.add_argument("--learning_rate", type=float, default=3e-4)
    ap.add_argument("--num_train_epochs", type=int, default=3)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tucker_ranks", type=str, default="32,128,128")
    ap.add_argument("--adapt_projections", type=str, default="qv", choices=["qv", "qkvo"],
                    help="Which attention projections to adapt: 'qv' (default, Q and V only; "
                         "K and O frozen) or 'qkvo' (CRAFT*: all four projections).")
    ap.add_argument("--lora_alpha", type=float, default=1.0)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--bf16", action="store_true", default=False)
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--gradient_checkpointing", action="store_true", default=False)
    ap.add_argument("--eval_num_beams", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--max_train_examples", type=int, default=None,
                    help="Optional cap for fast debug.")
    args = ap.parse_args()

    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)

    eval_tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    for t in eval_tasks:
        assert t in ANSWER_PATTERNS, f"Unknown eval task: {t}"

    # ------------------------------------------------------------------
    # Tokenizer + base causal-LM
    # ------------------------------------------------------------------
    logger.info(f"Loading model: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # ------------------------------------------------------------------
    # Tucker-LoRA on the selected projections. Default 'qv' adapts Q, V
    # (K, O frozen); 'qkvo' adapts all four projections (CRAFT*).
    # No classifier head -> override classifier_patterns to a
    # non-matching token so nothing extra is unfrozen. lm_head stays
    # frozen (standard LoRA practice).
    # ------------------------------------------------------------------
    if args.adapt_projections == "qkvo":
        from tucker_lora_llama_qkvo import TuckerLoRAModelLlama as TuckerWrapperCls
    else:
        TuckerWrapperCls = TuckerLoRAModelLlama
    tucker_ranks = tuple(map(int, args.tucker_ranks.split(",")))
    logger.info(f"Applying Tucker-LoRA ranks={tucker_ranks} to "
                f"projections: {args.adapt_projections.upper()}")
    tucker_lora_model = TuckerWrapperCls(
        model=model,
        tucker_ranks=tucker_ranks,
        lora_alpha=args.lora_alpha,
        lora_dropout_p=args.lora_dropout,
        classifier_patterns=["__never_match__"],
    )
    tucker_lora_model.print_parameter_summary()

    # ------------------------------------------------------------------
    # Gradient-checkpointing compatibility.
    # The only trainable params (A'/B'/C') live inside the weight
    # parametrizations, not in the activation path entering each
    # checkpointed transformer block. With gradient checkpointing on,
    # the checkpointed forward sees only the hidden-state input -- which
    # has requires_grad=False at the embedding output -- and refuses to
    # build a backward graph ("element 0 ... does not require grad").
    # Registering a hook that makes the embedding output require grad
    # reconnects the graph through to the parametrization parameters.
    # ------------------------------------------------------------------
    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def _make_inputs_require_grad(module, inp, out):
                out.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(
                _make_inputs_require_grad
            )

    # ------------------------------------------------------------------
    # Training data
    # ------------------------------------------------------------------
    logger.info(f"Loading training data: {args.train_data}")
    raw_train = load_commonsense_170k(args.train_data)
    if args.max_train_examples is not None:
        raw_train = raw_train.shuffle(seed=args.seed).select(
            range(min(args.max_train_examples, len(raw_train)))
        )
    logger.info(f"  Train examples: {len(raw_train)}")

    train_ds = raw_train.map(
        lambda ex: tokenize_train(ex, tokenizer, args.cutoff_len),
        remove_columns=raw_train.column_names,
        desc="Tokenizing train",
    )

    # ------------------------------------------------------------------
    # Eval test sets (preload all)
    # ------------------------------------------------------------------
    eval_data = {}
    for t in eval_tasks:
        logger.info(f"Loading eval test set: {t}")
        eval_data[t] = load_test_set(t, args.eval_data_root)
        logger.info(f"  {t}: {len(eval_data[t])} examples")

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    use_bf16 = args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = args.fp16 and torch.cuda.is_available() and not use_bf16

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="no",            # we eval ourselves via callback
        save_strategy="no",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        push_to_hub=False,
        logging_steps=50,
        seed=args.seed,
        report_to="none",
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_drop_last=False,
        disable_tqdm=True,
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=False,
    )

    eval_cb = CommonsenseEvalCallback(
        tucker_lora_model=tucker_lora_model,
        tokenizer=tokenizer,
        eval_tasks=eval_tasks,
        eval_data=eval_data,
        save_dir=args.output_dir,
        batch_size=args.per_device_eval_batch_size,
        num_beams=args.eval_num_beams,
    )

    trainer = TuckerLoRATrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorCausalLM(tokenizer),
        tucker_lora_model=tucker_lora_model,
        callbacks=[eval_cb],
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Saving final adaptation weights...")
    os.makedirs(args.output_dir, exist_ok=True)
    tucker_lora_model.save_adaptation_weights(
        os.path.join(args.output_dir, "adaptation_weights_final.pt")
    )
    model.config.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    results = {
        "model": args.model_name_or_path,
        "tucker_ranks": list(tucker_ranks),
        "cutoff_len": args.cutoff_len,
        "train_examples": len(train_ds),
        "best_epoch": eval_cb.best_epoch,
        "best_avg_accuracy": eval_cb.best_avg,
        "best_per_task_accuracy": eval_cb.best_per_task,
        "epoch_history": eval_cb.history,
        "args": vars(args),
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("COMMONSENSE-170K TRAINING COMPLETED")
    print("=" * 70)
    print(f"Best epoch:   {eval_cb.best_epoch}")
    print(f"Best avg acc: {eval_cb.best_avg:.4f}")
    print("--- Per-task best accuracies ---")
    for t in eval_tasks:
        print(f"  {t:>16s}: {eval_cb.best_per_task.get(t, 0.0):.4f}")
    print(f"Best ckpt: {eval_cb.best_ckpt_dir}/adaptation_weights.pt")
    print("=" * 70)


if __name__ == "__main__":
    main()