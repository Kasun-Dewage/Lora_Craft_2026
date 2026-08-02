"""
CRAFT* variant: Tucker-LoRA applied to ALL FOUR attention projections
(Q, K, V, O), each stacked and decomposed as its own cross-layer tensor.

The default variant (tucker_lora_llama.py) adapts Q and V only, which is
the configuration used for most experiments in the paper. Select this
variant in the training script with:  --adapt_projections qkvo
"""

import math
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize

from tucker_lora_utils import (
    TuckerLoRAParametrization,
    tucker_decomposition_hosvd,
    tucker_reconstruct,
    tucker_reconstruct_slice,
    count_parameters,
)


class TuckerLoRAModelLlama:
    def __init__(
        self,
        model,
        tucker_ranks=(4, 16, 16),
        lora_alpha=1.0,
        lora_dropout_p=0.0,
        attention_patterns=None,
        classifier_patterns=None,
    ):
        self.model = model
        self.tucker_ranks = tucker_ranks
        self.lora_alpha = lora_alpha
        self.lora_dropout_p = lora_dropout_p

        if attention_patterns is None:
            attention_patterns = ["self_attn"]
        self.attention_patterns = attention_patterns

        if classifier_patterns is None:
            classifier_patterns = ["score"]
        self.classifier_patterns = classifier_patterns

        self.tucker_layers = []
        self.frozen_layers = []
        self.tucker_parametrizations = {}
        self.original_weights = {}

        self._apply_adaptations()

    def _apply_adaptations(self):
        attention_groups = self._group_attention_layers()

        for proj_type in ["query", "key", "value", "output"]:
            if attention_groups[proj_type]:
                self._apply_tucker_to_projection(attention_groups[proj_type], proj_type)

        self._freeze_non_attention_layers()
        self._setup_gradients()

        print(f"\n{'='*60}")
        print(f"Applied Tucker-LoRA to {len(self.tucker_layers)} projections (Q, K, V, O)")
        print(f"Frozen {len(self.frozen_layers)} layers (non-attention only)")
        print(f"Original weights are preserved exactly")
        print(f"Classifier head: UNFROZEN (trainable)")
        print(f"{'='*60}\n")

    def _group_attention_layers(self):
        groups = {"query": {}, "key": {}, "value": {}, "output": {}}

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                if any(p in name.lower() for p in self.attention_patterns):
                    if "q_proj" in name:
                        groups["query"][name] = module
                    elif "k_proj" in name:
                        groups["key"][name] = module
                    elif "v_proj" in name:
                        groups["value"][name] = module
                    elif "o_proj" in name:
                        groups["output"][name] = module

        for g, d in groups.items():
            print(f"  {g}: {len(d)} layers found")
        return groups

    def _apply_tucker_to_projection(self, layers_dict, proj_type):
        if not layers_dict:
            return

        sorted_names = sorted(layers_dict.keys())

        original_weights = {}
        for name in sorted_names:
            original_weights[name] = layers_dict[name].weight.data.clone().detach()

        weights = [original_weights[n] for n in sorted_names]
        stacked_weights = torch.stack(weights, dim=0)

        tucker_lora = TuckerLoRAParametrization(
            stacked_weights,
            self.tucker_ranks,
            self.lora_dropout_p,
            self.lora_alpha,
        )

        device = next(self.model.parameters()).device
        tucker_lora = tucker_lora.to(device)

        self.tucker_parametrizations[proj_type] = tucker_lora
        self.original_weights[proj_type] = original_weights

        del stacked_weights
        del weights

        for i, name in enumerate(sorted_names):
            module = layers_dict[name]

            class _Wrapper(nn.Module):
                def __init__(self, tucker_param, layer_idx):
                    super().__init__()
                    self.tucker = tucker_param
                    self.layer_idx = layer_idx

                def forward(self, weight):
                    # tucker factors run in float32; cast back to the
                    # layer's original dtype (e.g. bfloat16) for the forward pass.
                    out = self.tucker.get_layer_weight(self.layer_idx)
                    return out.to(weight.dtype)

            wrapper = _Wrapper(tucker_lora, i)
            parametrize.register_parametrization(module, "weight", wrapper)
            self.tucker_layers.append(f"{name} ({proj_type})")

    def _freeze_projection(self, layers_dict, proj_type):
        for name, module in layers_dict.items():
            for param in module.parameters():
                param.requires_grad = False
            self.frozen_layers.append(f"{name} ({proj_type})")

    def _freeze_non_attention_layers(self):
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                is_attn = any(p in name.lower() for p in self.attention_patterns)
                if not is_attn:
                    for param in module.parameters():
                        param.requires_grad = False
                    self.frozen_layers.append(f"{name} (non-attention)")

    def _setup_gradients(self):
        for param in self.model.parameters():
            param.requires_grad = False

        for tucker_param in self.tucker_parametrizations.values():
            tucker_param.A_prime.requires_grad = True
            tucker_param.B_prime.requires_grad = True
            tucker_param.C_prime.requires_grad = True

        classifier_unfrozen = []
        for name, module in self.model.named_modules():
            is_classifier = any(p in name.lower() for p in self.classifier_patterns)
            if is_classifier:
                for param_name, param in module.named_parameters(recurse=False):
                    if not param.requires_grad:
                        param.requires_grad = True
                        classifier_unfrozen.append(f"{name}.{param_name}")

        if classifier_unfrozen:
            print(f"\nUnfroze classifier head parameters:")
            for p_name in classifier_unfrozen:
                print(f"  - {p_name}")
        else:
            print("\nWARNING: No classifier head parameters found to unfreeze!")
            print(f"  Searched for patterns: {self.classifier_patterns}")
            print(f"  Available top-level modules: {[n for n, _ in self.model.named_children()]}")

    def get_trainable_parameters(self):
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def verify_weight_preservation(self, tolerance=1e-6):
        print("\n" + "=" * 60)
        print("VERIFYING WEIGHT PRESERVATION")
        print("=" * 60)
        all_ok = True
        for proj_type, tucker in self.tucker_parametrizations.items():
            with torch.no_grad():
                bak_A = tucker.A_prime.clone()
                bak_B = tucker.B_prime.clone()
                bak_C = tucker.C_prime.clone()
                tucker.A_prime.data = torch.eye(tucker.tucker_ranks[0], device=tucker.A_prime.device)
                tucker.B_prime.data = torch.eye(tucker.tucker_ranks[1], device=tucker.B_prime.device)
                tucker.C_prime.data = torch.eye(tucker.tucker_ranks[2], device=tucker.C_prime.device)

                max_diff = 0.0
                for i in range(tucker.n_layers):
                    W_current = tucker.get_layer_weight(i)
                    W_orig = tucker.get_original_weight(i)
                    diff = (W_current - W_orig).abs().max().item()
                    if diff > max_diff:
                        max_diff = diff

                status = "PASSED" if max_diff <= tolerance else "FAILED"
                if max_diff > tolerance:
                    all_ok = False
                print(f"  {proj_type}: max diff = {max_diff:.2e} ({status})")
                tucker.A_prime.data = bak_A
                tucker.B_prime.data = bak_B
                tucker.C_prime.data = bak_C
        print("=" * 60)
        return all_ok

    def count_parameters(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        tucker_params = 0
        for tucker in self.tucker_parametrizations.values():
            tucker_params += tucker.A_prime.numel() + tucker.B_prime.numel() + tucker.C_prime.numel()
        classifier_params = 0
        for name, module in self.model.named_modules():
            if any(p in name.lower() for p in self.classifier_patterns):
                for param in module.parameters(recurse=False):
                    if param.requires_grad:
                        classifier_params += param.numel()
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "tucker_lora": tucker_params,
            "classifier_head": classifier_params,
            "percentage": (trainable / total * 100) if total > 0 else 0,
        }

    def print_parameter_summary(self):
        params = self.count_parameters()
        print("\n" + "=" * 60)
        print("PARAMETER SUMMARY")
        print("=" * 60)
        print(f"Total parameters:      {params['total']:,}")
        print(f"Trainable parameters:  {params['trainable']:,}")
        print(f"  - Tucker-LoRA:       {params['tucker_lora']:,}")
        print(f"  - Classifier head:   {params['classifier_head']:,}")
        print(f"Frozen parameters:     {params['frozen']:,}")
        print(f"Trainable percentage:  {params['percentage']:.4f}%")
        print(f"\nTucker ranks: {self.tucker_ranks}")
        print(f"Tucker-LoRA applied to: Q, K, V, O")
        print("=" * 60)

    def get_adaptation_magnitude(self):
        magnitudes = {}
        for proj_type, tucker in self.tucker_parametrizations.items():
            max_val = 0.0
            sum_abs = 0.0
            sum_sq = 0.0
            count = 0
            for i in range(tucker.n_layers):
                delta = tucker.get_adaptation_delta_layer(i)
                max_val = max(max_val, delta.abs().max().item())
                sum_abs += delta.abs().sum().item()
                sum_sq += (delta * delta).sum().item()
                count += delta.numel()
            magnitudes[proj_type] = {
                "max": max_val,
                "mean": sum_abs / count if count > 0 else 0.0,
                "norm": math.sqrt(sum_sq),
            }
        return magnitudes

    def save_adaptation_weights(self, path):
        state_dict = {}
        for proj_type, tucker in self.tucker_parametrizations.items():
            state_dict[f"tucker_{proj_type}_A_prime"] = tucker.A_prime.data
            state_dict[f"tucker_{proj_type}_B_prime"] = tucker.B_prime.data
            state_dict[f"tucker_{proj_type}_C_prime"] = tucker.C_prime.data
        classifier_state = {}
        for name, module in self.model.named_modules():
            if any(p in name.lower() for p in self.classifier_patterns):
                for pn, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        classifier_state[f"classifier_{name}.{pn}"] = param.data
        state_dict["classifier_head"] = classifier_state
        state_dict["config"] = {
            "tucker_ranks": self.tucker_ranks,
            "lora_alpha": self.lora_alpha,
            "lora_dropout_p": self.lora_dropout_p,
        }
        torch.save(state_dict, path)
        print(f"Saved adaptation weights to {path}")

    def load_adaptation_weights(self, path):
        state_dict = torch.load(path, map_location="cpu")
        for proj_type, tucker in self.tucker_parametrizations.items():
            if f"tucker_{proj_type}_A_prime" in state_dict:
                tucker.A_prime.data = state_dict[f"tucker_{proj_type}_A_prime"]
                tucker.B_prime.data = state_dict[f"tucker_{proj_type}_B_prime"]
                tucker.C_prime.data = state_dict[f"tucker_{proj_type}_C_prime"]
        if "classifier_head" in state_dict:
            cs = state_dict["classifier_head"]
            for name, module in self.model.named_modules():
                if any(p in name.lower() for p in self.classifier_patterns):
                    for pn, param in module.named_parameters(recurse=False):
                        key = f"classifier_{name}.{pn}"
                        if key in cs:
                            param.data = cs[key]
        print(f"Loaded adaptation weights from {path}")
