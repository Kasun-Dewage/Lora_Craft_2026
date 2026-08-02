import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from typing import Tuple, List, Optional, Dict, Any
import math


def tucker_decomposition_hosvd(tensor: torch.Tensor, ranks: Tuple[int, int, int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # SVD is not implemented for BFloat16 (and is unstable in FP16) on CPU/GPU,
    # so do the whole decomposition in float32 and cast the factors back.
    orig_dtype = tensor.dtype
    tensor = tensor.float()

    n_layers, d_out, d_in = tensor.shape
    r1, r2, r3 = ranks

    tensor_1 = tensor.reshape(n_layers, d_out * d_in)
    U1, _, _ = torch.linalg.svd(tensor_1, full_matrices=False)
    A = U1[:, :r1]

    tensor_2 = tensor.permute(1, 0, 2).reshape(d_out, n_layers * d_in)
    U2, _, _ = torch.linalg.svd(tensor_2, full_matrices=False)
    B = U2[:, :r2]

    tensor_3 = tensor.permute(2, 0, 1).reshape(d_in, n_layers * d_out)
    U3, _, _ = torch.linalg.svd(tensor_3, full_matrices=False)
    C = U3[:, :r3]

    G = torch.einsum('ijk,ia,jb,kc->abc', tensor, A, B, C)

    return (
        G.to(orig_dtype),
        A.to(orig_dtype),
        B.to(orig_dtype),
        C.to(orig_dtype),
    )


def tucker_reconstruct(G: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return torch.einsum('abc,ia,jb,kc->ijk', G, A, B, C)


def tucker_reconstruct_slice(G: torch.Tensor, A_row: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    core_i = torch.einsum('abc,a->bc', G, A_row)
    tmp = core_i @ C.t()
    return B @ tmp


class TuckerLoRAParametrization(nn.Module):
    def __init__(self, stacked_weights: torch.Tensor, tucker_ranks: Tuple[int, int, int],
                 lora_dropout_p: float = 0.0, lora_alpha: float = 1.0):
        super().__init__()

        self.tensor_shape = stacked_weights.shape
        self.tucker_ranks = tucker_ranks
        self.lora_alpha = lora_alpha
        self.lora_dropout_p = lora_dropout_p

        n_layers, d_out, d_in = self.tensor_shape
        r1, r2, r3 = tucker_ranks

        # Run the adaptation in float32 for numerical stability of the
        # SVD-derived factors. The wrapped layer casts the reconstructed
        # weight back to the model dtype in get_layer_weight().
        self.compute_dtype = torch.float32
        stacked_weights = stacked_weights.to(self.compute_dtype)

        with torch.no_grad():
            G, A, B, C = tucker_decomposition_hosvd(stacked_weights, tucker_ranks)
            G = G.to(self.compute_dtype)
            A = A.to(self.compute_dtype)
            B = B.to(self.compute_dtype)
            C = C.to(self.compute_dtype)

        self.register_buffer('G', G)
        self.register_buffer('A', A)
        self.register_buffer('B', B)
        self.register_buffer('C', C)

        self.A_prime = nn.Parameter(torch.eye(r1, dtype=self.compute_dtype))
        self.B_prime = nn.Parameter(torch.eye(r2, dtype=self.compute_dtype))
        self.C_prime = nn.Parameter(torch.eye(r3, dtype=self.compute_dtype))

        with torch.no_grad():
            self.A_prime.data += 0.001 * torch.randn_like(self.A_prime)
            self.B_prime.data += 0.001 * torch.randn_like(self.B_prime)
            self.C_prime.data += 0.001 * torch.randn_like(self.C_prime)

        self.lora_dropout = nn.Dropout(p=lora_dropout_p) if lora_dropout_p > 0 else nn.Identity()

        with torch.no_grad():
            for i in range(n_layers):
                init_slice = tucker_reconstruct_slice(G, A[i], B, C)
                residual_i = stacked_weights[i] - init_slice
                self.register_buffer(f'W_residual_{i}', residual_i.clone())

        self.n_layers = n_layers
        self.enabled = True

    def get_layer_weight(self, layer_idx: int) -> torch.Tensor:
        W_res = getattr(self, f'W_residual_{layer_idx}')

        if not self.enabled:
            init_slice = tucker_reconstruct_slice(self.G, self.A[layer_idx], self.B, self.C)
            return W_res + init_slice

        A_adapted = self.A @ self.lora_dropout(self.A_prime)
        B_adapted = self.B @ self.lora_dropout(self.B_prime)
        C_adapted = self.C @ self.lora_dropout(self.C_prime)

        cur_i = tucker_reconstruct_slice(self.G, A_adapted[layer_idx], B_adapted, C_adapted)

        if self.lora_alpha != 1.0:
            init_i = tucker_reconstruct_slice(self.G, self.A[layer_idx], self.B, self.C)
            delta = self.lora_alpha * (cur_i - init_i)
            return W_res + init_i + delta

        return W_res + cur_i

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Use get_layer_weight(layer_idx) instead of forward().")

    def get_adaptation_delta_layer(self, layer_idx: int) -> torch.Tensor:
        with torch.no_grad():
            W_res = getattr(self, f'W_residual_{layer_idx}')
            W_orig_i = W_res + tucker_reconstruct_slice(self.G, self.A[layer_idx], self.B, self.C)
            W_cur_i = self.get_layer_weight(layer_idx)
            return W_cur_i - W_orig_i

    def get_original_weight(self, layer_idx: int) -> torch.Tensor:
        W_res = getattr(self, f'W_residual_{layer_idx}')
        init_slice = tucker_reconstruct_slice(self.G, self.A[layer_idx], self.B, self.C)
        return W_res + init_slice


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': frozen_params,
    }
