"""
kl_optimizer.py
===============
PyTorch/CUDA implementation of KL-Shampoo from
"Understanding and Improving Shampoo via KL Minimization" (Lin et al., 2025).

Drop-in replacement for the Muon + SplitOptimizers pair in train_gpt_testing.py.

USAGE — one line change in main():
    # Before:
    optimizer_muon = Muon(matrix_params, ...)
    # After:
    from kl_optimizer import KLSplitOptimizers
    opt = KLSplitOptimizers(base_model, args, device)

Design notes
------------
* All preconditioner arithmetic runs in float32; gradient and parameter
  tensors use whatever dtype the model was built with (typically bfloat16).
* torch.linalg.eigh and torch.linalg.qr run natively on CUDA — no CPU
  fallback needed (unlike the MLX version).
* The step() method updates parameters in-place, matching the standard
  PyTorch optimizer interface.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from train_gpt_testing import Hyperparameters


# ==============================================================================
# PRIVATE HELPERS
# ==============================================================================

def _eigh_descending(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Full eigendecomposition of a symmetric matrix, returning results in
    *descending* eigenvalue order (largest first).

    Returns:
        Q  — eigenvectors as columns, shape (n, n)
        D  — eigenvalues,             shape (n,)  clamped to ≥ 1e-8
    """
    eigenvalues, Q = torch.linalg.eigh(A.float())
    # Reverse to descending order
    eigenvalues = eigenvalues.flip(0)
    Q = Q.flip(1)
    # Clamp small/negative values to keep SPD invariant
    eigenvalues = eigenvalues.clamp(min=1e-8)
    return Q, eigenvalues


def _qr_power_iter(S: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """
    One step of power iteration followed by QR orthogonalisation.

    Implements the infrequent eigenbasis refresh from Fig. 3 of the paper:
        Q_k ← qr(S_k · Q_k)
    """
    product = S.float() @ Q.float()
    Q_new, _ = torch.linalg.qr(product)
    return Q_new.to(dtype=Q.dtype)


def _inv_sqrt_damped(
    D: torch.Tensor,
    eps: float,
    clamping: bool,
    clamp_max: float,
) -> torch.Tensor:
    """
    Compute 1 / (√D + ε) element-wise with optional upper clamping.

    Used in the preconditioning step:
        precond = Q @ diag(1/(√λ + ε)) @ Qᵀ
    """
    val = 1.0 / (torch.sqrt(D.clamp(min=0.0)) + eps)
    if clamping:
        val = val.clamp(max=clamp_max)
    return val


# ==============================================================================
# KL-SHAMPOO (PyTorch/CUDA) — drop-in for Muon
# ==============================================================================

class KLShampooPyTorch:
    """
    KL-Shampoo for PyTorch, designed as a drop-in replacement for Muon.

    Applies to 2D matrix parameters only (same scope as Muon). Embeddings
    and scalar / control parameters continue to use AdamW through
    KLSplitOptimizers.

    Algorithm (per parameter):
    ─────────────────────────
    Every step:
      1. KL factor update (Eq. 4):
           Sₐ ← β·Sₐ + (1-β)/d_b · G·S_b⁻¹·Gᵀ
           S_b ← β·S_b + (1-β)/d_a · Gᵀ·Sₐ⁻¹·G
      2. Eigenvalue EMA (Claim 3 / Fig. 3):
           λₐ ← β·λₐ + (1-β)·(1/d_b) diag(QₐᵀG·S_b⁻¹·GᵀQₐ)
           λ_b ← β·λ_b + (1-β)·(1/d_a) diag(Q_bᵀGᵀ·Sₐ⁻¹·G·Q_b)
      3. Momentum EMA:
           m ← β₁·m + (1-β₁)·g
      4. Preconditioned update:
           θ ← θ - lr · Qₐ · diag(1/(√λₐ+ε)) · Qₐᵀ · m · Q_b · diag(1/(√λ_b+ε)) · Q_bᵀ

    Every precondition_frequency steps (additionally):
      5. Eigenbasis QR refresh:
           Q_k ← qr(S_k · Q_k)
    """

    def __init__(
        self,
        params: list[tuple[str, nn.Parameter]],
        args: "Hyperparameters",
        device: torch.device,
        precondition_frequency: int = 10,
        shampoo_beta: float = -1.0,       # < 0 → use args.beta2
        using_clamping: bool = True,
        max_clamp_value: int = 4000,
        bias_correction: bool = True,
        weight_decay: float = 0.0,        # decoupled WD (0 = off, matching Muon default)
    ):
        self.params = params  # list of (name, nn.Parameter)
        self.args = args
        self.device = device
        self.precondition_freq = precondition_frequency
        self.using_clamping = using_clamping
        self.max_clamp_value = float(max_clamp_value)
        self.bias_correction = bias_correction
        self.weight_decay = weight_decay
        self.shampoo_beta = shampoo_beta if shampoo_beta >= 0.0 else args.beta2

        # Per-parameter state — all torch.Tensor, all float32, on device
        self.state: dict[str, dict] = {}
        for name, p in params:
            if p.ndim != 2:
                raise ValueError(
                    f"KLShampooPyTorch only handles 2D parameters; "
                    f"'{name}' has shape {tuple(p.shape)}."
                )
            d_a, d_b = p.shape[0], p.shape[1]
            self.state[name] = {
                # Kronecker factor accumulators Sₐ (d_a×d_a) and S_b (d_b×d_b)
                "GG_left":   torch.eye(d_a, device=device, dtype=torch.float32) * 1e-6,
                "GG_right":  torch.eye(d_b, device=device, dtype=torch.float32) * 1e-6,
                # Eigenbases — start at identity (no rotation)
                "Q_left":    torch.eye(d_a, device=device, dtype=torch.float32),
                "Q_right":   torch.eye(d_b, device=device, dtype=torch.float32),
                # Eigenvalues — start at 1 (no preconditioning)
                "D_left":    torch.ones(d_a, device=device, dtype=torch.float32),
                "D_right":   torch.ones(d_b, device=device, dtype=torch.float32),
                # Momentum buffer
                "exp_avg":   torch.zeros(d_a, d_b, device=device, dtype=torch.float32),
                # Inner step counter
                "t":         0,
                # First-call flag
                "initialized": False,
            }

    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self, step: int, lr_mul: float) -> None:
        """
        Compute one KL-Shampoo update for all registered parameters in-place.
        """
        beta1     = self.args.beta1
        beta2     = self.shampoo_beta
        eps       = self.args.adam_eps
        lr        = self.args.matrix_lr * lr_mul

        for name, p in self.params:
            if p.grad is None:
                continue
            g  = p.grad.float()  # float32 for all math
            st = self.state[name]

            # ── Bootstrap: first time we see this parameter ────────────────
            if not st["initialized"]:
                d_a, d_b = g.shape
                st["GG_left"]  = (g @ g.T)  / float(d_b)
                st["GG_right"] = (g.T @ g)  / float(d_a)
                Q_l, D_l = _eigh_descending(st["GG_left"])
                Q_r, D_r = _eigh_descending(st["GG_right"])
                st.update(
                    Q_left=Q_l, D_left=D_l,
                    Q_right=Q_r, D_right=D_r,
                    initialized=True,
                )
                continue  # no update this step

            # ── Retrieve current state ─────────────────────────────────────
            st["t"] += 1
            t   = st["t"]
            Q_l = st["Q_left"]
            Q_r = st["Q_right"]
            D_l = st["D_left"]
            D_r = st["D_right"]
            d_a, d_b = g.shape[0], g.shape[1]

            # Precompute inverse-sqrt eigenvalues (without damping)
            inv_sqrt_l = _inv_sqrt_damped(D_l, 0.0, self.using_clamping, self.max_clamp_value)
            inv_sqrt_r = _inv_sqrt_damped(D_r, 0.0, self.using_clamping, self.max_clamp_value)

            # ── Step 1: KL factor update (Eq. 4) ──────────────────────────
            half_b = (Q_r.T @ g.T) * inv_sqrt_r[:, None]   # (d_b, d_a)
            mat_a  = half_b.T @ half_b                       # (d_a, d_a)

            half_a = (Q_l.T @ g) * inv_sqrt_l[:, None]     # (d_a, d_b)
            mat_b  = half_a.T @ half_a                       # (d_b, d_b)

            new_GG_l = beta2 * st["GG_left"]  + (1.0 - beta2) / float(d_b) * mat_a
            new_GG_r = beta2 * st["GG_right"] + (1.0 - beta2) / float(d_a) * mat_b
            st["GG_left"]  = new_GG_l
            st["GG_right"] = new_GG_r

            # ── Step 2: Eigenvalue EMA (Claim 3 / Fig. 3) ─────────────────
            diag_half = Q_l.T @ g @ Q_r    # (d_a, d_b)

            ldiag = torch.mean((diag_half * inv_sqrt_r[None, :]) ** 2, dim=1)  # (d_a,)
            rdiag = torch.mean((diag_half * inv_sqrt_l[:, None]) ** 2, dim=0)  # (d_b,)

            new_D_l = beta2 * D_l + (1.0 - beta2) * ldiag
            new_D_r = beta2 * D_r + (1.0 - beta2) * rdiag
            new_D_l = new_D_l.clamp(min=1e-12)
            new_D_r = new_D_r.clamp(min=1e-12)
            st["D_left"]  = new_D_l
            st["D_right"] = new_D_r

            # ── Step 3: Eigenbasis QR refresh (every T steps) ─────────────
            if t % self.precondition_freq == 0:
                new_Q_l = _qr_power_iter(new_GG_l, Q_l)
                new_Q_r = _qr_power_iter(new_GG_r, Q_r)
                st["Q_left"]  = new_Q_l
                st["Q_right"] = new_Q_r
                Q_l, Q_r = new_Q_l, new_Q_r

            # ── Step 4: Momentum EMA ───────────────────────────────────────
            new_exp_avg = beta1 * st["exp_avg"] + (1.0 - beta1) * g
            st["exp_avg"] = new_exp_avg

            m = new_exp_avg
            if self.bias_correction:
                bc = 1.0 - beta1 ** t
                m  = m / bc

            # ── Step 5: Preconditioned update ──────────────────────────────
            inv_sqrt_l_d = _inv_sqrt_damped(new_D_l, eps, self.using_clamping, self.max_clamp_value)
            inv_sqrt_r_d = _inv_sqrt_damped(new_D_r, eps, self.using_clamping, self.max_clamp_value)

            m_proj  = Q_l.T @ m @ Q_r                                         # (d_a, d_b)
            precond = m_proj * inv_sqrt_l_d[:, None] * inv_sqrt_r_d[None, :]  # (d_a, d_b)
            update  = Q_l @ precond @ Q_r.T                                    # (d_a, d_b)

            # Optional decoupled weight decay
            if self.weight_decay > 0.0:
                update = update + self.weight_decay * p.float()

            p.data.copy_((p.float() - lr * update).to(dtype=p.dtype))


# ==============================================================================
# KL-SPLIT OPTIMIZERS — drop-in for SplitOptimizers
# ==============================================================================

class KLSplitOptimizers:
    """
    Replaces the Muon + Adam combo in train_gpt_testing.py, swapping Muon for KL-Shampoo.

    Parameter routing (identical to SplitOptimizers):
    ─────────────────────────────────────────────────
    • 2D block matrices (e.g. attention projections, MLP weights)
      → KLShampooPyTorch at matrix_lr
    • tok_emb.weight (tied embedding)
      → Adam at tied_embed_lr
    • lm_head.weight (untied head, if present)
      → Adam at head_lr
    • block scalars + skip weights (1D / control tensors)
      → Adam at scalar_lr

    Drop-in usage:
        opt = KLSplitOptimizers(base_model, args, device)
        # In training loop:
        opt.zero_grad()
        loss.backward()
        opt.step(step=step, lr_mul=lr_mul)
    """

    CONTROL_TENSOR_NAME_PATTERNS: tuple[str, ...] = (
        "attn_scale", "attn_scales", "mlp_scale", "mlp_scales",
        "resid_mix",  "resid_mixes",  "q_gain",
        "skip_weight", "skip_weights",
    )

    def __init__(
        self,
        model: nn.Module,
        args: "Hyperparameters",
        device: torch.device,
        *,
        precondition_frequency: int = 10,
        shampoo_beta: float = -1.0,
        using_clamping: bool = True,
        max_clamp_value: int = 4000,
        bias_correction: bool = True,
    ):
        self.args = args
        self.device = device

        # Collect named parameters from blocks
        block_named_params = list(model.blocks.named_parameters())

        # 2D block matrices (same set that Muon handled)
        matrix_params = [
            (f"blocks.{name}", p)
            for name, p in block_named_params
            if (p.ndim == 2
                and not any(pat in name for pat in self.CONTROL_TENSOR_NAME_PATTERNS))
        ]
        self.matrix_param_names = [name for name, _ in matrix_params]

        # 1D scalars + control tensors inside blocks
        scalar_params = [
            p for name, p in block_named_params
            if (p.ndim < 2
                or any(pat in name for pat in self.CONTROL_TENSOR_NAME_PATTERNS))
        ]
        if model.skip_weights.numel() > 0:
            scalar_params.append(model.skip_weights)

        self.klshampoo = KLShampooPyTorch(
            params=matrix_params,
            args=args,
            device=device,
            precondition_frequency=precondition_frequency,
            shampoo_beta=shampoo_beta,
            using_clamping=using_clamping,
            max_clamp_value=max_clamp_value,
            bias_correction=bias_correction,
            weight_decay=0.0,  # Muon also has no WD; keep parity
        )

        # Adam for tied embedding
        token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
        self.optimizer_tok = torch.optim.Adam(
            [{"params": [model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            fused=True,
        )

        # Adam for scalars
        self.optimizer_scalar = torch.optim.Adam(
            [{"params": scalar_params, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            fused=True,
        )

        # Adam for untied head (if exists)
        self.optimizer_head = None
        if hasattr(model, 'lm_head') and model.lm_head is not None:
            self.optimizer_head = torch.optim.Adam(
                [{"params": [model.lm_head.weight], "lr": args.head_lr, "base_lr": args.head_lr}],
                betas=(args.beta1, args.beta2),
                eps=args.adam_eps,
                fused=True,
            )

        self._all_optimizers = [self.optimizer_tok, self.optimizer_scalar]
        if self.optimizer_head is not None:
            self._all_optimizers.append(self.optimizer_head)

    def zero_grad(self) -> None:
        for opt in self._all_optimizers:
            opt.zero_grad(set_to_none=True)
        # Also zero KL-Shampoo matrix params — they're not registered with any Adam
        for _, p in self.klshampoo.params:
            p.grad = None

    def step(self, step: int, lr_mul: float) -> None:
        """Apply one optimiser step. Call after loss.backward()."""
        # Scale LR for Adam optimizers
        for opt in self._all_optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * lr_mul

        # KL-Shampoo for 2D matrices
        self.klshampoo.step(step=step, lr_mul=lr_mul)

        # Adam for embeddings, scalars, head
        for opt in self._all_optimizers:
            opt.step()
