"""
kl_optimizer_mlx.py
====================
MLX-native implementation of KL-Shampoo from
"Understanding and Improving Shampoo via KL Minimization" (Lin et al., 2025).

Drop-in replacement for the Muon + SplitOptimizers pair in train.py.

USAGE — one line change in main():
    # Before:
    opt = SplitOptimizers(model, args)
    # After:
    from kl_optimizer_mlx import KLSplitOptimizers
    opt = KLSplitOptimizers(model, args)

The KLShampooMLX class has the same step() signature as Muon:
    step(params, grads, step, lr_mul) -> dict[str, mx.array]
so it can also be used standalone if you want to swap just the matrix optimizer.

Design notes
------------
* All preconditioner arithmetic runs in float32; gradient and parameter
  tensors use whatever dtype the model was built with (typically float32 or bfloat16).
* No @torch.compile or in-place ops — MLX's lazy graph evaluation handles fusion.
* mx.eval() is called explicitly after QR/eigh to flush those subgraphs before
  the results are reused as inputs in the next iteration.
* The step() method is purely functional with respect to model parameters:
  it returns updated param values rather than mutating them in place, exactly
  matching the Muon interface used by SplitOptimizers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

if TYPE_CHECKING:
    # Avoid a circular import at runtime; Hyperparameters is only used for typing.
    from train import Hyperparameters


# ==============================================================================
# PRIVATE HELPERS
# ==============================================================================

def _eigh_descending(A: mx.array) -> tuple[mx.array, mx.array]:
    """
    Full eigendecomposition of a symmetric matrix, returning results in
    *descending* eigenvalue order (largest first).

    Returns:
        Q  — eigenvectors as columns, shape (n, n)
        D  — eigenvalues,             shape (n,)  clamped to ≥ 1e-8
    """
    # MLX eigh is CPU-only — run on explicit CPU stream
    eigenvalues, Q = mx.linalg.eigh(A.astype(mx.float32), stream=mx.cpu)
    # Reverse to descending order (MLX has no mx.flip)
    eigenvalues = eigenvalues[::-1]
    Q           = Q[:, ::-1]
    # Clamp small/negative values to keep SPD invariant
    eigenvalues = mx.maximum(eigenvalues, 1e-8)
    return Q, eigenvalues


def _qr_power_iter(S: mx.array, Q: mx.array) -> mx.array:
    """
    One step of power iteration followed by QR orthogonalisation.

    Implements the infrequent eigenbasis refresh from Fig. 3 of the paper:
        Q_k ← qr(S_k · Q_k)

    Runs in float32; result is cast back to Q's original dtype.
    """
    # MLX QR is CPU-only — run on explicit CPU stream
    product = S.astype(mx.float32) @ Q.astype(mx.float32)
    Q_new, _ = mx.linalg.qr(product, stream=mx.cpu)
    return Q_new.astype(Q.dtype)


def _inv_sqrt_damped(
    D: mx.array,
    eps: float,
    clamping: bool,
    clamp_max: float,
) -> mx.array:
    """
    Compute 1 / (√D + ε) element-wise with optional upper clamping.

    Used in the preconditioning step:
        precond = Q @ diag(1/(√λ + ε)) @ Qᵀ

    The clamping guards against explosion when a Kronecker factor has
    near-zero eigenvalues (rare but possible early in training).
    """
    val = mx.array(1.0) / (mx.sqrt(mx.maximum(D, mx.array(0.0))) + eps)
    if clamping:
        val = mx.clip(val, a_min=None, a_max=clamp_max)
    return val


# ==============================================================================
# KL-SHAMPOO (MLX) — drop-in for Muon
# ==============================================================================

class KLShampooMLX:
    """
    KL-Shampoo for MLX, designed as a drop-in replacement for Muon.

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
        keys: list[str],
        params: dict[str, mx.array],
        args: "Hyperparameters",
        precondition_frequency: int = 10,
        shampoo_beta: float = -1.0,       # < 0 → use args.beta2
        using_clamping: bool = True,
        max_clamp_value: int = 4000,
        bias_correction: bool = True,
        weight_decay: float = 0.0,        # decoupled WD (0 = off, matching Muon default)
    ):
        self.keys               = keys
        self.args               = args
        self.precondition_freq  = precondition_frequency
        self.using_clamping     = using_clamping
        self.max_clamp_value    = float(max_clamp_value)
        self.bias_correction    = bias_correction
        self.weight_decay       = weight_decay
        self.shampoo_beta       = shampoo_beta if shampoo_beta >= 0.0 else args.beta2

        # Per-parameter state — all mx.array, all float32
        self.state: dict[str, dict] = {}
        for k in keys:
            p = params[k]
            if p.ndim != 2:
                raise ValueError(
                    f"KLShampooMLX only handles 2D parameters; "
                    f"'{k}' has shape {p.shape}."
                )
            d_a, d_b = int(p.shape[0]), int(p.shape[1])
            self.state[k] = {
                # Kronecker factor accumulators Sₐ (d_a×d_a) and S_b (d_b×d_b)
                # Initialise to small-multiple of identity so the first eigenvalue
                # estimate has a sane starting point before any gradient is seen.
                "GG_left":   mx.eye(d_a, dtype=mx.float32) * 1e-6,
                "GG_right":  mx.eye(d_b, dtype=mx.float32) * 1e-6,
                # Eigenbases — start at identity (no rotation)
                "Q_left":    mx.eye(d_a, dtype=mx.float32),
                "Q_right":   mx.eye(d_b, dtype=mx.float32),
                # Eigenvalues — start at 1 (no preconditioning) so early steps
                # behave like SGD with momentum until the preconditioner warms up.
                "D_left":    mx.ones((d_a,), dtype=mx.float32),
                "D_right":   mx.ones((d_b,), dtype=mx.float32),
                # Momentum buffer — matches parameter dtype
                "exp_avg":   mx.zeros(p.shape, dtype=mx.float32),
                # Inner step counter (bias correction, QR frequency)
                "t":         0,
                # Flags first call so we can bootstrap without taking a gradient step
                "initialized": False,
            }

    # ------------------------------------------------------------------

    def step(
        self,
        params: dict[str, mx.array],
        grads:  dict[str, mx.array],
        step:   int,
        lr_mul: float,
    ) -> dict[str, mx.array]:
        """
        Compute one KL-Shampoo update for all registered parameters.

        Returns a dict mapping parameter keys to their *new values* (not deltas),
        matching the interface expected by KLSplitOptimizers / SplitOptimizers.
        """
        beta1     = self.args.beta1
        beta2     = self.shampoo_beta
        eps       = self.args.adam_eps
        lr        = self.args.matrix_lr * lr_mul

        out: dict[str, mx.array] = {}

        for k in self.keys:
            p  = params[k]                           # (d_a, d_b), model dtype
            g  = grads[k].astype(mx.float32)         # float32 for all math
            st = self.state[k]

            # ── Bootstrap: first time we see this parameter ────────────────
            # Seed Sₐ, S_b with standard Shampoo outer products and run a
            # full eigendecomposition to get Q, D off to a good start.
            # We skip the gradient step so the model is not updated with a
            # preconditioner we haven't yet computed.
            if not st["initialized"]:
                d_a, d_b = g.shape
                st["GG_left"]  = (g @ g.T)   / float(d_b)
                st["GG_right"] = (g.T @ g)   / float(d_a)
                Q_l, D_l = _eigh_descending(st["GG_left"])
                Q_r, D_r = _eigh_descending(st["GG_right"])
                # Force evaluation: these will be used as inputs on the next
                # step, and we want them materialised rather than dangling lazy nodes.
                mx.eval(Q_l, D_l, Q_r, D_r)
                st.update(
                    Q_left=Q_l, D_left=D_l,
                    Q_right=Q_r, D_right=D_r,
                    initialized=True,
                )
                out[k] = p   # no update this step
                continue

            # ── Retrieve current state ─────────────────────────────────────
            st["t"] += 1
            t   = st["t"]
            Q_l = st["Q_left"]
            Q_r = st["Q_right"]
            D_l = st["D_left"]
            D_r = st["D_right"]
            d_a, d_b = int(g.shape[0]), int(g.shape[1])

            # Precompute inverse-sqrt eigenvalues (without damping — used only
            # for the factor update and eigenvalue estimation, not preconditioning).
            inv_sqrt_l = _inv_sqrt_damped(D_l, 0.0, self.using_clamping, self.max_clamp_value)
            inv_sqrt_r = _inv_sqrt_damped(D_r, 0.0, self.using_clamping, self.max_clamp_value)

            # ── Step 1: KL factor update (Eq. 4) ──────────────────────────
            # Sₐ update conditioned on S_b⁻¹:
            #   half_b = Diag(1/√λ_b) · Q_bᵀ · Gᵀ   shape: (d_b, d_a)
            #   mat_a  = half_b.T @ half_b = G · S_b⁻¹ · Gᵀ
            half_b = (Q_r.T @ g.T) * inv_sqrt_r[:, None]   # (d_b, d_a)
            mat_a  = half_b.T @ half_b                       # (d_a, d_a)

            # S_b update conditioned on Sₐ⁻¹:
            #   half_a = Diag(1/√λₐ) · QₐᵀG   shape: (d_a, d_b)
            #   mat_b  = half_a.T @ half_a = Gᵀ · Sₐ⁻¹ · G
            half_a = (Q_l.T @ g) * inv_sqrt_l[:, None]     # (d_a, d_b)
            mat_b  = half_a.T @ half_a                       # (d_b, d_b)

            new_GG_l = beta2 * st["GG_left"]  + (1.0 - beta2) / float(d_b) * mat_a
            new_GG_r = beta2 * st["GG_right"] + (1.0 - beta2) / float(d_a) * mat_b
            st["GG_left"]  = new_GG_l
            st["GG_right"] = new_GG_r

            # ── Step 2: Eigenvalue EMA (Claim 3 / Fig. 3) ─────────────────
            # Project gradient into both eigenbases simultaneously:
            #   diag_half[i,j] = (QₐᵀGQ_b)[i,j]
            diag_half = Q_l.T @ g @ Q_r    # (d_a, d_b)

            # λₐ estimate: (1/d_b) diag(QₐᵀG·S_b⁻¹·GᵀQₐ)
            #            = mean over d_b of (diag_half × 1/√λ_b)²
            ldiag = mx.mean((diag_half * inv_sqrt_r[None, :]) ** 2, axis=1)  # (d_a,)

            # λ_b estimate: (1/d_a) diag(Q_bᵀGᵀ·Sₐ⁻¹·G·Q_b)
            #             = mean over d_a of (diag_half × 1/√λₐ)²
            rdiag = mx.mean((diag_half * inv_sqrt_l[:, None]) ** 2, axis=0)  # (d_b,)

            new_D_l = beta2 * D_l + (1.0 - beta2) * ldiag
            new_D_r = beta2 * D_r + (1.0 - beta2) * rdiag
            # Clamp to keep eigenvalues positive (SPD invariant)
            new_D_l = mx.maximum(new_D_l, mx.array(1e-12))
            new_D_r = mx.maximum(new_D_r, mx.array(1e-12))
            st["D_left"]  = new_D_l
            st["D_right"] = new_D_r

            # ── Step 3: Eigenbasis QR refresh (every T steps) ─────────────
            if t % self.precondition_freq == 0:
                new_Q_l = _qr_power_iter(new_GG_l, Q_l)
                new_Q_r = _qr_power_iter(new_GG_r, Q_r)
                # Materialise before next iteration uses them as LHS of matmul.
                mx.eval(new_Q_l, new_Q_r)
                st["Q_left"]  = new_Q_l
                st["Q_right"] = new_Q_r
                Q_l, Q_r = new_Q_l, new_Q_r   # use fresh Q for this step's preconditioner

            # ── Step 4: Momentum EMA ───────────────────────────────────────
            new_exp_avg = beta1 * st["exp_avg"] + (1.0 - beta1) * g
            st["exp_avg"] = new_exp_avg

            m = new_exp_avg
            if self.bias_correction:
                bc = 1.0 - beta1 ** t
                m  = m / bc

            # ── Step 5: Preconditioned update ──────────────────────────────
            # Apply S^(-1/2) in factored form:
            #   update = Qₐ · diag(1/(√λₐ+ε)) · QₐᵀmQ_b · diag(1/(√λ_b+ε)) · Q_bᵀ

            # Damped inverse-sqrt for numerical stability during the actual step
            inv_sqrt_l_d = _inv_sqrt_damped(new_D_l, eps, self.using_clamping, self.max_clamp_value)
            inv_sqrt_r_d = _inv_sqrt_damped(new_D_r, eps, self.using_clamping, self.max_clamp_value)

            # Project momentum into eigenbasis, scale, project back
            m_proj  = Q_l.T @ m @ Q_r                                         # (d_a, d_b)
            precond = m_proj * inv_sqrt_l_d[:, None] * inv_sqrt_r_d[None, :]  # (d_a, d_b)
            update  = Q_l @ precond @ Q_r.T                                    # (d_a, d_b)

            # Optional decoupled weight decay
            if self.weight_decay > 0.0:
                p_f32 = p.astype(mx.float32)
                update = update + self.weight_decay * p_f32

            out[k] = (p - lr * update).astype(p.dtype)

        return out


# ==============================================================================
# KL-SPLIT OPTIMIZERS — drop-in for SplitOptimizers
# ==============================================================================

class KLSplitOptimizers:
    """
    Replaces SplitOptimizers in train.py, swapping Muon for KL-Shampoo.

    Parameter routing (identical to SplitOptimizers):
    ─────────────────────────────────────────────────
    • 2D block matrices (e.g. attention projections, MLP weights)
      → KLShampooMLX at matrix_lr
    • tok_emb.weight (tied embedding)
      → AdamW at tied_embed_lr
    • block scalars + skip weights (1D / control tensors)
      → AdamW at scalar_lr

    Drop-in usage:
        opt = KLSplitOptimizers(model, args)
        # opt.step(model, grads, step=step, lr_mul=lr_mul)  ← same signature
    """

    # These are re-exported so callers that imported CONTROL_TENSOR_NAME_PATTERNS
    # from train.py don't need a second import here.
    CONTROL_TENSOR_NAME_PATTERNS: tuple[str, ...] = (
        "attn_scale", "attn_scales", "mlp_scale", "mlp_scales",
        "resid_mix",  "resid_mixes",  "q_gain",
        "skip_weight", "skip_weights",
    )

    def __init__(
        self,
        model: nn.Module,
        args: "Hyperparameters",
        *,
        precondition_frequency: int = 10,
        shampoo_beta: float = -1.0,
        using_clamping: bool = True,
        max_clamp_value: int = 4000,
        bias_correction: bool = True,
    ):
        self.args = args
        params = dict(tree_flatten(model.parameters()))

        self.embed_key = "tok_emb.weight"

        # 2D block matrices (same set that Muon handled)
        self.matrix_keys = [
            k for k, p in params.items()
            if (k.startswith("blocks.")
                and p.ndim == 2
                and not any(pat in k for pat in self.CONTROL_TENSOR_NAME_PATTERNS))
        ]

        # 1D scalars + control tensors inside blocks
        self.scalar_keys = [
            k for k, p in params.items()
            if (k == "skip_weights"
                or (k.startswith("blocks.")
                    and (p.ndim < 2
                         or any(pat in k for pat in self.CONTROL_TENSOR_NAME_PATTERNS))))
        ]

        self.klshampoo = KLShampooMLX(
            keys=self.matrix_keys,
            params=params,
            args=args,
            precondition_frequency=precondition_frequency,
            shampoo_beta=shampoo_beta,
            using_clamping=using_clamping,
            max_clamp_value=max_clamp_value,
            bias_correction=bias_correction,
            weight_decay=0.0,  # Muon also has no WD; keep parity
        )

        self.adam_embed = optim.AdamW(
            learning_rate=args.tied_embed_lr,
            betas=[args.beta1, args.beta2],
            eps=args.adam_eps,
            bias_correction=True,
            weight_decay=args.weight_decay,
        )
        self.adam_scalar = optim.AdamW(
            learning_rate=args.scalar_lr,
            betas=[args.beta1, args.beta2],
            eps=args.adam_eps,
            bias_correction=True,
            weight_decay=args.weight_decay,
        )

    def step(
        self,
        model: nn.Module,
        grads_tree: dict,
        step: int,
        lr_mul: float,
    ) -> None:
        """
        Apply one optimiser step to the model in-place.

        Signature is identical to SplitOptimizers.step so the training loop
        needs no changes other than swapping the class name.
        """
        params = dict(tree_flatten(model.parameters()))
        grads  = dict(tree_flatten(grads_tree))
        updated = dict(params)

        # ── KL-Shampoo for 2D matrices ─────────────────────────────────────
        updated.update(
            self.klshampoo.step(params, grads, step=step, lr_mul=lr_mul)
        )

        # ── AdamW for tied embedding ───────────────────────────────────────
        self.adam_embed.learning_rate = self.args.tied_embed_lr * lr_mul
        updated.update(
            self.adam_embed.apply_gradients(
                {self.embed_key: grads[self.embed_key]},
                {self.embed_key: params[self.embed_key]},
            )
        )

        # ── AdamW for scalars + control tensors ───────────────────────────
        self.adam_scalar.learning_rate = self.args.scalar_lr * lr_mul
        updated.update(
            self.adam_scalar.apply_gradients(
                {k: grads[k] for k in self.scalar_keys},
                {k: params[k] for k in self.scalar_keys},
            )
        )

        model.update(tree_unflatten(list(updated.items())))
