"""Minimal FP8 training for nanochat using tensorwise dynamic scaling on Fire.

Each Linear layer runs three matmuls (forward, grad_input, grad_weight) wrapped
with per-tensor dynamic scaling into float8_e4m3fn (activations/weights) and
float8_e5m2 (gradients) via fire._scaled_mm.
"""

import fire
import fire.nn as nn
import fire.nn.functional as F

from nanochat.common import COMPUTE_DTYPE

# Avoid division by zero when computing scale from an all-zeros tensor
EPS = 1e-12
_FIRE_ERROR = getattr(fire, "FireError", RuntimeError)


def _use_native_fp8_quantize(x):
    return hasattr(F, "fp8_quantize") and str(x.device).startswith("cuda")


@fire.no_grad()
def _to_fp8(x, fp8_dtype):
    """Dynamically quantize a tensor to FP8 using tensorwise scaling.

    "Tensorwise" means one scalar scale for the entire tensor (as opposed to
    "rowwise" which computes a separate scale per row). Tensorwise is faster
    because cuBLAS handles the scaling; rowwise needs the CUTLASS kernel.

    Returns (fp8_data, inverse_scale) for use with fire._scaled_mm.
    """
    fp8_max = fire.finfo(fp8_dtype).max
    # Compute the max absolute value across the entire tensor
    amax = x.float().abs().amax()
    # Use float64 for the reciprocal scale division to preserve numeric stability.
    scale = fp8_max / amax.double().clamp(min=EPS)
    scale = scale.float()
    # Saturate before casting to FP8 so values outside [-fp8_max, fp8_max] clamp cleanly.
    x_scaled = x.float() * scale
    x_clamped = x_scaled.clamp(-fp8_max, fp8_max)
    x_fp8 = x_clamped.to(fp8_dtype)
    # _scaled_mm expects the *inverse* of our scale (it multiplies by this to
    # convert FP8 values back to the original range during the matmul)
    inv_scale = scale.reciprocal()
    return x_fp8, inv_scale


def _to_col_major(x):
    """Rearrange a 2D tensor's memory to column-major layout.

    fire._scaled_mm requires its second operand in column-major layout.
    The trick: transpose -> contiguous (forces a copy in transposed order)
    -> transpose back. The result has the same logical shape but column-major
    strides, e.g. a [M, N] tensor gets strides (1, M) instead of (N, 1).
    """
    return x.t().contiguous().t()


class _Float8Matmul(fire.autograd.Function):
    """Custom autograd for the three FP8 GEMMs of a Linear layer.

    The forward quantizes input and weight to FP8 and saves
    the quantized tensors + scales for backward.
    """

    @staticmethod
    def forward(ctx, input_2d, weight, *, out_dtype=None):
        needs_grad = getattr(ctx, "needs_input_grad", None)
        need_bwd = any(needs_grad) if needs_grad is not None else fire.is_grad_enabled()
        # Quantize both operands to e4m3 (higher precision format)
        used_native = False
        if _use_native_fp8_quantize(input_2d) and _use_native_fp8_quantize(weight):
            try:
                input_fp8, input_inv = F.fp8_quantize(input_2d, fire.float8_e4m3fn)
                weight_fp8, weight_inv = F.fp8_quantize(weight, fire.float8_e4m3fn)
                if need_bwd:
                    in_t, in_t_inv = F.fp8_quantize(input_2d, fire.float8_e4m3fn, transpose=True)
                    w_t, w_t_inv = F.fp8_quantize(weight, fire.float8_e4m3fn, transpose=True)
                used_native = True
            except _FIRE_ERROR as exc:
                if getattr(exc, "code", None) != "BACKEND_UNAVAILABLE":
                    raise
                used_native = False

        ctx.input_dtype = input_2d.dtype
        ctx.weight_dtype = weight.dtype
        ctx.saved_transposed = used_native
        if used_native:
            if need_bwd:
                ctx.save_for_backward(in_t, in_t_inv, w_t, w_t_inv)
        else:
            input_fp8, input_inv = _to_fp8(input_2d, fire.float8_e4m3fn)
            weight_fp8, weight_inv = _to_fp8(weight, fire.float8_e4m3fn)
            if need_bwd:
                ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)

        # output = input @ weight.T
        # input_fp8 is [B, K] contiguous = row-major (good for first arg)
        # weight_fp8 is [N, K] contiguous, so weight_fp8.t() is [K, N] with
        # strides (1, K) = column-major (good for second arg, no copy needed!)
        output = fire._scaled_mm(
            input_fp8,
            weight_fp8.t(),
            scale_a=input_inv,
            scale_b=weight_inv,
            out_dtype=input_2d.dtype if out_dtype is None else out_dtype,
            # use_fast_accum=True accumulates the dot products in lower precision.
            # Slightly less accurate but measurably faster. Standard practice for
            # the forward pass; we use False in backward for more precise gradients.
            use_fast_accum=True,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.saved_transposed:
            in_t, in_inv, w_t, w_inv = ctx.saved_tensors
            # in_t [K, B] and w_t [K, N] are contiguous row-major, so .t() yields
            # zero-copy column-major views [B, K] and [N, K] for _scaled_mm.
            w_col = w_t.t()
            in_col = in_t.t()
        else:
            in_fp8, in_inv, w_fp8, w_inv = ctx.saved_tensors
            w_col = _to_col_major(w_fp8)
            in_col = _to_col_major(in_fp8)

        # Gradients use e5m2 (wider range), weights/inputs use e4m3 (higher precision)
        go_fp8 = go_inv = go_T = go_T_inv = None
        if _use_native_fp8_quantize(grad_output):
            try:
                go_fp8, go_inv = F.fp8_quantize(grad_output, fire.float8_e5m2)
                go_T, go_T_inv = F.fp8_quantize(grad_output, fire.float8_e5m2, transpose=True)
            except _FIRE_ERROR as exc:
                if getattr(exc, "code", None) != "BACKEND_UNAVAILABLE":
                    raise
                go_fp8 = None
        if go_fp8 is None:
            go_fp8, go_inv = _to_fp8(grad_output, fire.float8_e5m2)
            go_T, go_T_inv = go_fp8.t().contiguous(), go_inv

        # GEMM 1: grad_input = grad_output @ weight ([B, N] @ [N, K] -> [B, K])
        grad_input = fire._scaled_mm(
            go_fp8,
            w_col,
            scale_a=go_inv,
            scale_b=w_inv,
            out_dtype=ctx.input_dtype,
            use_fast_accum=False,
        )

        # GEMM 2: grad_weight = grad_output.T @ input ([N, B] @ [B, K] -> [N, K])
        grad_weight = fire._scaled_mm(
            go_T,
            in_col,
            scale_a=go_T_inv,
            scale_b=in_inv,
            out_dtype=ctx.weight_dtype,
            use_fast_accum=False,
        )

        # Fire custom autograd requires backward gradient dtypes to match forward input dtypes.
        if grad_input.dtype != ctx.input_dtype:
            grad_input = grad_input.to(ctx.input_dtype)
        if grad_weight.dtype != ctx.weight_dtype:
            grad_weight = grad_weight.to(ctx.weight_dtype)

        return grad_input, grad_weight


class Float8Linear(nn.Linear):
    """Drop-in nn.Linear replacement that does FP8 compute.

    Weights and biases remain in their original precision (e.g. fp32/bf16).
    Only the matmul is performed in FP8 via native F.fp8_linear (or _Float8Matmul fallback).
    """

    def __init__(self, in_features, out_features, bias=True, fp32_out=False, **kwargs):
        super().__init__(in_features, out_features, bias=bias, **kwargs)
        self.in_features = in_features
        self.out_features = out_features
        self.fp32_out = bool(fp32_out)

    def forward(self, input):
        # Cast input to COMPUTE_DTYPE (typically bf16) without a redundant cast when dtypes match.
        x = input if input.dtype == COMPUTE_DTYPE else input.to(COMPUTE_DTYPE)
        out_dtype = fire.float32 if (self.fp32_out and x.dtype == fire.float16) else None
        if hasattr(F, "fp8_linear"):
            return F.fp8_linear(x, self.weight, self.bias, out_dtype=out_dtype)
        # Fallback: _scaled_mm only works on 2D tensors, so flatten batch dimensions
        orig_shape = x.shape
        input_2d = x.reshape(-1, orig_shape[-1])
        output = _Float8Matmul.apply(input_2d, self.weight, out_dtype=out_dtype)
        output = output.reshape(*orig_shape[:-1], output.shape[-1])
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output

    @classmethod
    def from_float(cls, mod):
        """Create Float8Linear from nn.Linear, sharing the same weight and bias.

        Uses meta device to avoid allocating a temporary weight tensor — we
        create the module shell on meta (shapes/dtypes only, no memory), then
        point .weight and .bias to the original module's parameters.
        """
        in_features = getattr(mod, "in_features", mod.weight.shape[1])
        out_features = getattr(mod, "out_features", mod.weight.shape[0])
        new_mod = cls(
            in_features,
            out_features,
            bias=False,
            fp32_out=bool(getattr(mod, "fp32_out", False)),
            device="meta",
        )
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


class Float8LinearConfig:
    """Minimal FP8 linear configuration supporting the tensorwise recipe."""

    @staticmethod
    def from_recipe_name(recipe_name):
        if recipe_name != "tensorwise":
            raise ValueError(
                f"Only 'tensorwise' recipe is supported, got '{recipe_name}'. "
                f"Rowwise/axiswise recipes are not supported by nanochat.fp8."
            )
        return Float8LinearConfig()


def convert_to_float8_training(module, *, config=None, module_filter_fn=None):
    """Replace nn.Linear layers with Float8Linear throughout a module.

    Walks the module tree in post-order (children before parents) and swaps
    each nn.Linear that passes the optional filter. The new Float8Linear shares
    the original weight and bias tensors — no copies, no extra memory.

    Args:
        module: Root module to convert.
        config: Float8LinearConfig (accepted for API compat, only tensorwise supported).
        module_filter_fn: Optional filter(module, fqn) -> bool. Only matching Linears
            are converted. Common use: skip layers with dims not divisible by 16
            (hardware requirement for FP8 matmuls on H100).
    """
    def _convert(mod, prefix=""):
        children = list(mod.named_children()) if hasattr(mod, "named_children") else list(mod._iter_children())
        for name, child in children:
            fqn = f"{prefix}.{name}" if prefix else name
            _convert(child, fqn)
            if isinstance(child, nn.Linear) and not isinstance(child, Float8Linear):
                if module_filter_fn is None or module_filter_fn(child, fqn):
                    new_child = Float8Linear.from_float(child)
                    if isinstance(mod, nn.ModuleDict):
                        mod[name] = new_child
                    elif hasattr(mod, "_modules_list"):
                        mod._modules_list[int(name)] = new_child
                    else:
                        setattr(mod, name, new_child)

    _convert(module)
    return module
