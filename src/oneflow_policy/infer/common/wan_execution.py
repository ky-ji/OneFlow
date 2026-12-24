"""Shared exact Wan prefix projections, immutable guards and GEMM plans."""

from functools import lru_cache
from types import FunctionType

import torch
from torch.nn import functional as F

from oneflow_policy.infer.common.wan import wan_operator_view


class NativeGuard:
    """Track immutable modules directly, avoiding recursive per-request scans."""

    def __init__(self, roots, *, fast=False, watch=False):
        self.modules = list(dict.fromkeys(module for root in roots for module in root.modules()))
        self.children = [(m, tuple(m._modules.items())) for m in self.modules]
        self.slots, self.layout = [], []
        for module in self.modules:
            for key in ("_parameters", "_buffers"):
                mapping = getattr(module, key)
                self.layout.append((module, key, mapping, tuple(mapping)))
                for name, value in mapping.items():
                    meta = (
                        None
                        if value is None
                        else (
                            value._version,
                            value.dtype,
                            value.device,
                            value.shape,
                            value.stride(),
                            value.data_ptr(),
                        )
                    )
                    self.slots.append((mapping, name, value, meta))
        self.scalars = [
            (m, key, getattr(m, key))
            for m in self.modules
            for key in (
                "eps",
                "approximate",
                "normalized_shape",
                "num_heads",
                "patch_size",
                "fuse_vae_embedding_in_latents",
                "video_attention_mask_mode",
            )
            if hasattr(m, key)
        ]
        self.fast = None
        self.watch = False
        if fast:
            from oneflow_policy.infer.fastwam.guard import compiled_guard

            self.fast = compiled_guard()(
                [value for _, _, value, _ in self.slots if value is not None]
            )
            self.fast.bind_structure(self.modules, self.scalars)
        if watch:
            self._bind_watch()

    def enable_watch(self):
        """Use mutation notifications; retain exact tensor and identity checks."""
        if self.watch:
            return
        self.check()
        self._bind_watch()

    def _bind_watch(self):
        # Construction records metadata; the first check still rejects training
        # modules. In particular, checked_eval must be allowed to normalize new
        # engine-owned wrappers before rebuilding its inference guard.
        from oneflow_policy.infer.fastwam.guard import compiled_guard

        guard = compiled_guard(watch=True)(
            [value for _, _, value, _ in self.slots if value is not None]
        )
        guard.bind_structure(self.modules, self.scalars)
        self.fast, self.watch = guard, True

    def check(self):
        if self.fast is not None:
            if self.fast.changed():
                raise RuntimeError("Native weights/training state changed; rebuild the deep engine")
            return
        changed = (
            any(m.training for m in self.modules)
            or any(tuple(m._modules.items()) != children for m, children in self.children)
            or any(
                getattr(module, key) is not mapping or tuple(mapping) != names
                for module, key, mapping, names in self.layout
            )
            or any(getattr(m, key) != value for m, key, value in self.scalars)
        )
        if not changed:
            for mapping, name, value, meta in self.slots:
                if mapping[name] is not value or (
                    self.fast is None
                    and value is not None
                    and (
                        value._version != meta[0]
                        or value.dtype != meta[1]
                        or value.device != meta[2]
                        or value.shape != meta[3]
                        or value.stride() != meta[4]
                        or value.data_ptr() != meta[5]
                    )
                ):
                    changed = True
                    break
            if not changed and self.fast is not None:
                changed = self.fast.changed()
        if changed:
            raise RuntimeError("Native weights/training state changed; rebuild the deep engine")


class TextPrefix(torch.nn.Module):
    """Cache tokenwise text embedding, append this request's state embedding."""

    def __init__(self, native, *, compact=False, preserve_shape=False):
        super().__init__()
        self.native = native
        self.prefix = None
        self.length = None
        self.plan = None
        self.compact = compact
        self.preserve_shape = preserve_shape
        self.attendable_prefix = None
        self.counts = None
        self.share_batch = False
        self.eval()

    def prime(self, context, valid):
        self.length = context.shape[1]
        self.counts = None
        if self.compact:
            # Released FastWAM exposes identical zero padding to cross-attn.
            # Retain its softmax mass via multiplicity, rather than masking it.
            zero = (context[:, valid] == 0).all(-1)[0]
            positions = zero.nonzero().flatten()
            if len(positions) > 1:
                keep = torch.ones_like(zero)
                keep[positions[1:]] = False
                counts = torch.ones(len(valid), device=context.device, dtype=torch.float32)
                counts[positions[0]] = len(positions)
                self.counts = counts[keep]
                valid = valid[keep]
        if self.preserve_shape:
            self.prefix = self.native(context).detach()
            self.attendable_prefix = self.prefix[:, valid]
        else:
            self.prefix = self.native(context[:, valid]).detach()
            self.attendable_prefix = self.prefix

    def forward(self, context):
        if self.share_batch and len(context) > 1 and context.stride(0) == 0:
            return self.forward(context[:1]).expand(len(context), -1, -1)
        if self.prefix is None or context.shape[1] != self.length + 1:
            raise ValueError(
                "Instruction prefix must be primed and followed by one fresh state token"
            )
        state = self.native(context[:, -1:])
        if self.plan is not None:
            self.plan(state)
        return torch.cat((self.prefix.expand(len(context), -1, -1), state), 1)


class CrossPrefix(torch.nn.Module):
    """Reuse fixed text K/V; recompute and normalize current proprio K/V."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.keys = self.values = None
        self.log_counts = None
        self.use_prefix_kernel = False
        self.plan = None
        self.layer = None
        self.share_batch = False
        self.eval()

    def prime(self, embedded, counts=None):
        self.keys = self.native.norm_k(self.native.k(embedded)).detach()
        self.values = self.native.v(embedded).detach()
        self.log_counts = None if counts is None else counts.log()

    def forward(self, value, context, ctx_mask=None):
        native = self.native
        q = native.norm_q(native.q(value))
        state_context = context[:, -1:]
        if self.share_batch and len(context) > 1 and context.stride(0) == 0:
            state_context = state_context[:1]
        state_k = (
            native.norm_k(native.k(state_context))
            if self.plan is None
            else self.plan.keys[:, self.layer : self.layer + 1]
        )
        state_v = (
            native.v(state_context)
            if self.plan is None
            else self.plan.values[:, self.layer : self.layer + 1]
        )
        if (
            (self.log_counts is not None or self.use_prefix_kernel)
            and value.is_cuda
            and value.dtype == torch.bfloat16
        ):
            from oneflow_policy.infer.fastwam.kernels import shared_prefix_attention

            result = getattr(self, "attention", shared_prefix_attention)(
                q,
                self.keys,
                self.values,
                state_k.expand(len(value), -1, -1),
                state_v.expand(len(value), -1, -1),
                native.num_heads,
                self.log_counts,
            )
            return native.o(result)
        # The four stage queries share one current-state/text context. Build its
        # K/V once, then expose a zero batch stride to native SDPA.
        k = torch.cat((self.keys.expand(len(state_k), -1, -1), state_k), 1).expand(
            len(value), -1, -1
        )
        v = torch.cat((self.values.expand(len(state_v), -1, -1), state_v), 1).expand(
            len(value), -1, -1
        )
        heads, width = native.num_heads, native.attn_head_dim
        q, k, v = (x.reshape(len(value), -1, heads, width).transpose(1, 2) for x in (q, k, v))
        # Padding tokens were excluded at prime time. All retained tokens are
        # valid instruction positions, plus the native always-valid state token.
        bias = None
        if self.log_counts is not None:
            bias = torch.cat((self.log_counts, self.log_counts.new_zeros(1))).reshape(1, 1, 1, -1)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return native.o(result.transpose(1, 2).reshape(len(value), value.shape[1], heads * width))


def prefix_view(expert, *, pack=True, compact=False, preserve_shape=False):
    expert = wan_operator_view(expert, pack=pack)
    expert.text_embedding = TextPrefix(
        expert.text_embedding, compact=compact, preserve_shape=preserve_shape
    )
    for block in expert.blocks:
        attention = block.cross_attn
        # OpenWAM's video expert uses dim/head_dim; its ActionDiT and
        # FastWAM expose the equivalent attention-space names directly.
        if not hasattr(attention, "attn_hidden_dim"):
            attention.attn_hidden_dim = attention.k.out_features
        if not hasattr(attention, "attn_head_dim"):
            attention.attn_head_dim = attention.head_dim
        block.cross_attn = CrossPrefix(block.cross_attn)
    return expert


class StateKVProjection(torch.nn.Module):
    """One GEMM for the independent current-state K/V of all 30 layers."""

    def __init__(self, attentions):
        super().__init__()
        self.groups = len(attentions)
        self.width = attentions[0].attn_hidden_dim
        projections = [
            projection for attention in attentions for projection in (attention.k, attention.v)
        ]
        self.register_buffer("weight", torch.cat([p.weight.detach() for p in projections]))
        self.register_buffer("bias", torch.cat([p.bias.detach() for p in projections]))
        norms = [getattr(a.norm_k, "native", a.norm_k) for a in attentions]
        self.norms = torch.nn.ModuleList(norms)
        if len({n.eps for n in norms}) != 1:
            raise ValueError("Packed state K/V requires the native common RMS epsilon")
        self.eps = norms[0].eps
        self.register_buffer("norm_weights", torch.stack([n.weight.detach() for n in norms]))
        self.keys = self.values = None
        self.eval()

    def forward(self, state):
        packed = F.linear(state, self.weight, self.bias).reshape(
            len(state), 2 * self.groups, self.width
        )
        keys, self.values = packed[:, ::2], packed[:, 1::2]
        if keys.is_cuda:
            from oneflow_policy.infer.fastwam.kernels import grouped_rms

            self.keys = grouped_rms(keys, self.norm_weights, self.eps)
        else:
            self.keys = torch.cat(
                [norm(keys[:, index : index + 1]) for index, norm in enumerate(self.norms)], 1
            )


def install_state_plan(expert):
    plan = StateKVProjection([block.cross_attn.native for block in expert.blocks])
    expert.text_embedding.plan = plan
    for index, block in enumerate(expert.blocks):
        block.cross_attn.plan, block.cross_attn.layer = plan, index


class CleanTimeProjection(torch.nn.Module):
    """Native result for the verified clean-frame timestep zero, by geometry."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.signature = self.value = None
        self.eval()

    def forward(self, value):
        signature = (value.shape, value.dtype, value.device)
        if signature != self.signature:
            self.value = self.native(value).detach()
            self.signature = signature
        return self.value


def _functional_ffn(x, first_weight, first_bias, second_weight, second_bias):
    return F.linear(
        F.gelu(F.linear(x, first_weight, first_bias), approximate="tanh"),
        second_weight,
        second_bias,
    )


def _compile_signature(*values):
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        tuple(
            None
            if x is None
            else (
                tuple(x.shape),
                tuple(x.stride()),
                x.dtype,
                x.device,
                x.requires_grad,
                x.is_inference(),
            )
            for x in values
        ),
    )


def _isolated_compile(function):
    # Dynamo's default per-code recompile limit is smaller than the combined
    # N sweep and projection geometries. Give each bounded layout its own frame,
    # while all layers with that layout share the same compiled operator.
    local = FunctionType(
        function.__code__.replace(),
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    return torch.compile(local, fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs")


@lru_cache(maxsize=32)
def _compiled_ffn(signature):
    return _isolated_compile(_functional_ffn)


class TunedFFN(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        if (
            len(native) != 3
            or not isinstance(native[1], torch.nn.GELU)
            or native[1].approximate != "tanh"
        ):
            raise ValueError("Wan FFN tuning requires its native Linear/GELU-tanh/Linear structure")
        self.native = native
        self.eval()

    def forward(self, value):
        first, _, second = self.native
        arguments = (value, first.weight, first.bias, second.weight, second.bias)
        return _compiled_ffn(_compile_signature(*arguments))(*arguments)


def _functional_linear(x, weight, bias):
    return F.linear(x, weight, bias)


@lru_cache(maxsize=32)
def _compiled_linear(signature):
    return _isolated_compile(_functional_linear)


def tuned_linear(value, weight, bias):
    arguments = (value, weight.detach(), None if bias is None else bias.detach())
    return _compiled_linear(_compile_signature(*arguments))(*arguments)


class TunedLinear(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.eval()

    def forward(self, value):
        return tuned_linear(value, self.native.weight, self.native.bias)
