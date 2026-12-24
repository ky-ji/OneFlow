"""Unit tests for the Fast-WAM backend (descending noise schedule, RoboTwin 2.0)."""

from types import SimpleNamespace

import pytest
import torch

from oneflow_policy.backends.fastwam import (
    BackendConfig,
    StreamingSampler,
    attach_policy,
    detach_policy,
)
from oneflow_policy.config import backend_config


class _Scheduler:
    num_train_timesteps = 1000
    shift = 5.0

    @staticmethod
    def step(velocity, delta, sample):
        return sample + velocity * delta.to(sample)

    @staticmethod
    def build_inference_schedule(*, num_inference_steps, device, dtype, shift_override=None):
        del shift_override
        t, d = _schedule(num_inference_steps)
        return t.to(device=device, dtype=dtype), d.to(device=device, dtype=dtype)


def _schedule(steps):
    u = torch.linspace(1.0, 0.0, steps + 1)
    sigma = 5.0 * u / (1.0 + 4.0 * u)
    return sigma[:-1] * 1000.0, sigma.diff()


def _velocity(actions, time):
    return actions * 0.25 + (time / 1000.0).reshape(-1, 1, 1) * 0.1


@pytest.mark.parametrize("steps", [1, 4, 10])
def test_fastwam_native_matches_sequential_euler(steps):
    cfg = BackendConfig(
        steps=steps,
        method="native",
        update=None,
        noise_coupling="none",
        route="native",
        expected_model_dtype="float32",
    )
    sampler = StreamingSampler(cfg)
    times, deltas = _schedule(steps)
    noise = torch.randn(1, 32, 14)

    actual = sampler.sample(noise, times, deltas, _velocity, _Scheduler())
    ref = noise.clone()
    for t, d in zip(times, deltas):
        ref = _Scheduler.step(_velocity(ref, t.reshape(1)), d, ref)
    torch.testing.assert_close(actual, ref)
    assert sampler.last_metrics["action_forward_calls"] == steps
    assert sampler.history is None


@pytest.mark.parametrize("protocol", ["native_delta", "robotwin50"])
def test_fastwam_oneflow_cold_then_warm_single_pass(protocol):
    cfg = backend_config(
        {
            "schema_version": 1,
            "backend": "fastwam",
            "method": "oneflow",
            "sampler": {
                "steps": 10,
                "update": "affine",
                "source": "gaussian",
                "noise_coupling": "shift",
                "cold_start": "native",
            },
            "execution": {"active_horizon": 32, "active_dim": 14, "execute_steps": 8},
            "numerics": {
                "model_dtype": "bfloat16",
                "accumulation_dtype": "float32",
                "protocol": protocol,
            },
        }
    )
    sampler = StreamingSampler(cfg)
    times, deltas = _schedule(10)
    torch.manual_seed(0)

    out0 = sampler.sample(
        torch.randn(1, 32, 14, dtype=sampler.action_dtype), times, deltas, _velocity, _Scheduler()
    )
    assert out0.shape == (1, 32, 14)
    assert sampler.last_metrics["cold"] is True
    assert sampler.last_metrics["action_forward_calls"] == 10

    out1 = sampler.sample(
        torch.randn(1, 32, 14, dtype=sampler.action_dtype), times, deltas, _velocity, _Scheduler()
    )
    assert out1.shape == (1, 32, 14)
    assert sampler.last_metrics["cold"] is False
    assert sampler.last_metrics["action_forward_calls"] == 1
    assert sampler.last_metrics["action_rows"] == 10

    sampler.reset()
    assert sampler.history is None


@pytest.mark.parametrize("steps", [1, 2, 10])
def test_fastwam_bf16_multistep_native_and_oneflow_n2(steps):
    native_cfg = backend_config(
        {
            "schema_version": 1,
            "backend": "fastwam",
            "method": "native",
            "sampler": {
                "steps": steps,
                "update": None,
                "source": "gaussian",
                "noise_coupling": "none",
                "cold_start": "native",
            },
            "execution": {"active_horizon": 32, "active_dim": 14, "execute_steps": 8},
            "numerics": {"model_dtype": "bfloat16", "accumulation_dtype": "float32"},
        }
    )
    sampler = StreamingSampler(native_cfg)
    times, deltas = _schedule(steps)
    out = sampler.sample(
        torch.randn(1, 32, 14, dtype=torch.bfloat16),
        times.bfloat16(),
        deltas.bfloat16(),
        lambda a, t: (a * 0.1 + (t / 1000.0).reshape(-1, 1, 1) * 0.05).to(a.dtype),
        _Scheduler(),
    )
    assert out.shape == (1, 32, 14) and out.dtype == torch.bfloat16
    assert sampler.last_metrics["action_forward_calls"] == steps

    if steps == 2:
        of_cfg = BackendConfig(
            steps=2,
            method="oneflow",
            update="affine",
            noise_coupling="shift",
            expected_model_dtype="bfloat16",
            protocol="robotwin50",
        )
        of_sampler = StreamingSampler(of_cfg)
        of_sampler.sample(
            torch.randn(1, 32, 14, dtype=of_sampler.action_dtype),
            times.bfloat16(),
            deltas.bfloat16(),
            lambda a, t: (a * 0.1).to(a.dtype),
            _Scheduler(),
        )
        of_sampler.sample(
            torch.randn(1, 32, 14, dtype=of_sampler.action_dtype),
            times.bfloat16(),
            deltas.bfloat16(),
            lambda a, t: (a * 0.1).to(a.dtype),
            _Scheduler(),
        )
        assert of_sampler.last_metrics["action_forward_calls"] == 1
        assert of_sampler.last_metrics["action_rows"] == 2


def test_fastwam_attach_and_detach_policy_on_unmodified_model():
    native_calls = []

    class _FakeFastWAM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.torch_dtype = torch.float32
            self.proprio_dim = 14
            self.action_expert = SimpleNamespace(action_dim=14)
            self.video_expert = SimpleNamespace(
                video_attention_mask_mode="first_frame_causal",
                fuse_vae_embedding_in_latents=False,
                prepare=lambda **kw: (
                    torch.zeros(1, 4, 8),
                    None,
                    torch.zeros(1, 8),
                    kw["context"],
                    kw["context_mask"],
                    torch.zeros(4, 8),
                    1,
                    2,
                    2,
                    4,
                ),
            )
            self.infer_action_scheduler = _Scheduler()

            class _FakeMoT(torch.nn.Module):
                def prefill_video_cache_tensor(self, **kw):
                    del kw
                    return [torch.zeros(1, 4, 8)], [torch.zeros(1, 4, 8)]

            self.mot = _FakeMoT()

        def _denoise_action_with_video_cache(
            self,
            *,
            latents_action,
            timestep_action,
            context,
            context_mask,
            video_cache_k,
            video_cache_v,
            action_attention_mask,
        ):
            del context, context_mask, video_cache_k, video_cache_v, action_attention_mask
            return latents_action * 0.1 + (timestep_action / 1000.0).reshape(-1, 1, 1) * 0.05

        def _encode_input_image_latents_tensor(self, *, input_image, tiled=False):
            del tiled
            return input_image

        def encode_prompt(self, prompt):
            del prompt
            return torch.zeros(1, 2, 8), torch.ones(1, 2, dtype=torch.bool)

        def _append_proprio_to_context(self, *, context, context_mask, proprio):
            del proprio
            return context, context_mask

        def _build_mot_attention_mask(
            self, *, video_seq_len, action_seq_len, video_tokens_per_frame, device
        ):
            del video_tokens_per_frame
            return torch.ones(
                video_seq_len + action_seq_len, video_seq_len + action_seq_len, device=device
            )

        def infer_action(self, *args, **kwargs):
            native_calls.append((args, kwargs))
            return {"action": "native"}

    model = _FakeFastWAM().eval()
    cfg = BackendConfig(
        steps=4,
        advance=8,
        active_horizon=32,
        active_dim=14,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        expected_model_dtype="float32",
    )
    sampler = attach_policy(model, cfg)
    image = torch.zeros(1, 3, 16, 16)
    proprio = torch.zeros(14)

    out0 = model.infer_action(
        prompt="pick up",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    assert out0["action"].shape == (32, 14)
    assert sampler.last_metrics["cold"] is True
    assert sampler.last_metrics["action_forward_calls"] == 4

    # Repeated calls with the SAME fixed seed draw fresh tail noise from the episode generator.
    out1 = model.infer_action(
        prompt="pick up",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    out2 = model.infer_action(
        prompt="pick up",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    assert out1["action"].shape == (32, 14)
    assert sampler.last_metrics["cold"] is False
    assert sampler.last_metrics["action_forward_calls"] == 1
    assert sampler.last_metrics["action_rows"] == 4
    assert not torch.equal(out1["action"][-8:], out2["action"][-8:])
    assert not native_calls

    with pytest.raises(ValueError, match="already attached"):
        attach_policy(model, cfg)

    detach_policy(model)
    assert not hasattr(model, "_oneflow_sampler")
    assert "_oneflow_sampler" not in model._modules
    assert model.infer_action("p", image, 32) == {"action": "native"}
    assert len(native_calls) == 1

    # Re-attaching after detach must succeed cleanly.
    attach_policy(model, cfg)
    detach_policy(model)


def _make_fake_fastwam():
    class _FakeCrossAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 2
            self.attn_head_dim = 4
            self.attn_hidden_dim = 8
            self.q = torch.nn.Linear(8, 8)
            self.k = torch.nn.Linear(8, 8)
            self.v = torch.nn.Linear(8, 8)
            self.o = torch.nn.Linear(8, 8)
            self.norm_q = torch.nn.LayerNorm(8)
            self.norm_k = torch.nn.LayerNorm(8)

    class _FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.LayerNorm(8)
            self.cross_attn = _FakeCrossAttn()

    class _FakeExpert(torch.nn.Module):
        def __init__(self, *, action_dim=14):
            super().__init__()
            self.action_dim = action_dim
            self.patch_size = (1, 1, 1)
            self.video_attention_mask_mode = "first_frame_causal"
            self.fuse_vae_embedding_in_latents = False
            self.text_embedding = torch.nn.Linear(8, 8)
            self.blocks = torch.nn.ModuleList([_FakeBlock()])

        def prepare(self, **kw):
            embedded = self.text_embedding(kw["context"])
            return (
                torch.zeros(1, 4, 8),
                None,
                torch.zeros(1, 8),
                embedded,
                kw["context_mask"],
                torch.zeros(4, 8),
                1,
                2,
                2,
                4,
            )

    class _FakeFastWAM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.torch_dtype = torch.float32
            self.proprio_dim = 14
            self.tokenizer = object()
            self.text_encoder = torch.nn.Linear(8, 8)
            self.vae = torch.nn.Identity()
            self.proprio_encoder = torch.nn.Linear(14, 8)
            self.video_expert = _FakeExpert(action_dim=14)
            self.action_expert = _FakeExpert(action_dim=14)
            self.infer_action_scheduler = _Scheduler()

            class _FakeMoT(torch.nn.Module):
                def prefill_video_cache_tensor(self, **kw):
                    del kw
                    return [torch.zeros(1, 4, 8)], [torch.zeros(1, 4, 8)]

            self.mot = _FakeMoT()

        def _denoise_action_with_video_cache(
            self,
            *,
            latents_action,
            timestep_action,
            context,
            context_mask,
            video_cache_k,
            video_cache_v,
            action_attention_mask,
        ):
            del context_mask, video_cache_k, video_cache_v, action_attention_mask
            ctx_val = self.action_expert.text_embedding(context).mean(dim=(1, 2), keepdim=True)
            return (
                latents_action * 0.1
                + (timestep_action / 1000.0).reshape(-1, 1, 1) * 0.05
                + ctx_val * 0.2
            )

        def _encode_input_image_latents_tensor(self, *, input_image, tiled=False):
            del tiled
            return input_image.unsqueeze(2)

        def encode_prompt(self, prompt):
            val = 1.0 if prompt == "instruction A" else -2.0
            ctx = torch.full((1, 3, 8), val, dtype=self.torch_dtype)
            return ctx, torch.ones(1, 3, dtype=torch.bool)

        def _append_proprio_to_context(self, *, context, context_mask, proprio):
            token = self.proprio_encoder(proprio).unsqueeze(1)
            mask = torch.ones((context.shape[0], 1), dtype=torch.bool, device=context.device)
            return torch.cat((context, token), dim=1), torch.cat((context_mask, mask), dim=1)

        def _build_mot_attention_mask(
            self, *, video_seq_len, action_seq_len, video_tokens_per_frame, device
        ):
            del video_tokens_per_frame
            return torch.ones(
                video_seq_len + action_seq_len, video_seq_len + action_seq_len, device=device
            )

        def infer_action(self, *args, **kwargs):
            del args, kwargs
            return {"action": "native"}

    return _FakeFastWAM().eval()


def test_fastwam_failed_request_preserves_fixed_seed_generator_and_history():
    cfg = BackendConfig(
        steps=4,
        advance=8,
        active_horizon=32,
        active_dim=14,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        expected_model_dtype="float32",
    )
    torch.manual_seed(0)
    clean_model = _make_fake_fastwam()
    torch.manual_seed(0)
    faulty_model = _make_fake_fastwam()
    clean_sampler = attach_policy(clean_model, cfg)
    faulty_sampler = attach_policy(faulty_model, cfg)

    image = torch.zeros(1, 3, 16, 16)
    proprio = torch.zeros(14)
    ctx = torch.ones(1, 3, 8)
    mask = torch.ones(1, 3, dtype=torch.bool)

    out_clean_0 = clean_model.infer_action(
        prompt="instruction A",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    out_faulty_0 = faulty_model.infer_action(
        prompt="instruction A",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    assert torch.equal(out_clean_0["action"], out_faulty_0["action"])

    # Rejected requests (both early validation and late schedule mismatch) must not
    # advance the episode RNG or mutate rolling history.
    with pytest.raises(ValueError, match="either `prompt` or both `context` and `context_mask`"):
        faulty_model.infer_action(
            prompt="instruction A",
            context=ctx,
            context_mask=mask,
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            num_inference_steps=4,
            seed=42,
        )
    with pytest.raises(ValueError, match="`context` and `context_mask` must both be provided"):
        faulty_model.infer_action(
            prompt=None,
            context=ctx,
            context_mask=None,
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            num_inference_steps=4,
            seed=42,
        )
    with pytest.raises(ValueError, match="schedule/config mismatch"):
        faulty_model.infer_action(
            prompt="instruction A",
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            num_inference_steps=2,
            seed=42,
        )
    assert torch.equal(clean_sampler.history, faulty_sampler.history)

    out_clean_1 = clean_model.infer_action(
        prompt="instruction A",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    out_faulty_1 = faulty_model.infer_action(
        prompt="instruction A",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=4,
        seed=42,
    )
    assert torch.equal(out_clean_1["action"], out_faulty_1["action"])


def test_fastwam_deep_engine_primes_and_switches_prompt_and_context_without_stale_prefix():
    import threading
    from oneflow_policy.infer.common.execution import PromptCache
    from oneflow_policy.infer.common.wan_execution import CrossPrefix, TextPrefix
    from oneflow_policy.infer.fastwam.deep import FastWAMDeepEngine

    torch.manual_seed(7)
    model = _make_fake_fastwam()
    cfg = BackendConfig(
        steps=2,
        advance=8,
        active_horizon=32,
        active_dim=14,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        expected_model_dtype="float32",
    )
    sampler = attach_policy(model, cfg)

    class _CountingGraph:
        def __init__(self, fn):
            self.fn = fn
            self.clears = 0

        def clear(self):
            self.clears += 1

        def __call__(self, **kw):
            return self.fn(**kw)

    def _wrap_expert(expert):
        wrapped = SimpleNamespace(
            text_embedding=TextPrefix(expert.text_embedding),
            blocks=[SimpleNamespace(cross_attn=CrossPrefix(expert.blocks[0].cross_attn))],
            fuse_vae_embedding_in_latents=False,
        )
        return wrapped

    engine = object.__new__(FastWAMDeepEngine)
    engine.model = model
    engine.dtype = model.torch_dtype
    engine.reference = False
    engine.pipeline = True
    engine.full_request = False
    engine.closed = False
    engine.lock = threading.RLock()
    engine.guard = SimpleNamespace(check=lambda: None)
    engine.native_modules = (
        model.video_expert,
        model.action_expert,
        model.vae,
        model.text_encoder,
        model.proprio_encoder,
    )
    engine.image_vae = SimpleNamespace(vae=model.vae)
    engine.video = _wrap_expert(model.video_expert)
    engine.action = _wrap_expert(model.action_expert)
    engine.cache = PromptCache(model.encode_prompt, (model.text_encoder,))
    engine.video_graph = _CountingGraph(lambda **kw: kw)
    engine.action_graph = _CountingGraph(lambda **kw: kw)
    engine.request_graph = _CountingGraph(lambda **kw: kw)
    engine.schedule_key = engine.schedule = engine.full_scan = engine.history_signature = None
    engine.mask_geometry = None
    engine._primed_prompt_key = engine._primed_context = engine._primed_mask = None
    engine._guard_thread = None

    def _joint_cpu(
        *, first_frame, source, timestep, context, context_mask, video_mask, action_mask
    ):
        del first_frame, timestep, video_mask, action_mask
        embedded = engine.action.text_embedding(context)
        query = torch.ones((len(source), 2, 8), dtype=source.dtype)
        crossed = engine.action.blocks[0].cross_attn(query, embedded, ctx_mask=context_mask)
        return source * 0.0 + crossed.mean(dim=(1, 2), keepdim=True)

    engine.joint_graph = _CountingGraph(_joint_cpu)

    image = torch.zeros(1, 3, 2, 2)
    proprio = torch.zeros(14)
    ctx_a, mask_a = model.encode_prompt("instruction A")
    ctx_b = torch.full((1, 3, 8), -3.5, dtype=torch.float32)
    mask_b = torch.ones(1, 3, dtype=torch.bool)
    expected_prefix_a = model.action_expert.text_embedding(ctx_a)
    expected_prefix_b = model.action_expert.text_embedding(ctx_b)

    # 1. Cold start directly with pre-encoded context/context_mask must prime cleanly.
    out_direct_b = engine.infer_action(
        prompt=None,
        context=ctx_b,
        context_mask=mask_b,
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=2,
        seed=42,
    )
    assert out_direct_b["action"].shape == (32, 14)
    torch.testing.assert_close(engine.action.text_embedding.prefix, expected_prefix_b)
    clears_after_direct_b = engine.joint_graph.clears
    assert clears_after_direct_b == 1

    # 2. Repeated identical pre-encoded context stays warm (no extra graph clear).
    engine.infer_action(
        prompt=None,
        context=ctx_b.clone(),
        context_mask=mask_b.clone(),
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=2,
        seed=42,
    )
    assert engine.joint_graph.clears == clears_after_direct_b

    # 3. Switch to prompt A: must prime A and clear graphs.
    out_prompt_a = engine.infer_action(
        prompt="instruction A",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=2,
        seed=42,
    )
    torch.testing.assert_close(engine.action.text_embedding.prefix, expected_prefix_a)
    clears_after_prompt_a = engine.joint_graph.clears
    assert clears_after_prompt_a == clears_after_direct_b + 1

    # 4. Switch from prompt A to same-length pre-encoded context B: must refresh prefix to B.
    out_switch_b = engine.infer_action(
        prompt=None,
        context=ctx_b,
        context_mask=mask_b,
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=2,
        seed=42,
    )
    torch.testing.assert_close(engine.action.text_embedding.prefix, expected_prefix_b)
    assert not torch.allclose(out_switch_b["action"], out_prompt_a["action"])
    clears_after_switch_b = engine.joint_graph.clears
    assert clears_after_switch_b == clears_after_prompt_a + 1

    # 5. Switch back to prompt A (cache HIT in PromptCache): must re-prime back to A!
    out_back_to_a = engine.infer_action(
        prompt="instruction A",
        input_image=image,
        action_horizon=32,
        proprio=proprio,
        num_inference_steps=2,
        seed=42,
    )
    torch.testing.assert_close(engine.action.text_embedding.prefix, expected_prefix_a)
    assert not torch.allclose(out_back_to_a["action"], out_switch_b["action"])
    assert engine.joint_graph.clears == clears_after_switch_b + 1

    # 6. Failed deep request restores episode RNG state.
    saved_rng = sampler._noise_generator.get_state()
    with pytest.raises(ValueError, match="One native instruction context is required"):
        engine.infer_action(
            prompt=None,
            context=torch.ones(2, 3, 8),
            context_mask=torch.ones(2, 3, dtype=torch.bool),
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            num_inference_steps=2,
            seed=42,
        )
    assert torch.equal(sampler._noise_generator.get_state(), saved_rng)


def test_fastwam_cpu_eager_infer_runs_end_to_end():
    from oneflow_policy.infer import Infer, capabilities

    assert "eager" in capabilities("fastwam")["cpu_modes"]
    model = _make_fake_fastwam()
    cfg = BackendConfig(
        steps=4,
        advance=8,
        active_horizon=32,
        active_dim=14,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        expected_model_dtype="float32",
    )
    sampler = attach_policy(model, cfg)
    image = torch.zeros(1, 3, 16, 16)
    proprio = torch.zeros(14)
    with Infer(model, "fastwam", sampler=sampler, accelerate=True, mode="eager") as owner:
        assert owner.accelerated and owner.mode == "eager"
        out0 = owner(
            prompt="instruction A",
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            num_inference_steps=4,
            seed=42,
        )
        out1 = owner(
            prompt="instruction A",
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            num_inference_steps=4,
            seed=42,
        )
        assert out0["action"].shape == (32, 14) and out1["action"].shape == (32, 14)
        assert sampler.last_metrics["action_forward_calls"] == 1
    detach_policy(model)
