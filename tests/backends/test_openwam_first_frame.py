"""Nonlinear token-level tests for the exact fixed-current-frame dependency."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from oneflow_policy.backends.openwam import (
    BackendConfig,
    OneFlowDenoiser,
    attach_policy,
    detach_policy,
)
from oneflow_policy.backends.openwam_first_frame import FirstFrameStages
from oneflow_policy.backends.openwam_stages import JointStages
from oneflow_policy.config import backend_config, validate_config


class Video:
    num_layers = 3
    video_attention_mask_mode = "first_frame_causal"
    dit = SimpleNamespace(fuse_vae_embedding_in_latents=True)

    def prepare(self, **kw):
        x = kw["latents"].permute(0, 2, 3, 4, 1).flatten(1, 3)
        return SimpleNamespace(
            hidden_states=x,
            grid_frames=kw["latents"].shape[2],
            context=kw["context"].mean((1, 2))[:, None, None],
        )

    def pre_attn_at_layer(self, depth, state):
        x = state.hidden_states
        return torch.tanh(x + depth * 0.1), torch.sin(x), x * 0.7, x

    def post_attn_at_layer(self, depth, state, out, post):
        state.hidden_states = torch.tanh(post + out * 0.3 + state.context)
        return state

    def finalize(self, state):
        x = state.hidden_states
        return x.unflatten(1, (state.grid_frames, 1, 2)).permute(0, 4, 1, 2, 3)


class Action:
    def prepare_state(self, actions, timestep, context, context_mask):
        return SimpleNamespace(
            payload=SimpleNamespace(
                x_action=actions,
                t=timestep[:, None, None] / 1000,
                c=context.mean((1, 2))[:, None, None],
            )
        )

    def pre_attn_at_layer(self, depth, state):
        x = state.payload.x_action
        z = x + state.payload.t * 0.2
        return torch.tanh(z), torch.sin(z), z * 0.6, x

    def post_attn_at_layer(self, depth, state, out, post):
        state.payload.x_action = torch.tanh(post + out * 0.4 + state.payload.c)
        return state

    def extract_prediction(self, state):
        return state.payload.x_action * 0.5


class ContextAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(8, 8)
        self.k = torch.nn.Linear(8, 8)
        self.v = torch.nn.Linear(8, 8)
        self.o = torch.nn.Linear(8, 8)
        self.norm_q = torch.nn.LayerNorm(8)
        self.norm_k = torch.nn.LayerNorm(8)

    def forward(self, action, context):
        q = self.norm_q(self.q(action))
        k = self.norm_k(self.k(context))
        v = self.v(context)
        return self.o(F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0])


class ProjectedContextAction(torch.nn.Module, Action):
    def __init__(self):
        super().__init__()
        self.text_embedding = torch.nn.Linear(8, 8)
        self.blocks = torch.nn.ModuleList()
        for _ in range(3):
            block = torch.nn.Module()
            block.cross_attn = ContextAttention()
            self.blocks.append(block)

    def prepare_state(self, actions, timestep, context, context_mask):
        context = self.text_embedding(context)
        state = Action.prepare_state(self, actions, timestep, context, context_mask)
        state.payload.context = context
        return state

    def post_attn_at_layer(self, depth, state, out, post):
        state = Action.post_attn_at_layer(self, depth, state, out, post)
        state.payload.x_action = state.payload.x_action + self.blocks[depth].cross_attn(
            state.payload.x_action, state.payload.context
        )
        return state


class Driver:
    attention_mask_mode = "isolated"

    def _video_tokens_per_frame(self, state):
        return 2

    def _build_attention_mask(self, sv, sa, per_frame, device):
        mask = torch.ones(sv + sa, sv + sa, device=device, dtype=torch.bool)
        mask[:sv, sv:] = False
        mask[:per_frame, per_frame:sv] = False
        mask[sv:, per_frame:sv] = False
        return mask

    def _mixed_attention(self, q, k, v, attn_mask=None):
        return F.scaled_dot_product_attention(
            q[:, None], k[:, None], v[:, None], attn_mask=attn_mask
        )[:, 0]

    def step(self, depth, vs, ast, attn_mask):
        vq, vk, vv, vpost = self.video.pre_attn_at_layer(depth, vs)
        aq, ak, av, apost = self.action.pre_attn_at_layer(depth, ast)
        out = self._mixed_attention(
            torch.cat((vq, aq), 1), torch.cat((vk, ak), 1), torch.cat((vv, av), 1), attn_mask
        )
        sv = vq.shape[1]
        return self.video.post_attn_at_layer(
            depth, vs, out[:, :sv], vpost
        ), self.action.post_attn_at_layer(depth, ast, out[:, sv:], apost)


@pytest.fixture
def setup():
    vb, ab, driver = Video(), Action(), Driver()
    driver.video, driver.action = vb, ab
    cls = type("DualSystemSelfAttnArchitecture", (SimpleNamespace,), {})
    arch = cls(
        dtype=torch.float32,
        device=torch.device("cpu"),
        action_dim=8,
        uses_proprioception=True,
        video_backbone=vb,
        action_backbone=ab,
        mot_driver=driver,
        video_scheduler=SimpleNamespace(num_train_timesteps=1000),
        action_scheduler=SimpleNamespace(num_train_timesteps=1000),
    )
    arch._append_proprio_context_token = lambda inputs, proprio: dict(
        inputs, context=torch.cat((inputs["context"], proprio[:, None]), 1)
    )
    rng = torch.Generator().manual_seed(719)
    video = torch.randn(1, 8, 3, 1, 2, generator=rng)
    inputs = dict(
        latents=video,
        first_frame_latents=video[:, :, :1].clone(),
        context=torch.randn(1, 2, 8, generator=rng),
        proprio=torch.randn(1, 8, generator=rng),
        seq_lens=torch.tensor([2]),
    )
    noise = torch.randn(1, 32, 8, generator=rng)
    inactive = torch.tensor([False] * 6 + [True] * 2)

    def sampler(n=4, method="oneflow"):
        return OneFlowDenoiser(
            BackendConfig(
                n,
                8,
                32,
                6,
                method,
                "affine" if method == "oneflow" else None,
                "shift" if method == "oneflow" else "none",
                visual_conditioning="first_frame",
            )
        )

    yield arch, inputs, noise, inactive, FirstFrameStages, JointStages, sampler


def grid(n):
    return [(1000 * (1 - i / n) ** 0.7, 1000 * (1 - i / n) ** 1.4) for i in range(n + 1)]


@pytest.mark.parametrize("batch", [1, 4])
@torch.no_grad()
def test_condition_kv_is_projected_once_and_preserves_native_attention(setup, batch):
    arch, inputs, noise, inactive, Fixed, _, _ = setup
    arch.action_backbone = ProjectedContextAction().eval()
    arch.mot_driver.action = arch.action_backbone
    original = arch.action_backbone
    state_keys = tuple(original.state_dict())
    calls = {name: [] for name in ("text", "k", "v")}
    hooks = [
        original.text_embedding.register_forward_hook(
            lambda module, args, output: calls["text"].append(args[0].shape[0])
        )
    ]
    for block in original.blocks:
        for name in ("k", "v"):
            hooks.append(
                getattr(block.cross_attn, name).register_forward_hook(
                    lambda module, args, output, name=name: calls[name].append(args[0].shape[0])
                )
            )
    cached = Fixed(arch, inputs, grid(4), inactive)
    assert calls == {"text": [1], "k": [1] * 3, "v": [1] * 3}
    actions = noise.expand(batch, -1, -1)
    videos = inputs["latents"].expand(batch, -1, -1, -1, -1)
    expected_calls = {name: list(values) for name, values in calls.items()}
    actual = cached.full(videos, actions)[1]
    repeated = cached.full(videos, actions)[1]
    assert calls == expected_calls
    torch.testing.assert_close(actual, repeated, atol=0, rtol=0)
    uncached = Fixed(arch, inputs, grid(4), inactive, cache_action_context=False)
    reference = uncached.full(videos, actions)[1]
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    assert calls["k"][-3:] == [batch] * 3
    assert tuple(original.state_dict()) == state_keys
    assert cached.action_backend is not original
    assert cached.action_backend.blocks[0].cross_attn.q is original.blocks[0].cross_attn.q
    assert isinstance(original.blocks[0].cross_attn.k, torch.nn.Linear)
    for hook in hooks:
        hook.remove()


@torch.no_grad()
def test_condition_cache_refreshes_per_observation_and_recovers_joint_serial(setup):
    arch, inputs, noise, inactive, Fixed, Joint, sampler = setup
    arch.action_backbone = ProjectedContextAction().eval()
    arch.mot_driver.action = arch.action_backbone
    native_sampler = sampler(4, "native")
    fixed = Fixed(arch, inputs, grid(4), inactive)
    actual = native_sampler.sequential(fixed, inputs["latents"], noise.clone())
    teacher = native_sampler.sequential(
        Joint(arch, inputs, grid(4), inactive), inputs["latents"], noise.clone()
    )
    torch.testing.assert_close(actual.action, teacher.action, atol=1e-6, rtol=1e-6)
    changed = dict(inputs, proprio=inputs["proprio"] + 0.7)
    fresh = Fixed(arch, changed, grid(4), inactive)
    reference = Fixed(arch, changed, grid(4), inactive, cache_action_context=False)
    action = fresh.full(inputs["latents"], noise, torch.tensor([0]))[1]
    expected = reference.full(inputs["latents"], noise, torch.tensor([0]))[1]
    old = fixed.full(inputs["latents"], noise, torch.tensor([0]))[1]
    torch.testing.assert_close(action, expected, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(action, old)


@torch.no_grad()
def test_single_stage_uses_native_projection_without_cache_setup(setup):
    arch, inputs, noise, inactive, Fixed, _, _ = setup
    arch.action_backbone = ProjectedContextAction().eval()
    operation = Fixed(arch, inputs, grid(1), inactive)
    assert operation.action_backend is arch.action_backbone
    assert operation.action_context_projection_calls == 0
    actual = operation.full(inputs["latents"], noise, torch.tensor([0]))[1]
    reference = Fixed(arch, inputs, grid(1), inactive, cache_action_context=False).full(
        inputs["latents"], noise, torch.tensor([0])
    )[1]
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 4, 10])
def test_same_stage_zero_recovers_joint_serial_and_ignores_future(setup, n):
    arch, inputs, noise, inactive, Fixed, Joint, sampler = setup
    s = sampler(n, "native")
    joint = Joint(arch, inputs, grid(n), inactive)
    fixed = Fixed(arch, inputs, grid(n), inactive)
    a = s.sequential(joint, inputs["latents"], noise.clone())
    b = s.sequential(fixed, inputs["latents"], noise.clone())
    torch.testing.assert_close(a.action, b.action, atol=1e-6, rtol=1e-6)
    perturbed = dict(inputs, latents=inputs["latents"].clone())
    perturbed["latents"][:, :, 1:] += 100
    c = s.sequential(Joint(arch, perturbed, grid(n), inactive), perturbed["latents"], noise.clone())
    torch.testing.assert_close(a.action, c.action, atol=1e-6, rtol=1e-6)
    assert len(fixed.video_block_calls) == 3
    assert len(fixed.block_calls) == 3 * n
    assert a.action[-1, ..., inactive].count_nonzero() == 0


def test_e8_alignment_prefill_each_observation_and_reset(setup):
    arch, inputs, noise, inactive, Fixed, Joint, sampler = setup
    from oneflow_policy.core.alignment import align_trajectory
    from oneflow_policy.core.scan import AffineScan

    s = sampler()
    s.sample(arch, inputs, noise, grid(4), inactive)
    assert s.last_stats["cold"]
    assert s.history.video.numel() == 0
    previous = s.history.action.clone()
    fresh = noise.flip(1)
    changed = dict(inputs, context=inputs["context"] + 0.3)
    op = Fixed(arch, changed, grid(4), inactive)
    scan = AffineScan(op.sigmas_a)
    candidates = align_trajectory(previous, fresh, scan.tensors(previous)[0], 8, 32)
    videos = inputs["latents"][None].expand(5, -1, -1, -1, -1, -1)
    _, candidates = op.constrain(videos, candidates, candidates[0])
    _, pred, _ = op.full(inputs["latents"].expand(4, -1, -1, -1, -1), candidates[:-1, 0])
    expected = scan(candidates, pred[:, None], velocity_sign=-1)
    _, expected = op.constrain(videos, expected, candidates[0])
    s.sample(arch, changed, fresh, grid(4), inactive)
    torch.testing.assert_close(s.history.action, expected)
    assert not s.last_stats["cold"]
    assert s.last_stats["visual_conditioning"] == "first_frame"
    assert s.last_stats["video_prefill_block_calls"] == 3
    assert s.last_stats["action_block_calls"] == 3
    assert s.last_stats["action_branch_work"] == 12
    assert torch.equal(s.history.action[0, :, :24], previous[0, :, 8:])
    s.reset()
    s.sample(arch, inputs, noise, grid(4), inactive)
    assert s.last_stats["cold"]
    assert s.last_stats["action_block_calls"] == 12


@pytest.mark.parametrize("kind", ["mask", "video_mask", "boundary", "time"])
def test_reject_invalid_information_flow(setup, kind):
    arch, inputs, noise, inactive, Fixed, Joint, sampler = setup
    if kind == "mask":
        arch.mot_driver.attention_mask_mode = "action_sees_video"
    elif kind == "video_mask":
        arch.video_backbone.video_attention_mask_mode = "bidirectional"
    elif kind == "boundary":
        inputs["first_frame_latents"] = inputs["first_frame_latents"] + 1
    else:
        inputs["zero_clean_prefix_t_mod"] = False
    with pytest.raises(ValueError):
        sampler().sample(arch, inputs, noise, grid(4), inactive)


@torch.no_grad()
def test_openwam_declarative_native_uses_fresh_noise_across_requests(setup):
    arch, inputs, noise, inactive, Fixed, _, _ = setup
    cfg = backend_config(
        validate_config(
            {
                "schema_version": 1,
                "backend": "openwam",
                "method": "native",
                "sampler": {
                    "steps": 4,
                    "update": None,
                    "source": "gaussian",
                    "noise_coupling": "none",
                    "cold_start": "native",
                },
                "execution": {"active_horizon": 32, "active_dim": 6, "execute_steps": 8},
                "numerics": {"model_dtype": "float32", "accumulation_dtype": "float32"},
            }
        )
    )
    assert cfg.route == "sequential"
    native_sampler = OneFlowDenoiser(cfg)

    _, out0 = native_sampler.sample(arch, inputs, noise.clone(), grid(4), inactive)
    assert native_sampler.history is None
    assert native_sampler.last_stats["action_block_calls"] == 12

    fresh = noise.flip(1) * 0.7 + 0.5
    _, out1 = native_sampler.sample(arch, inputs, fresh.clone(), grid(4), inactive)
    assert native_sampler.history is None
    assert native_sampler.last_stats["action_block_calls"] == 12

    ref = OneFlowDenoiser(cfg).sequential(
        Fixed(arch, inputs, grid(4), inactive), inputs["latents"], fresh.clone()
    )
    torch.testing.assert_close(out1, ref.action[-1], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out0, out1)


@torch.no_grad()
def test_openwam_attach_and_detach_policy_on_unmodified_upstream_model(setup):
    _, inputs, _, inactive, _, _, _ = setup
    native_calls = []

    class DualSystemSelfAttnArchitecture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.action_dim = 8
            self.uses_proprioception = True
            self.video_backbone = Video()
            self.action_backbone = Action()
            self.mot_driver = Driver()
            self.mot_driver.video = self.video_backbone
            self.mot_driver.action = self.action_backbone
            self.video_scheduler = SimpleNamespace(num_train_timesteps=1000)
            self.action_scheduler = SimpleNamespace(num_train_timesteps=1000)
            self.normalizer = None
            self.video_backbone.preprocess_input_for_inference = lambda **kw: {
                "latents": inputs["latents"].clone(),
                "first_frame_latents": inputs["first_frame_latents"].clone(),
                "context": inputs["context"].clone(),
                "seq_lens": inputs["seq_lens"].clone(),
            }

        def _append_proprio_context_token(self, inp, proprio):
            return dict(inp, context=torch.cat((inp["context"], proprio[:, None]), 1))

        def _resolve_inactive_action_dims(self, mask, device):
            del mask
            return inactive.to(device)

        def generate(self, schedule, **kwargs):
            native_calls.append((schedule, kwargs))
            return {"video": None, "actions": "native"}

    arch = DualSystemSelfAttnArchitecture().eval()
    cfg = BackendConfig(
        steps=4,
        advance=8,
        active_horizon=32,
        active_dim=6,
        method="oneflow",
        update="affine",
        noise_coupling="shift",
        expected_model_dtype="float32",
        visual_conditioning="first_frame",
    )
    sampler = attach_policy(arch, cfg)
    assert arch._oneflow_sampler is sampler

    # Supports positional prompt matching upstream BaseWAMArchitecture.generate
    res0 = arch.generate(
        grid(4),
        "pick up",
        num_frames=9,
        action_num_frames=33,
        seed=42,
        decode_video=False,
        proprio=inputs["proprio"],
    )
    assert res0["video"] is None
    assert res0["actions"].shape == (32, 8)
    assert sampler.last_stats["cold"] is True
    assert sampler.last_stats["action_block_calls"] == 12

    res1 = arch.generate(
        grid(4),
        prompt="pick up",
        num_frames=9,
        action_num_frames=33,
        seed=42,
        decode_video=False,
        proprio=inputs["proprio"],
    )
    assert res1["actions"].shape == (32, 8)
    assert sampler.last_stats["cold"] is False
    assert sampler.last_stats["action_block_calls"] == 3
    assert sampler.last_stats["action_branch_work"] == 12
    assert not native_calls

    with pytest.raises(ValueError, match="already attached"):
        attach_policy(arch, cfg)

    # Real nn.Module detach must clean _modules so re-attach succeeds.
    detach_policy(arch)
    assert not hasattr(arch, "_oneflow_sampler")
    assert "_oneflow_sampler" not in arch._modules
    assert arch.generate(grid(4)) == {"video": None, "actions": "native"}
    assert len(native_calls) == 1

    reattached = attach_policy(arch, cfg)
    assert arch._oneflow_sampler is reattached
    detach_policy(arch)
    assert "_oneflow_sampler" not in arch._modules


@torch.no_grad()
def test_openwam_refine_graph_fallback_for_jacobi_and_inactive_mask(setup):
    from oneflow_policy.infer.openwam.refine import RefineGraph

    arch, inputs, noise, inactive, Fixed, _, _ = setup
    cfg = BackendConfig(
        steps=4,
        advance=8,
        active_horizon=32,
        active_dim=6,
        method="oneflow",
        update="jacobi",
        noise_coupling="shift",
        visual_conditioning="first_frame",
    )
    s = OneFlowDenoiser(cfg)
    s.sample(arch, inputs, noise, grid(4), inactive)
    fake_engine = SimpleNamespace(closed=False, architecture=arch)
    runner = RefineGraph(fake_engine, s)
    op = Fixed(arch, inputs, grid(4), inactive)
    res, _ = runner(op, inputs["latents"], noise.flip(1), s.history)
    assert res.action.shape == (5, 1, 32, 8)
