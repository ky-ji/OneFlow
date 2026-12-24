"""One warm graph for N1.7 backbone, feature encoder and shared OneFlow update.

Cold/partial resets use the normal sampler. Every pixel and state is refreshed;
only prompt/geometry metadata and model constants are retained. Serial eval only.
"""

from types import MethodType

import torch

from oneflow_policy.infer.gr00t.n17_execution import N17GraphForward


class N17PipelineEngine:
    def __init__(
        self,
        model,
        sampler,
        backbone_engine,
        feature_engine,
        *,
        queued_commit=False,
        cpu_action=False,
        borrow_outputs=False,
        compile_sampler=False,
        broadcast_context=False,
    ):
        self.model, self.sampler = model, sampler
        self.backbone, self.features = backbone_engine, feature_engine
        self.key = self.executor = None
        self.queued_commit, self.cpu_action = queued_commit or cpu_action, cpu_action
        self.borrow_outputs = borrow_outputs
        self.compile_sampler = compile_sampler
        self.broadcast_context = broadcast_context

    def __call__(self, inputs, options=None):
        model, sampler = self.model, self.sampler
        head, cfg = model.action_head, sampler.config
        if head.training or getattr(model.backbone, "training", False):
            raise ValueError("Whole-pipeline execution requires eval mode")
        backbone_input, action_input = model.prepare_input(inputs)
        sampler.validate_request(head, action_input, options)
        state, category = action_input.state, action_input.embodiment_id
        signature = ((len(state), head.action_horizon, head.action_dim), state.dtype, state.device)
        if (
            sampler.history is None
            or sampler.signature != signature
            or sampler.valid is not sampler._fully_valid_mask
        ):
            return head.get_action(model.backbone(backbone_input), action_input, options)
        if sampler.engine is None or not sampler.engine.warm_graph:
            raise ValueError("Whole-pipeline execution requires the N1.7 warm graph engine")

        # Read metadata before enqueueing model work, so it never waits for the
        # backbone or feature encoder. Actual values, not tensor identity, key it.
        metadata = getattr(backbone_input, "_oneflow_cpu_metadata", None)
        if metadata is None:
            metadata = tuple(
                (tuple(value.shape), value.detach().cpu().numpy().tobytes())
                for value in (
                    backbone_input["input_ids"],
                    backbone_input["attention_mask"],
                    backbone_input["image_grid_thw"],
                    category,
                )
            )
        key = (
            metadata,
            cfg,
            signature,
            id(sampler.engine),
            tuple(backbone_input["pixel_values"].shape),
            tuple(state.shape),
        )
        if key != self.key:
            self.key = self.executor = None
            # Construction/compilation must not consume the sampler's RNG stream.
            with torch.random.fork_rng(devices=[state.device]):
                backbone_output = model.backbone(backbone_input)
                encoded = head._encode_features(backbone_output, action_input)
                image_mask = backbone_output.image_mask.clone()
                attention_mask = backbone_output.backbone_attention_mask.clone()
                context = (
                    encoded.backbone_features,
                    encoded.state_features,
                    category,
                    image_mask,
                    attention_mask,
                )
                times = torch.tensor(
                    [
                        int(i / cfg.steps * head.num_timestep_buckets)
                        for i in range(cfg.steps)
                        for _ in range(len(state))
                    ],
                    device=state.device,
                )
                _, velocity = sampler.engine._executor(
                    head, times, sampler.repeat(context, cfg.steps), cfg.steps
                )
                backbone_forward = self.backbone.executor.forward
                feature_forward = self.features.forward
                align = finish = None
                if self.compile_sampler:
                    from oneflow_policy.infer.gr00t.n17 import compile_bf16

                    def align_forward(history, noise):
                        return sampler.align_warm(history, noise)

                    def finish_forward(candidates, velocity):
                        return sampler.finish_warm(candidates, velocity, check_finite=False)

                    align, finish = compile_bf16(align_forward), compile_bf16(finish_forward)

                def forward(pixel_values, input_ids, state, category, history, noise):
                    features = backbone_forward(pixel_values=pixel_values, input_ids=input_ids)
                    features, state_features = feature_forward(
                        backbone_features=features, state=state, embodiment_id=category
                    )
                    context = (features, state_features, category, image_mask, attention_mask)
                    trajectory, finite = sampler.warm_update(
                        head,
                        history,
                        noise,
                        context,
                        velocity_fn=velocity.forward,
                        check_finite=False,
                        times=times,
                        alignment_fn=align,
                        update_fn=finish,
                        repeat_fn=sampler.broadcast if self.broadcast_context else None,
                    )
                    if self.cpu_action:
                        packet = torch.cat(
                            (trajectory[-1].float().flatten(), finite.reshape(1).float())
                        )
                        return trajectory, finite, features, state_features, packet
                    return trajectory, finite, features, state_features

                self.executor = N17GraphForward(forward)
                self.key = key
        noise = sampler.noise(head, state)
        execute = self.executor.borrow if self.borrow_outputs else self.executor
        arguments = dict(
            pixel_values=backbone_input["pixel_values"],
            input_ids=backbone_input["input_ids"],
            state=state,
            category=category,
            history=sampler.history,
            noise=noise,
        )
        outputs = execute(**arguments)
        trajectory, finite, features, state_features = outputs[:4]
        if not self.queued_commit and not bool(finite):
            raise ValueError("Nonfinite sampler input or model output; state not committed")
        context = (features, state_features, category, None, None)
        return sampler._commit(
            head,
            trajectory,
            signature,
            context,
            0,
            len(state),
            1,
            finite=finite if self.queued_commit else None,
            cpu_action=self.cpu_action,
            action_packet=outputs[4] if self.cpu_action else None,
            own_context=self.borrow_outputs,
        )


def install_pipeline(
    model,
    sampler,
    backbone_engine,
    feature_engine,
    *,
    queued_commit=False,
    cpu_action=False,
    borrow_outputs=False,
    compile_sampler=False,
    broadcast_context=False,
):
    original = model.get_action
    engine = N17PipelineEngine(
        model,
        sampler,
        backbone_engine,
        feature_engine,
        queued_commit=queued_commit,
        cpu_action=cpu_action,
        borrow_outputs=borrow_outputs,
        compile_sampler=compile_sampler,
        broadcast_context=broadcast_context,
    )

    def get_action(self, inputs, options=None):
        return engine(inputs, options)

    model.get_action = MethodType(get_action, model)
    return original, engine
