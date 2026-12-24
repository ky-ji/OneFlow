"""Transactional N1.7 installer owned by the public Infer lifecycle."""

from functools import wraps

from oneflow_policy.infer.gr00t.n17_options import N17Options, option_scope


class N17InferEngine:
    def __init__(self, model, sampler, *, mode, options=None, policy=None):
        self.model, self.sampler, self.mode = model, sampler, mode
        self.options = options or N17Options()
        if not isinstance(self.options, N17Options):
            raise TypeError("N1.7 options must be N17Options")
        self.policy = policy
        self.restores = []
        self.velocity_engine = None
        self.pipeline = self.backbone = self.features = None
        self.warm_graph = mode != "cuda_graph"

    def scoped(self, function):
        @wraps(function)
        def call(*args, **kwargs):
            with option_scope(self.options):
                return function(*args, **kwargs)

        return call

    def hook(self, target, name, installer, *args, **kwargs):
        # Save the actual attribute slot, so closing restores class descriptors too.
        present = name in target.__dict__
        original = target.__dict__.get(name)

        def restore():
            if present:
                setattr(target, name, original)
            elif name in target.__dict__:
                delattr(target, name)

        self.restores.append(restore)
        result = installer(*args, **kwargs)
        setattr(target, name, self.scoped(getattr(target, name)))
        return result

    def install(self):
        from oneflow_policy.infer.gr00t.n17 import N17VelocityEngine, install_feature_encoder
        from oneflow_policy.infer.gr00t.n17_backbone import install_static_backbone
        from oneflow_policy.infer.gr00t.n17_pipeline import install_pipeline

        compiled = self.mode == "model_deep_tuned"
        pipeline_options = {
            name: getattr(self.options, name)
            for name in (
                "queued_commit",
                "cpu_action",
                "borrow_outputs",
                "compile_sampler",
                "broadcast_context",
            )
        }
        if any(pipeline_options.values()) and not self.warm_graph:
            raise ValueError("N1.7 pipeline options require a warm graph mode")
        if self.options.compile_sampler and not compiled:
            raise ValueError("Sampler compilation requires model_deep_tuned")
        if self.options.packed_cross_kv and not compiled:
            raise ValueError("Packed cross K/V requires model_deep_tuned")
        compact = hasattr(self.model.action_head.model, "attend_text_every_n_blocks")
        if self.options.packed_cross_kv and not compact:
            raise ValueError("Packed cross K/V requires the alternate vision-language DiT")
        velocity_mode = (
            ("compact_compiled_graph" if compact else "tuned_compiled_graph")
            if compiled
            else "prepared_exact_graph"
        )
        with option_scope(self.options):
            self.velocity_engine = N17VelocityEngine(
                self.model.action_head,
                mode=velocity_mode,
                warm_graph=self.warm_graph,
                packed_cross_kv=self.options.packed_cross_kv,
            )
            if self.options.input_transfer:
                from oneflow_policy.infer.gr00t.n17_input import install_input_transfer

                self.hook(self.model, "prepare_input", install_input_transfer, self.model)
            _, self.backbone = self.hook(
                self.model.backbone,
                "forward",
                install_static_backbone,
                self.model.backbone,
                compile=compiled,
                packed=self.options.packed_backbone,
            )
            _, self.features = self.hook(
                self.model.action_head,
                "_encode_features",
                install_feature_encoder,
                self.model.action_head,
                compile=compiled,
            )
            if self.warm_graph:
                _, self.pipeline = self.hook(
                    self.model,
                    "get_action",
                    install_pipeline,
                    self.model,
                    self.sampler,
                    self.backbone,
                    self.features,
                    **pipeline_options,
                )
            for enabled, module, name, kwargs in (
                (self.options.fast_images, "n17_images", "install_prepared_images", {}),
                (
                    self.options.gpu_pixels,
                    "n17_pixels",
                    "install_gpu_pixels",
                    {"output_bf16": self.options.pixel_bf16},
                ),
                (
                    self.options.processor_metadata,
                    "n17_processor",
                    "install_processor_metadata",
                    {},
                ),
                (self.options.fast_collator, "n17_collator", "install_prepared_collator", {}),
            ):
                if enabled:
                    if self.policy is None:
                        raise ValueError("Policy preprocessing options require policy=...")
                    from importlib import import_module

                    installer = getattr(import_module(f"oneflow_policy.infer.gr00t.{module}"), name)
                    self.restores.append(installer(self.policy, **kwargs))

    def velocity(self, *args, **kwargs):
        with option_scope(self.options):
            return self.velocity_engine.velocity(*args, **kwargs)

    def warm_trajectory(self, *args, **kwargs):
        with option_scope(self.options):
            return self.velocity_engine.warm_trajectory(*args, **kwargs)

    def _executor(self, *args, **kwargs):
        with option_scope(self.options):
            return self.velocity_engine._executor(*args, **kwargs)

    def close(self):
        error = None
        while self.restores:
            try:
                self.restores.pop()()
            except BaseException as caught:
                error = error or caught
        if self.velocity_engine is not None:
            self.velocity_engine.executors.clear()
            self.velocity_engine.warm_executors.clear()
            self.velocity_engine.time_grids.clear()
        self.pipeline = self.backbone = self.features = None
        if error is not None:
            raise error
