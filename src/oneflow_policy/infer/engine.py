"""Public inference owner: switching, native restoration and model dispatch."""

from contextlib import nullcontext
import threading

from oneflow_policy.infer.config import environment_switch, normalize_backend, validate_mode
from oneflow_policy.infer.registry import create_engine, resolve_mode
from oneflow_policy.infer.capabilities import validate_options


class Infer:
    """Wrap an already loaded model and its existing sampler on one device.

    Calls retain each backend's model entrypoint (MFP ``sampler.sample``,
    GR00T N1.7 ``model.get_action`` or outer ``policy.get_action``, Xiaomi
    ``ModelAdapter``, OpenWAM ``sampler.sample`` / ``model.generate``, or
    Fast-WAM ``model.infer_action``). Switching preserves the sampler, history,
    precision, and random generators. Model-specific hooks are installed and
    restored transactionally here.
    """

    def __init__(
        self,
        model,
        backend,
        *,
        sampler=None,
        accelerate=False,
        mode="auto",
        options=None,
        policy=None,
    ):
        if type(accelerate) is not bool:
            raise ValueError("accelerate must be boolean")
        self.backend = normalize_backend(backend)
        validate_options(self.backend, options, policy)
        self.model = model
        self.sampler = sampler if sampler is not None else getattr(model, "_oneflow_sampler", None)
        if self.backend == "gr00t_n17":
            attached = getattr(getattr(model, "action_head", None), "_oneflow_n17_sampler", None)
            if self.sampler is None:
                self.sampler = attached
            elif self.sampler is not attached:
                raise ValueError("N1.7 sampler must be attached to this model's action head")
        self.options, self.policy = options, policy
        self.requested_mode = validate_mode(mode)
        self._native_adapter = None
        if self.backend == "xiaomi" and self.sampler is not None:
            from oneflow_policy.backends.xiaomi_model import ModelAdapter

            self._native_adapter = ModelAdapter(model, self.sampler.config, sampler=self.sampler)
        self._engine = None
        self._mode = "native"
        self._lock = threading.RLock()
        self.closed = False
        if getattr(model, "_oneflow_infer", None) is not None:
            raise ValueError("Model already has an Infer owner; use its set_acceleration method")
        if self.sampler is not None:
            if getattr(self.sampler, "_infer", None) is not None:
                raise ValueError("Sampler already has an Infer owner")
            if getattr(self.sampler, "engine", None) is not None:
                raise ValueError("Close the existing sampler engine before attaching Infer")
            if (
                self.backend == "fastwam"
                and getattr(model, "_oneflow_sampler", None) is not self.sampler
            ):
                raise ValueError(
                    "FastWAM model._oneflow_sampler must identify the supplied sampler"
                )
        model._oneflow_infer = self
        if self.sampler is not None:
            self.sampler._infer = self
        try:
            self.set_acceleration(accelerate)
        except BaseException:
            self.close()
            raise

    @property
    def accelerated(self):
        return self._engine is not None

    @property
    def mode(self):
        return self._mode

    @property
    def engine(self):
        """Current internal operator, exposed for diagnostics only."""
        return self._engine

    def describe(self):
        """Serializable execution identity, suitable for benchmark reports."""
        from dataclasses import asdict, is_dataclass

        config = getattr(self.sampler, "config", None)
        options = getattr(self._engine, "options", self.options)

        def serializable(value):
            if is_dataclass(value):
                value = asdict(value)
            if isinstance(value, dict):
                return {key: serializable(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [serializable(item) for item in value]
            if callable(value):
                return f"{value.__module__}.{value.__qualname__}"
            return value

        return dict(
            backend=self.backend,
            mode=self.mode,
            requested_mode=self.requested_mode,
            accelerated=self.accelerated,
            sampler=asdict(config) if is_dataclass(config) else None,
            options=serializable(options),
            operator_design=serializable(getattr(self._engine, "operator_design", None)),
            plan=getattr(self._engine, "plan_record", None),
        )

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Infer is closed")

    def _device_context(self):
        # Native helpers may allocate streams without an explicit device argument.
        # Scope them to this model and restore the caller's current device.
        parameter = (
            next(self.model.parameters(), None) if hasattr(self.model, "parameters") else None
        )
        if parameter is None or parameter.device.type != "cuda":
            return nullcontext()
        import torch

        return torch.cuda.device(parameter.device)

    def _disable(self):
        engine = self._engine
        if engine is not None:
            with self._device_context():
                engine.close()
            if getattr(self.sampler, "engine", None) is engine:
                self.sampler.engine = None
        self._engine = None
        self._mode = "native"

    def _install(self, engine):
        if hasattr(engine, "install"):
            engine.install()
        elif self.backend == "fastwam":
            self.model.encode_prompt = engine.encode_prompt
            if hasattr(engine, "image_vae"):
                self.model.vae = engine.image_vae.vae
                self.model.mot.prefill_video_cache_tensor = engine.prefill_video_cache_tensor

    def set_acceleration(self, enabled, *, mode=None):
        """Enable/disable in place. Re-enabling constructs fresh graphs and caches."""
        if type(enabled) is not bool:
            raise ValueError("enabled must be boolean")
        requested = validate_mode(mode if mode is not None else self.requested_mode)
        with self._lock, self._device_context():
            self._check_open()
            if not enabled:
                self._disable()
                self.requested_mode = requested
                return self
            if self.sampler is None:
                raise ValueError("Attach the model's OneFlow sampler before enabling acceleration")
            selected = resolve_mode(self.backend, self.model, requested, self.sampler)
            if self.accelerated and selected == self._mode:
                self.requested_mode = requested
                return self
            device = next(self.model.parameters()).device
            if device.type != "cuda" and not (device.type == "cpu" and selected == "eager"):
                raise ValueError(
                    "Hardware acceleration requires a loaded CUDA model; CPU supports eager only"
                )
            previous_mode = self._mode if self.accelerated else None
            self._disable()
            extra = {}
            if self.backend in ("fastwam", "openwam", "gr00t_n17", "xiaomi"):
                extra = dict(options=self.options, policy=self.policy)
            try:
                engine = create_engine(
                    self.backend,
                    self.model,
                    [str(device)],
                    mode=selected,
                    sampler=self.sampler,
                    **extra,
                )
                try:
                    self._install(engine)
                except BaseException:
                    engine.close()
                    raise
            except BaseException:
                # Best-effort restoration of the previously active mode on failed switch.
                if previous_mode is not None:
                    try:
                        prev_engine = create_engine(
                            self.backend,
                            self.model,
                            [str(device)],
                            mode=previous_mode,
                            sampler=self.sampler,
                            **extra,
                        )
                        try:
                            self._install(prev_engine)
                        except BaseException:
                            prev_engine.close()
                            raise
                        self.sampler.engine = self._engine = prev_engine
                        self._mode = previous_mode
                    except BaseException:
                        pass
                raise
            self.sampler.engine = self._engine = engine
            self._mode, self.requested_mode = selected, requested
            return self

    def __call__(self, *args, **kwargs):
        with self._lock, self._device_context():
            self._check_open()
            if self.backend == "gr00t_n17":
                return self.model.get_action(*args, **kwargs)
            if self.backend == "xiaomi":
                if self._native_adapter is None:
                    raise ValueError("Xiaomi requires its OneFlow sampler")
                return (self._engine or self._native_adapter)(*args, **kwargs)
            if self.backend == "fastwam":
                return self.model.infer_action(*args, **kwargs)
            if self.sampler is None:
                raise ValueError("Inference requires the model's OneFlow sampler")
            if self.backend == "mfp":
                return self.sampler.sample(*args, **kwargs)
            return self.sampler.sample(self.model, *args, **kwargs)

    def predict_raw(self, noise, observation, context, *, generator=None):
        """CPU RGB observation to CPU action using the verified native context."""
        with self._lock, self._device_context():
            self._check_open()
            if self.backend != "mfp" or self.sampler is None:
                raise ValueError("Raw RGB requests require FM/MFP and its native context")
            if self._engine is not None and hasattr(self._engine, "predict_raw"):
                return self._engine.predict_raw(noise, observation, context, generator=generator)
            normalized = context.normalize_observation(observation)
            action = self.sampler.sample(noise, normalized, generator=generator)
            begin = context.native_config.task.obs_steps - 1
            return context.decode(action[:, begin : begin + self.sampler.advance])

    def reset(self, *args, **kwargs):
        with self._lock, self._device_context():
            self._check_open()
            if self.sampler is not None:
                return self.sampler.reset(*args, **kwargs)

    def close(self):
        with self._lock, self._device_context():
            if self.closed:
                return
            self._disable()
            if getattr(self.model, "_oneflow_infer", None) is self:
                del self.model._oneflow_infer
            if self.sampler is not None and getattr(self.sampler, "_infer", None) is self:
                del self.sampler._infer
            self.closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()


def attach_from_environment(backend, model, sampler):
    """Adapter hook; explicit native Infer remains attached and overrides the env."""
    owner = getattr(sampler, "_infer", None)
    if owner is not None:
        return owner
    settings = environment_switch()
    if settings is None:
        return None
    enabled, mode, devices = settings
    if enabled and devices is not None:
        if len(devices) != 1:
            raise ValueError("Infer supports one GPU per process")
        if str(next(model.parameters()).device) != devices[0]:
            raise ValueError("The accelerator device must contain the loaded native model")
    return Infer(model, backend, sampler=sampler, accelerate=enabled, mode=mode)
