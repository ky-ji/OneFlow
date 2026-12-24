"""Validated FP32 native observations with one owned transfer per request."""

import threading
import numpy as np
import torch
from oneflow_policy.infer.mfp.host import extension


class PackedObservation:
    """Reuse pinned staging, never reuse caller-visible GPU observations.

    Each transfer records an event; staging cannot be written again until that
    transfer completes, even if the caller changes CUDA streams. The original
    NumPy blank-image test is retained exactly (including reduction rounding).
    """

    def __init__(self, task, normalizers, device):
        self.task, self.normalizers = task, normalizers
        self.state = getattr(task, "obs_type", None) == "state"
        if self.state:
            self.keys = ("state",)
            self.shapes = [(task.obs_steps, task.obs_dim)]
            self.images = [False]
        else:
            self.keys = tuple(task.shape_meta.obs)
            self.shapes = [(task.obs_steps, *task.shape_meta.obs[k].shape) for k in self.keys]
            self.images = [task.shape_meta.obs[k].get("type") == "rgb" for k in self.keys]
        if not all(
            type(normalizers[k]).__name__ == ("ImageNormalizer" if image else "MinMaxNormalizer")
            for k, image in zip(self.keys, self.images)
        ):
            raise ValueError("Packed observations require native image/min-max normalizers")
        self.sizes = [int(np.prod(shape)) for shape in self.shapes]
        self.host = torch.empty(sum(self.sizes), dtype=torch.float32, pin_memory=True)
        self.array = self.host.numpy()
        self.device = torch.device(device)
        self.event = None
        self.lock = threading.Lock()
        self.prepare = extension().prepare
        self.empty = np.empty(0, dtype=np.float32)
        self.reusable = torch.empty(sum(self.sizes), dtype=torch.float32, device=self.device)
        self.views = {
            k: value.view(1, *shape)
            for k, value, shape in zip(self.keys, self.reusable.split(self.sizes), self.shapes)
        }

    def __call__(self, obs, *, reuse=False, counters=None):
        with self.lock:
            if self.state:
                if isinstance(obs, dict):
                    raise ValueError("State requires the native observation history array")
                # Match State Context.normalize_observation's conversion before
                # min/max arithmetic, including native float64 histories.
                obs = {"state": np.asarray(obs, dtype=np.float32)}
            if not isinstance(obs, dict) or set(obs) != set(self.keys):
                raise ValueError("Actual image observation keys disagree with shape_meta")
            values = [np.asarray(obs[k]) for k in self.keys]
            for value, shape, image in zip(values, self.shapes, self.images):
                if value.shape != tuple(shape):
                    raise ValueError("Invalid native observation shape")
                if (
                    image
                    and value.dtype != np.float32
                    and (not np.isfinite(value).all() or value.min() < 0 or value.max() > 1)
                ):
                    raise ValueError("Invalid native observation")
                if image and value.dtype != np.float32 and value[-1].std() == 0:
                    raise ValueError("Missing, blank, or unscaled RGB")
            original_fp32 = [v.dtype == np.float32 for v in values]
            values = [
                np.ascontiguousarray(
                    v, dtype=np.float64 if not image and v.dtype == np.float64 else np.float32
                )
                for v, image in zip(values, self.images)
            ]
            if self.event is not None:
                self.event.synchronize()
            ranges = [
                self.empty if image else self.normalizers[k].range
                for k, image in zip(self.keys, self.images)
            ]
            minima = [
                self.empty if image else self.normalizers[k].min
                for k, image in zip(self.keys, self.images)
            ]
            need_std, lows, highs = self.prepare(values, ranges, minima, self.images, self.array)
            for value, check, fp32 in zip(values, need_std, original_fp32):
                if check and fp32 and value[-1].std() == 0:
                    raise ValueError("Missing, blank, or unscaled RGB")
            if counters is not None:
                for key, shape, image, low, high in zip(
                    self.keys, self.shapes, self.images, lows, highs
                ):
                    if image:
                        record = counters.setdefault(
                            key, dict(batches=0, min=low, max=high, shape=list(shape))
                        )
                        record.update(
                            batches=record["batches"] + 1,
                            min=min(record["min"], low),
                            max=max(record["max"], high),
                        )
            if reuse:
                result = self.reusable.copy_(self.host, non_blocking=True)
            else:
                result = self.host.to(self.device, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record(torch.cuda.current_stream(self.device))
            if reuse:
                return self.views["state"] if self.state else self.views
            views = {
                k: value.view(1, *shape)
                for k, value, shape in zip(self.keys, result.split(self.sizes), self.shapes)
            }
            return views["state"] if self.state else views
