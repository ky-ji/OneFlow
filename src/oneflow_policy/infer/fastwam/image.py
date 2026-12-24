"""Native RoboTwin camera composition on CUDA, with exact uint8 filter results.

The filter support, 22-bit coefficients and intermediate byte rounding follow
Pillow Resample.c (MIT-CMU). Interpolation and model input precision stay native.
"""

import math
import threading

import numpy as np
import torch

from oneflow_policy.infer.common.execution import GraphForward


def coefficients(source, target):
    scale = source / target
    spread = max(scale, 1.0)
    taps = math.ceil(spread) * 2 + 1
    indices = np.zeros((target, taps), np.int32)
    weights = np.zeros((target, taps), np.int32)
    for out in range(target):
        center = (out + 0.5) * scale
        lo = max(0, int(center - spread + 0.5))
        hi = min(source, int(center + spread + 0.5))
        values = [max(0.0, 1.0 - abs((pos - center + 0.5) / spread)) for pos in range(lo, hi)]
        total = sum(values)
        for tap, (pos, value) in enumerate(zip(range(lo, hi), values)):
            indices[out, tap] = pos
            weights[out, tap] = int(0.5 + (value / total) * (1 << 22))
    return indices, weights


def resize(raw, height, width, plan):
    import triton
    from oneflow_policy.infer.fastwam.image_kernels import axis

    ih, iw = raw.shape[:2]
    if iw != width:
        ix, wx = plan[0]
        out = torch.empty((ih, width, 3), dtype=torch.uint8, device=raw.device)
        axis[(triton.cdiv(out.numel(), 256),)](
            raw, ix, wx, out, ih, iw, width, wx.shape[1], True, 256
        )
        raw = out
    if ih != height:
        iy, wy = plan[1]
        out = torch.empty((height, width, 3), dtype=torch.uint8, device=raw.device)
        axis[(triton.cdiv(out.numel(), 256),)](
            raw, iy, wy, out, ih, width, height, wy.shape[1], False, 256
        )
        raw = out
    return raw


class GPUImageComposer:
    def __init__(self, native, device, dtype, *, prepared_buffers=False):
        self.native, self.device, self.dtype = native, device, dtype
        self.prepared_buffers = prepared_buffers
        self.packed_pinned = self.buffer_views = None
        self.prepared_uploads = self.prepared_replays = 0
        self.plans = self.key = None
        self.buffers = []
        self.lock = threading.RLock()
        self.graph = GraphForward(self.forward_packed if prepared_buffers else self.forward)
        self.transfer = torch.cuda.Event()
        self.pending = self.closed = False

    def forward_packed(self, raw):
        offsets, values = 0, []
        for shape in self.key:
            size = math.prod(shape)
            values.append(raw.narrow(0, offsets, size).view(shape))
            offsets += size
        return self.forward(*values)

    def forward(self, head, left, right):
        import triton
        from oneflow_policy.infer.fastwam.image_kernels import compose

        values = [
            resize(raw, h, w, plan)
            for raw, (h, w), plan in zip(
                (head, left, right), ((256, 320), (128, 160), (128, 160)), self.plans
            )
        ]
        out = torch.empty((1, 3, 384, 320), dtype=self.dtype, device=self.device)
        compose[(triton.cdiv(out.numel(), 256),)](
            *values, out, self.dtype == torch.bfloat16, 256, enable_fp_fusion=False
        )
        return out

    def __call__(self, observation):
        with self.lock:
            if self.closed:
                raise RuntimeError("GPU image composer is closed")
            sources = [
                observation["observation"][name]["rgb"]
                for name in ("head_camera", "left_camera", "right_camera")
            ]
            if self.dtype not in (torch.bfloat16, torch.float32) or any(
                not isinstance(raw, np.ndarray)
                or raw.ndim != 3
                or raw.shape[-1] != 3
                or min(raw.shape[:2]) < 1
                for raw in sources
            ):
                return self.native(observation)
            arrays = [np.ascontiguousarray(raw, dtype=np.uint8) for raw in sources]
            if self.pending:
                self.transfer.synchronize()
            key = tuple(raw.shape for raw in arrays)
            if key != self.key:
                self.graph.clear()
                self.plans = [
                    tuple(
                        tuple(
                            torch.from_numpy(value).to(self.device)
                            for value in coefficients(source, target)
                        )
                        for source, target in ((raw.shape[1], w), (raw.shape[0], h))
                    )
                    for raw, (h, w) in zip(arrays, ((256, 320), (128, 160), (128, 160)))
                ]
                if self.prepared_buffers:
                    sizes = [raw.size for raw in arrays]
                    self.packed_pinned = torch.empty(sum(sizes), dtype=torch.uint8, pin_memory=True)
                    self.buffers = list(self.packed_pinned.split(sizes))
                    self.buffer_views = [
                        buffer.numpy().reshape(raw.shape)
                        for buffer, raw in zip(self.buffers, arrays)
                    ]
                else:
                    self.buffers = [
                        torch.empty(raw.shape, dtype=torch.uint8, pin_memory=True) for raw in arrays
                    ]
                self.key = key
            if self.prepared_buffers:
                for array, destination in zip(arrays, self.buffer_views):
                    np.copyto(destination, array, casting="no")
                if self.graph.graph is None:
                    result = self.graph(raw=self.packed_pinned.to(self.device, non_blocking=True))
                else:
                    # The graph owns this static input. Refresh every camera
                    # with one H2D copy; avoid temporary GPU inputs and D2D copies.
                    self.graph.inputs[0].copy_(self.packed_pinned, non_blocking=True)
                    self.graph.graph.replay()
                    self.graph.replays += 1
                    self.prepared_replays += 1
                    result = self.graph.outputs.clone()
                self.prepared_uploads += 1
                # Retain independent public outputs, including across streams.
                self.transfer.record()
                self.pending = True
                return result
            tensors = []
            for array, pinned in zip(arrays, self.buffers):
                pinned.copy_(torch.from_numpy(array))
                tensors.append(pinned.to(self.device, non_blocking=True))
            self.transfer.record()
            self.pending = True
            return self.graph(head=tensors[0], left=tensors[1], right=tensors[2])

    def close(self):
        with self.lock:
            if self.closed:
                return
            torch.cuda.synchronize(self.device)
            self.graph.clear()
            self.graph.forward = None
            self.buffers = self.plans = self.native = None
            self.packed_pinned = self.buffer_views = None
            self.closed = True
