"""Instance-owned OpenWAM plans, preprocessing and shared sampler graphs."""

import torch

from oneflow_policy.infer.openwam.isolated import IsolatedEngine
from oneflow_policy.infer.openwam.options import OpenWAMOptions


class OpenWAMEngine(IsolatedEngine):
    def __init__(self, model, sampler, *, mode, options=None, policy=None):
        self.options = options or OpenWAMOptions()
        if self.options.plan == "accepted_v2" and model.dtype != torch.bfloat16:
            raise ValueError("accepted_v2 requires the recorded BF16 model; use portable otherwise")
        if self.options.refine_graph is True and mode != "model_deep_tuned":
            raise ValueError("Explicit refine_graph=True requires model_deep_tuned")
        if (
            self.options.plan != "portable" or self.options.gpu_pixels
        ) and mode != "model_deep_tuned":
            raise ValueError("Accepted OpenWAM plans and GPU pixels require model_deep_tuned")
        if self.options.gpu_pixels and policy is None:
            raise ValueError("OpenWAM GPU pixels require policy=ObsPreprocessor")
        self.sampler, self.policy, self.mode = sampler, policy, mode
        self.restores, self.refine_runner, self.pixels = [], None, None
        self.request_checks = None
        self.inference_dispatch_installed = False
        super().__init__(model, fused=mode != "cuda_graph", tune=mode == "model_deep_tuned")

    def hook(self, target, name, value):
        present, original = name in target.__dict__, target.__dict__.get(name)

        def restore():
            if present:
                setattr(target, name, original)
            elif name in target.__dict__:
                delattr(target, name)

        self.restores.append(restore)
        setattr(target, name, value)

    def install(self):
        from oneflow_policy.infer.common.wan_execution import NativeGuard
        from oneflow_policy.infer.openwam.refine import RefineGraph

        self.architecture.video_backbone.vae = self.image_vae.vae
        if self.options.plan != "portable":
            from oneflow_policy.infer.openwam.fixed import install_fixed

            install_fixed(
                self, plan_name=self.options.plan, cutlass_include=self.options.cutlass_include
            )
        self.install_features()
        use_refine_graph = (
            self.options.refine_graph if self.options.refine_graph is not None else True
        )
        if use_refine_graph and self.mode == "model_deep_tuned":
            self.refine_runner = RefineGraph(self, self.sampler)
            self.hook(self.sampler, "refine", self.refine_runner)
        if self.mode == "model_deep_tuned":
            native_eval = self.architecture.eval
            watch = self.features.get("metadata_watch", False)
            guard = NativeGuard((self.architecture,), fast=True, watch=watch)

            def checked_eval():
                nonlocal guard
                try:
                    guard.check()
                except RuntimeError:
                    native_eval()
                    guard = NativeGuard((self.architecture,), fast=True, watch=watch)
                return self.architecture

            self.hook(self.architecture, "eval", checked_eval)
        if self.options.gpu_pixels:
            from oneflow_policy.infer.openwam.pixels import PixelPipeline

            self.pixels = PixelPipeline(self)
            self.pixels.install(self.policy)

    def install_features(self):
        """Independent runtime/fusion features; fixed GEMM choices stay separate."""
        self.following_norm = self.features.get("following_norm", False)
        if self.features.get("metadata_watch", False):
            self.guard.enable_watch()
        if self.features.get("inference_dispatch", False) and not getattr(
            self, "inference_dispatch_installed", False
        ):
            from oneflow_policy.infer.openwam.request import inference_request

            self.hook(self.architecture, "generate", inference_request(self.architecture.generate))
            self.inference_dispatch_installed = True
        if self.features.get("time_precomputation", False) and self.time_precomputation is None:
            from oneflow_policy.infer.openwam.invariants import TimePrecomputation

            self.time_precomputation = TimePrecomputation(self)
        if self.features.get("vae_attention", False):
            self.image_vae.graph.forward = self.image_vae.encode_attention
        if self.features.get("asynchronous_requests", False):
            self.asynchronous_requests = True
            if self.request_checks is None:
                from oneflow_policy.infer.openwam.request import RequestChecks

                self.request_checks = RequestChecks(fused=self.features.get("fused_finite", False))
                self.hook(self.sampler, "_validate_request_input", self.request_checks.input)
                self.hook(self.sampler, "_validate_request_output", self.request_checks.output)
                self.hook(self.sampler, "sample", self.request_checks.wrap(self.sampler.sample))
            else:
                self.request_checks.fused = self.features.get("fused_finite", False)

    def close(self):
        error = None
        while self.restores:
            try:
                self.restores.pop()()
            except BaseException as caught:
                error = error or caught
        for name in ("pixels", "refine_runner", "time_precomputation", "request_checks"):
            component = getattr(self, name)
            if component is not None:
                try:
                    component.close()
                except BaseException as caught:
                    error = error or caught
                setattr(self, name, None)
        super().close()
        if error is not None:
            raise error
