# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral 5."""

from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import build_linear_method
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod


class Mistral5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Linears that checkpoints never quantize are built without a quant config.
    """

    def __init__(self, mxfp8_linears: bool, linears_ct: dict | None = None) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears
        # INT8/INT4 linears (compressed-tensors schemes); routed experts stay MXFP4
        self.linears_ct = None
        if linears_ct:
            from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
                CompressedTensorsConfig,
            )

            self.linears_ct = CompressedTensorsConfig.from_config(linears_ct)

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral5"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # SM80: MXFP4 experts run on Marlin; the other linears stay BF16 below SM90.
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Mistral5QuantConfig":
        from vllm.platforms import current_platform

        # SM80: MXFP8 linears need SM90+; below that the BF16 weights load as is.
        return cls(
            config["mxfp8_linears"] and current_platform.has_device_capability(90),
            config.get("linears_ct"),
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.linears_ct is not None:
                self.linears_ct.packed_modules_mapping = self.packed_modules_mapping
                return (
                    self.linears_ct.get_quant_method(layer, prefix)
                    or UnquantizedLinearMethod()
                )
            if self.mxfp8_linears:
                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None
