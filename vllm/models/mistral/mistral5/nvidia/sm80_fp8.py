# SPDX-License-Identifier: Apache-2.0
"""E4M3 <-> float conversion in integer arithmetic, for SM 8.0.

Triton below SM 8.9 has no `fp8e4nv` type, so a kernel that converts an
`fp8_ds_mla` KV row with `.to(tl.float8e4nv)` or loads it through a
`float8_e4m3fn` pointer fails to compile:

    ValueError: type fp8e4nv not supported in this architecture.
    The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')

Nothing about the *format* needs hardware support, though: E4M3 is 1 sign bit, 4
exponent bits (bias 7) and 3 mantissa bits, so it converts with shifts and masks.
These two helpers do that, letting the sparse-MQA kernels keep an FP8 KV cache on
Ampere -- worth about 1.94x the context per byte, since a cached row is then 528
bytes instead of 1024.

Both directions are bit-exact against PyTorch's own `float8_e4m3fn` conversion
(see `scripts/test_sm80_fp8.py`): E4M3 carries 4 significant bits, so every finite
value is exact in BF16 and in FP32, and the quantizer rounds to nearest even like
the hardware does.

The two E4M3 NaN encodings (0x7F, 0xFF) are not handled: the writer clamps to
+-448, so they never reach the cache.
"""

import functools

import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=1)
def sm80_fp8_fallback() -> bool:
    """Whether this device needs the integer path (CUDA below SM 8.9)."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() < (8, 9)


@triton.jit
def e4m3_bits_to_f32(b):
    """Raw E4M3 bytes -> FP32. Zero bytes map to +0.0, so a masked load may
    use `other=0`."""
    x = b.to(tl.int32)
    sign = (x >> 7) & 1
    exp4 = (x >> 3) & 0x0F
    man3 = x & 0x07
    # Normal: rebias the exponent (7 -> 127) and left-align the mantissa.
    bits = (sign << 31) | ((exp4 + 120) << 23) | (man3 << 20)
    norm = bits.to(tl.float32, bitcast=True)
    # Subnormal (exp4 == 0): man3 * 2^-9, exact in FP32 and in BF16.
    sub = man3.to(tl.float32) * 0.001953125
    sub = tl.where(sign == 1, -sub, sub)
    return tl.where(exp4 == 0, sub, norm)


@triton.jit
def f32_to_e4m3_bits(x):
    """FP32 in [-448, 448] -> raw E4M3 bytes, round-to-nearest-even."""
    bits = x.to(tl.float32).to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    mag = bits & 0x7FFFFFFF
    e32 = mag >> 23
    m23 = mag & 0x7FFFFF
    # Normal: drop 20 mantissa bits, rounding to nearest even.
    m3 = m23 >> 20
    rem = m23 & 0xFFFFF
    up = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))
    m3 = m3 + up.to(tl.int32)
    e4 = e32 - 120
    carry = m3 > 7  # rounding overflowed the mantissa
    m3 = tl.where(carry, 0, m3)
    e4 = tl.where(carry, e4 + 1, e4)
    norm = sign | (e4 << 3) | m3
    # Subnormal (|x| < 2^-6): a multiple of 2^-9, again nearest-even.
    a = tl.abs(x).to(tl.float32) * 512.0
    fl = tl.floor(a)
    fr = a - fl
    step = tl.where((fr > 0.5) | ((fr == 0.5) & ((fl.to(tl.int32) & 1) == 1)), 1.0, 0.0)
    # Rounding may carry 7 -> 8, which is exactly the smallest normal (0x08):
    # E4M3 runs continuously from the largest subnormal into it, so the byte is
    # already right and must not be clamped back down to 7.
    sub = sign | tl.minimum(fl + step, 8.0).to(tl.int32)
    out = tl.where(e4 >= 1, norm, sub)
    # The callers clamp first, so this only guards against a rounding carry at 448.
    out = tl.where(e4 > 15, sign | 0x7E, out)
    return out.to(tl.uint8)
