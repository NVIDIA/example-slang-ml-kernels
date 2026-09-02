# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open

FORCE_MATH_SDP = False
FORCE_MANUAL_ATTN = False
DISABLE_TF32 = False

@contextmanager
def maybe_force_math_sdp():
    if FORCE_MATH_SDP and torch.cuda.is_available() and hasattr(torch.backends.cuda, "sdp_kernel"):
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            yield
    else:
        yield

def manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, vf).to(q.dtype)
    if return_scores:
        return out, scores, attn
    return out

@dataclass
class Flux2Config:
    in_channels: int
    num_layers: int
    num_single_layers: int
    num_heads: int
    head_dim: int
    joint_attention_dim: int
    out_channels: int
    mlp_ratio: float
    eps: float
    rope_theta: float
    timestep_channels: int
    axes_dims_rope: List[int]
    patch_size: int
    guidance_embeds: bool

    @property
    def inner_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def mlp_hidden_dim(self) -> int:
        return int(round(self.inner_dim * self.mlp_ratio))

class TensorStore:
    def __init__(self, path: str, cache_device: bool = False):
        self.path = path
        self.cache_device = cache_device
        self._file = safe_open(path, framework="pt", device="cpu")
        self._cpu_cache = {}
        self._device_cache = {}

    def keys(self):
        return list(self._file.keys())

    def has(self, name: str) -> bool:
        return name in self._file.keys()

    def get(self, name: str, device=None, dtype=None):
        if name not in self._cpu_cache:
            self._cpu_cache[name] = self._file.get_tensor(name)
        tensor = self._cpu_cache[name]
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        if device is None:
            return tensor
        cache_key = (name, str(device), str(dtype) if dtype is not None else None)
        if self.cache_device and cache_key in self._device_cache:
            return self._device_cache[cache_key]
        tensor = tensor.to(device)
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        if self.cache_device:
            self._device_cache[cache_key] = tensor
        return tensor

    def get_scalar(self, name: str, default: float = 1.0) -> float:
        if not self.has(name):
            return default
        value = self.get(name)
        return float(value.item())

def make_scale_name(weight_name: str, suffix: str) -> str:
    if weight_name.endswith(".weight"):
        return weight_name[:-len(".weight")] + suffix
    return weight_name + suffix

def load_json(path: str):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def infer_config_from_weights(store: TensorStore) -> Flux2Config:
    keys = store.keys()

    def find_block_count(prefix: str) -> int:
        pattern = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.")
        max_idx = -1
        for key in keys:
            match = pattern.match(key)
            if match:
                max_idx = max(max_idx, int(match.group(1)))
        return max_idx + 1

    num_layers = find_block_count("double_blocks")
    num_single_layers = find_block_count("single_blocks")

    img_in_weight = store.get("img_in.weight")
    in_channels = int(img_in_weight.shape[1])
    inner_dim = int(img_in_weight.shape[0])

    out_weight = store.get("final_layer.linear.weight")
    out_channels = int(out_weight.shape[0])

    txt_in_weight = store.get("txt_in.weight")
    joint_attention_dim = int(txt_in_weight.shape[1])

    qk_scale = store.get("double_blocks.0.img_attn.norm.query_norm.scale")
    head_dim = int(qk_scale.numel())
    num_heads = inner_dim // head_dim

    time_weight = store.get("time_in.in_layer.weight")
    timestep_channels = int(time_weight.shape[1])

    mlp_weight = store.get("double_blocks.0.img_mlp.0.weight")
    mlp_hidden_dim = int(mlp_weight.shape[0] // 2)
    mlp_ratio = float(mlp_hidden_dim) / float(inner_dim)

    return Flux2Config(
        in_channels=in_channels,
        num_layers=num_layers,
        num_single_layers=num_single_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        joint_attention_dim=joint_attention_dim,
        out_channels=out_channels,
        mlp_ratio=mlp_ratio,
        eps=1e-6,
        rope_theta=2000.0,
        timestep_channels=timestep_channels,
        axes_dims_rope=[32, 32, 32, 32],
        patch_size=1,
        guidance_embeds=False,
    )

def load_config(config_path: str, store: TensorStore) -> Flux2Config:
    raw = load_json(config_path)
    if raw is None:
        return infer_config_from_weights(store)

    def get_int(key: str, default: int):
        value = raw.get(key, default)
        if value is None:
            return default
        return int(value)

    def get_float(key: str, default: float):
        return float(raw.get(key, default))

    def get_bool(key: str, default: bool):
        value = raw.get(key, default)
        if value is None:
            return default
        return bool(value)

    in_channels = get_int("in_channels", None)
    if in_channels is None:
        return infer_config_from_weights(store)

    num_heads = get_int("num_attention_heads", None)
    head_dim = get_int("attention_head_dim", None)
    if num_heads is None or head_dim is None:
        return infer_config_from_weights(store)

    joint_attention_dim = get_int("joint_attention_dim", None)
    if not joint_attention_dim:
        try:
            joint_attention_dim = int(store.get("txt_in.weight").shape[1])
        except Exception:
            joint_attention_dim = in_channels

    axes_dims_rope = raw.get("axes_dims_rope", [32, 32, 32, 32])
    if not isinstance(axes_dims_rope, list) or len(axes_dims_rope) == 0:
        axes_dims_rope = [32, 32, 32, 32]

    return Flux2Config(
        in_channels=in_channels,
        num_layers=get_int("num_layers", 0),
        num_single_layers=get_int("num_single_layers", 0),
        num_heads=num_heads,
        head_dim=head_dim,
        joint_attention_dim=joint_attention_dim,
        out_channels=get_int("out_channels", in_channels),
        mlp_ratio=get_float("mlp_ratio", 3.0),
        eps=get_float("eps", 1e-6),
        rope_theta=get_float("rope_theta", 2000.0),
        timestep_channels=get_int("timestep_guidance_channels", 256),
        axes_dims_rope=[int(x) for x in axes_dims_rope],
        patch_size=get_int("patch_size", 1),
        guidance_embeds=get_bool("guidance_embeds", False),
    )

def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1.0,
    scale: float = 1.0,
    max_period: int = 10000,
) -> torch.Tensor:
    if len(timesteps.shape) != 1:
        raise ValueError("Timesteps should be a 1D tensor.")
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb

def get_activation(name: str):
    if name == "silu":
        return torch.nn.functional.silu
    raise ValueError(f"Unsupported activation: {name}")

class FluxLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        self.input_scale: Optional[float] = None
        self.weight_scale: Optional[float] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        use_scales = self.weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and self.input_scale is not None
        input_scale = self.input_scale if self.input_scale is not None else 1.0
        weight_scale = self.weight_scale if self.weight_scale is not None else 1.0
        out = fp8_linear(x, self.weight, input_scale, weight_scale, use_scales, dequant_weight_only=False)
        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        return out

class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        act_fn: str = "silu",
        out_dim: int = None,
        sample_proj_bias: bool = True,
    ):
        super().__init__()
        self.linear_1 = FluxLinear(in_channels, time_embed_dim, bias=sample_proj_bias)
        self.act = get_activation(act_fn)
        time_embed_dim_out = out_dim if out_dim is not None else time_embed_dim
        self.linear_2 = FluxLinear(time_embed_dim, time_embed_dim_out, bias=sample_proj_bias)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.linear_1(sample)
        sample = self.act(sample)
        sample = self.linear_2(sample)
        return sample

class Timesteps(nn.Module):
    def __init__(self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float, scale: int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
            scale=self.scale,
        )

def get_1d_rotary_pos_embed(
    dim: int,
    pos: Union[np.ndarray, int, torch.Tensor],
    theta: float = 10000.0,
    use_real: bool = False,
    linear_factor: float = 1.0,
    ntk_factor: float = 1.0,
    repeat_interleave_real: bool = True,
    freqs_dtype: torch.dtype = torch.float32,
):
    if dim % 2 != 0:
        raise ValueError("Rotary dim must be even.")
    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)
    theta = theta * ntk_factor
    freqs = (
        1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=pos.device) / dim)) / linear_factor
    )
    freqs = torch.outer(pos, freqs)
    if use_real and repeat_interleave_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
        return freqs_cos, freqs_sin
    if use_real:
        freqs_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).float()
        freqs_sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).float()
        return freqs_cos, freqs_sin
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis

def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: Tuple[torch.Tensor, torch.Tensor],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
    sequence_dim: int = 2,
) -> torch.Tensor:
    if not use_real:
        raise ValueError("This implementation expects use_real=True for Flux2.")
    cos, sin = freqs_cis
    if sequence_dim == 2:
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
    elif sequence_dim == 1:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    else:
        raise ValueError("sequence_dim must be 1 or 2")
    cos, sin = cos.to(x.device), sin.to(x.device)
    if use_real_unbind_dim == -1:
        x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    elif use_real_unbind_dim == -2:
        x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
        x_rotated = torch.cat([-x_imag, x_real], dim=-1)
    else:
        raise ValueError("unsupported use_real_unbind_dim")
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)

class Flux2PosEmbed(nn.Module):
    def __init__(self, theta: float, axes_dim: List[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cos_out = []
        sin_out = []
        pos = ids.float()
        is_mps = ids.device.type == "mps"
        is_npu = ids.device.type == "npu"
        freqs_dtype = torch.float32 if (is_mps or is_npu) else torch.float64
        for i in range(len(self.axes_dim)):
            cos, sin = get_1d_rotary_pos_embed(
                self.axes_dim[i],
                pos[..., i],
                theta=self.theta,
                repeat_interleave_real=True,
                use_real=True,
                freqs_dtype=freqs_dtype,
            )
            cos_out.append(cos)
            sin_out.append(sin)
        freqs_cos = torch.cat(cos_out, dim=-1).to(ids.device)
        freqs_sin = torch.cat(sin_out, dim=-1).to(ids.device)
        return freqs_cos, freqs_sin

class Flux2TimestepGuidanceEmbeddings(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int, bias: bool = False, guidance_embeds: bool = True):
        super().__init__()
        self.time_proj = Timesteps(num_channels=in_channels, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(
            in_channels=in_channels,
            time_embed_dim=embedding_dim,
            sample_proj_bias=bias,
        )
        if guidance_embeds:
            self.guidance_embedder = TimestepEmbedding(
                in_channels=in_channels,
                time_embed_dim=embedding_dim,
                sample_proj_bias=bias,
            )
        else:
            self.guidance_embedder = None

    def forward(
        self,
        timestep: torch.Tensor,
        guidance: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if target_dtype is None:
            target_dtype = timestep.dtype
        timesteps_proj = self.time_proj(timestep.float())
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(target_dtype))
        if guidance is not None and self.guidance_embedder is not None:
            guidance_proj = self.time_proj(guidance.float())
            guidance_emb = self.guidance_embedder(guidance_proj.to(target_dtype))
            return timesteps_emb + guidance_emb
        return timesteps_emb

class Flux2Modulation(nn.Module):
    def __init__(self, dim: int, mod_param_sets: int = 2, bias: bool = False):
        super().__init__()
        self.mod_param_sets = mod_param_sets
        self.linear = FluxLinear(dim, dim * 3 * self.mod_param_sets, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, temb: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        mod = self.act_fn(temb)
        mod = self.linear(mod)
        if mod.ndim == 2:
            mod = mod.unsqueeze(1)
        mod_params = torch.chunk(mod, 3 * self.mod_param_sets, dim=-1)
        return tuple(mod_params[3 * i : 3 * (i + 1)] for i in range(self.mod_param_sets))

class Flux2SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return self.gate_fn(x1) * x2

class Flux2FeedForward(nn.Module):
    def __init__(self, dim: int, dim_out: Optional[int] = None, mult: float = 3.0, inner_dim: Optional[int] = None):
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out or dim
        self.linear_in = FluxLinear(dim, inner_dim * 2, bias=False)
        self.act_fn = Flux2SwiGLU()
        self.linear_out = FluxLinear(inner_dim, dim_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_in(x)
        x = self.act_fn(x)
        x = self.linear_out(x)
        return x

class AdaLayerNormContinuous(nn.Module):
    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-5, bias: bool = False):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = FluxLinear(conditioning_embedding_dim, embedding_dim * 2, bias=bias)
        self.norm = nn.LayerNorm(embedding_dim, eps=eps, elementwise_affine=False)

    def forward(self, x: torch.Tensor, conditioning_embedding: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.silu(conditioning_embedding).to(x.dtype))
        scale, shift = torch.chunk(emb, 2, dim=1)
        x = self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]
        return x

class Flux2Attention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        heads: int,
        dim_head: int,
        added_kv_proj_dim: Optional[int],
        eps: float,
    ):
        super().__init__()
        self.head_dim = dim_head
        self.inner_dim = dim_head * heads
        self.out_dim = query_dim
        self.heads = heads
        self.added_kv_proj_dim = added_kv_proj_dim

        self.to_q = FluxLinear(query_dim, self.inner_dim, bias=False)
        self.to_k = FluxLinear(query_dim, self.inner_dim, bias=False)
        self.to_v = FluxLinear(query_dim, self.inner_dim, bias=False)

        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)

        if added_kv_proj_dim is not None:
            self.add_q_proj = FluxLinear(added_kv_proj_dim, self.inner_dim, bias=False)
            self.add_k_proj = FluxLinear(added_kv_proj_dim, self.inner_dim, bias=False)
            self.add_v_proj = FluxLinear(added_kv_proj_dim, self.inner_dim, bias=False)
            self.norm_added_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
            self.norm_added_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
            self.to_add_out = FluxLinear(self.inner_dim, self.out_dim, bias=False)
        else:
            self.add_q_proj = None
            self.add_k_proj = None
            self.add_v_proj = None
            self.norm_added_q = None
            self.norm_added_k = None
            self.to_add_out = None

        self.to_out = nn.ModuleList([FluxLinear(self.inner_dim, self.out_dim, bias=False), nn.Identity()])

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        query = self.to_q(hidden_states)
        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        query = query.unflatten(-1, (self.heads, -1))
        key = key.unflatten(-1, (self.heads, -1))
        value = value.unflatten(-1, (self.heads, -1))

        query = self.norm_q(query)
        key = self.norm_k(key)
        if query.dtype != value.dtype:
            query = query.to(value.dtype)
        if key.dtype != value.dtype:
            key = key.to(value.dtype)

        if encoder_hidden_states is not None and self.added_kv_proj_dim is not None:
            encoder_query = self.add_q_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))
            encoder_key = self.add_k_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))
            encoder_value = self.add_v_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))
            encoder_query = self.norm_added_q(encoder_query)
            encoder_key = self.norm_added_k(encoder_key)
            if encoder_query.dtype != encoder_value.dtype:
                encoder_query = encoder_query.to(encoder_value.dtype)
            if encoder_key.dtype != encoder_value.dtype:
                encoder_key = encoder_key.to(encoder_value.dtype)
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        self._last_q_rot = query
        self._last_k_rot = key
        if encoder_hidden_states is not None and self.added_kv_proj_dim is not None:
            enc_len = encoder_hidden_states.shape[1]
            self._last_q_rot_txt = query[:, :enc_len]
            self._last_q_rot_img = query[:, enc_len:]
            self._last_k_rot_txt = key[:, :enc_len]
            self._last_k_rot_img = key[:, enc_len:]
        else:
            self._last_q_rot_txt = None
            self._last_k_rot_txt = None
            self._last_q_rot_img = query
            self._last_k_rot_img = key

        q = query.permute(0, 2, 1, 3)
        k = key.permute(0, 2, 1, 3)
        v = value.permute(0, 2, 1, 3)
        self._last_q_combined = q
        self._last_k_combined = k
        self._last_v_combined = v
        if FORCE_MANUAL_ATTN:
            hidden_states, scores, attn = manual_attention(
                q, k, v, 1.0 / math.sqrt(self.head_dim), return_scores=True
            )
            self._last_attn_scores_h0 = scores[:, 0]
            self._last_attn_probs_h0 = attn[:, 0]
        else:
            with maybe_force_math_sdp():
                hidden_states = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
                )
        hidden_states = hidden_states.permute(0, 2, 1, 3)
        self._last_attn_raw = hidden_states
        if encoder_hidden_states is not None and self.added_kv_proj_dim is not None:
            enc_len = encoder_hidden_states.shape[1]
            self._last_attn_raw_txt = hidden_states[:, :enc_len]
            self._last_attn_raw_img = hidden_states[:, enc_len:]
        else:
            self._last_attn_raw_txt = None
            self._last_attn_raw_img = hidden_states
        hidden_states = hidden_states.flatten(2, 3)

        if encoder_hidden_states is not None and self.added_kv_proj_dim is not None:
            enc_len = encoder_hidden_states.shape[1]
            encoder_hidden_states, hidden_states = hidden_states.split(
                [enc_len, hidden_states.shape[1] - enc_len], dim=1
            )
            encoder_hidden_states = self.to_add_out(encoder_hidden_states)

        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)

        if encoder_hidden_states is not None and self.added_kv_proj_dim is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states

class Flux2ParallelSelfAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        heads: int,
        dim_head: int,
        eps: float,
        mlp_ratio: float,
        mlp_mult_factor: int,
    ):
        super().__init__()
        self.head_dim = dim_head
        self.inner_dim = dim_head * heads
        self.out_dim = query_dim
        self.heads = heads
        self.mlp_hidden_dim = int(query_dim * mlp_ratio)
        self.mlp_mult_factor = mlp_mult_factor

        self.to_qkv_mlp_proj = FluxLinear(
            query_dim, self.inner_dim * 3 + self.mlp_hidden_dim * self.mlp_mult_factor, bias=False
        )
        self.mlp_act_fn = Flux2SwiGLU()
        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
        self.to_out = FluxLinear(self.inner_dim + self.mlp_hidden_dim, self.out_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        hidden_states = self.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * self.inner_dim, self.mlp_hidden_dim * self.mlp_mult_factor], dim=-1
        )
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (self.heads, -1))
        key = key.unflatten(-1, (self.heads, -1))
        value = value.unflatten(-1, (self.heads, -1))

        query = self.norm_q(query)
        key = self.norm_k(key)
        if query.dtype != value.dtype:
            query = query.to(value.dtype)
        if key.dtype != value.dtype:
            key = key.to(value.dtype)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        q = query.permute(0, 2, 1, 3)
        k = key.permute(0, 2, 1, 3)
        v = value.permute(0, 2, 1, 3)
        if FORCE_MANUAL_ATTN:
            hidden_states = manual_attention(q, k, v, 1.0 / math.sqrt(self.head_dim))
        else:
            with maybe_force_math_sdp():
                hidden_states = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
                )
        hidden_states = hidden_states.permute(0, 2, 1, 3)
        hidden_states = hidden_states.flatten(2, 3)
        self._last_attn_out = hidden_states

        mlp_hidden_states = self.mlp_act_fn(mlp_hidden_states)
        self._last_mlp_out = mlp_hidden_states
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        hidden_states = self.to_out(hidden_states)
        return hidden_states

class Flux2TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, mlp_ratio: float, eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.norm1_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux2Attention(
            query_dim=dim,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            eps=eps,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff = Flux2FeedForward(dim=dim, dim_out=dim, mult=mlp_ratio)
        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff_context = Flux2FeedForward(dim=dim, dim_out=dim, mult=mlp_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod_params_img: Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
        temb_mod_params_txt: Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = temb_mod_params_img
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = temb_mod_params_txt

        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = (1 + scale_msa) * norm_hidden_states + shift_msa
        norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states)
        norm_encoder_hidden_states = (1 + c_scale_msa) * norm_encoder_hidden_states + c_shift_msa

        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
        )

        hidden_states = hidden_states + gate_msa * attn_output
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp
        ff_output = self.ff(norm_hidden_states)
        hidden_states = hidden_states + gate_mlp * ff_output

        encoder_hidden_states = encoder_hidden_states + c_gate_msa * context_attn_output
        norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp) + c_shift_mlp
        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output
        return encoder_hidden_states, hidden_states

class Flux2SingleTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, mlp_ratio: float, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux2ParallelSelfAttention(
            query_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            eps=eps,
            mlp_ratio=mlp_ratio,
            mlp_mult_factor=2,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        temb_mod_params: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        split_hidden_states: bool = False,
        text_seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if encoder_hidden_states is not None:
            text_seq_len = encoder_hidden_states.shape[1]
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        mod_shift, mod_scale, mod_gate = temb_mod_params
        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift
        attn_output = self.attn(hidden_states=norm_hidden_states, image_rotary_emb=image_rotary_emb)
        hidden_states = hidden_states + mod_gate * attn_output

        if split_hidden_states:
            encoder_hidden_states, hidden_states = hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]
            return encoder_hidden_states, hidden_states
        return hidden_states

class Flux2Transformer2DModelTorch(nn.Module):
    def __init__(self, config: Flux2Config):
        super().__init__()
        self.config = config
        self.inner_dim = config.num_heads * config.head_dim
        out_channels = config.out_channels if config.out_channels is not None else config.in_channels

        self.time_guidance_embed = Flux2TimestepGuidanceEmbeddings(
            in_channels=config.timestep_channels,
            embedding_dim=self.inner_dim,
            bias=False,
            guidance_embeds=config.guidance_embeds,
        )
        self.double_stream_modulation_img = Flux2Modulation(self.inner_dim, mod_param_sets=2, bias=False)
        self.double_stream_modulation_txt = Flux2Modulation(self.inner_dim, mod_param_sets=2, bias=False)
        self.single_stream_modulation = Flux2Modulation(self.inner_dim, mod_param_sets=1, bias=False)

        self.x_embedder = FluxLinear(config.in_channels, self.inner_dim, bias=False)
        self.context_embedder = FluxLinear(config.joint_attention_dim, self.inner_dim, bias=False)

        self.transformer_blocks = nn.ModuleList(
            [
                Flux2TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_heads,
                    attention_head_dim=config.head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                Flux2SingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_heads,
                    attention_head_dim=config.head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                )
                for _ in range(config.num_single_layers)
            ]
        )

        self.pos_embed = Flux2PosEmbed(config.rope_theta, config.axes_dims_rope)
        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, eps=config.eps, bias=False)
        self.proj_out = FluxLinear(self.inner_dim, config.patch_size * config.patch_size * out_channels, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        guidance: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_txt_tokens = encoder_hidden_states.shape[1]

        timestep = timestep.float() * 1000
        if guidance is not None:
            guidance = guidance.float() * 1000

        temb = self.time_guidance_embed(timestep, guidance, target_dtype=hidden_states.dtype)
        double_stream_mod_img = self.double_stream_modulation_img(temb)
        double_stream_mod_txt = self.double_stream_modulation_txt(temb)
        single_stream_mod = self.single_stream_modulation(temb)[0]

        hidden_states = self.x_embedder(hidden_states)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]

        image_rotary_emb = self.pos_embed(img_ids)
        text_rotary_emb = self.pos_embed(txt_ids)
        concat_rotary_emb = (
            torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
            torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
        )

        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_mod_params_img=double_stream_mod_img,
                temb_mod_params_txt=double_stream_mod_txt,
                image_rotary_emb=concat_rotary_emb,
            )

        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        for block in self.single_transformer_blocks:
            hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=None,
                temb_mod_params=single_stream_mod,
                image_rotary_emb=concat_rotary_emb,
            )

        hidden_states = hidden_states[:, num_txt_tokens:, ...]
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)
        return output

def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    input_scale: float,
    weight_scale: float,
    use_scales: bool,
    dequant_weight_only: bool = False,
):
    if not use_scales:
        if weight.dtype != x.dtype:
            weight = weight.to(x.dtype)
        return torch.nn.functional.linear(x, weight)
    if input_scale == 0.0:
        raise ValueError("input_scale must be non-zero for FP8 linear")
    if dequant_weight_only:
        weight_dequant = weight.float() * weight_scale
        return torch.nn.functional.linear(x.float(), weight_dequant)
    q = x / input_scale
    max_val = float(torch.finfo(weight.dtype).max)
    q = torch.clamp(q, -max_val, max_val).to(weight.dtype)
    out = torch.nn.functional.linear(q.float(), weight.float())
    return out * (input_scale * weight_scale)

def build_ids(batch: int, txt_seq_len: int, img_seq_len_x: int, img_seq_len_y: int, device):
    img_seq_len = img_seq_len_x * img_seq_len_y
    txt_ids = torch.zeros((batch, txt_seq_len, 4), dtype=torch.long, device=device)
    txt_ids[:, :, 3] = torch.arange(txt_seq_len, device=device)

    img_ids = torch.zeros((batch, img_seq_len, 4), dtype=torch.long, device=device)
    positions = torch.arange(img_seq_len, device=device)
    img_ids[:, :, 1] = (positions // img_seq_len_x).unsqueeze(0)
    img_ids[:, :, 2] = (positions % img_seq_len_x).unsqueeze(0)
    return txt_ids, img_ids

def _infer_block_count(store: TensorStore, prefix: str) -> int:
    pattern = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.")
    max_idx = -1
    for key in store.keys():
        match = pattern.match(key)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1

def _get_weight(store: TensorStore, name: str, dtype: torch.dtype, dequant_fp8: bool) -> torch.Tensor:
    weight = store.get(name)
    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        if dequant_fp8:
            scale = store.get_scalar(make_scale_name(name, ".weight_scale"), 1.0)
            return (weight.float() * scale).to(dtype)
        return weight
    return weight.to(dtype)

def _get_module_by_path(model: nn.Module, path: str):
    current = model
    for part in path.split("."):
        if part.isdigit():
            current = current[int(part)]
        else:
            current = getattr(current, part)
    return current

def _apply_scales(model: nn.Module, module_path: str, store: TensorStore, weight_name: str, dequant_fp8: bool):
    if dequant_fp8:
        return
    input_scale_name = make_scale_name(weight_name, ".input_scale")
    weight_scale_name = make_scale_name(weight_name, ".weight_scale")
    if not (store.has(input_scale_name) and store.has(weight_scale_name)):
        return
    module = _get_module_by_path(model, module_path)
    if hasattr(module, "input_scale"):
        module.input_scale = store.get_scalar(input_scale_name, 1.0)
    if hasattr(module, "weight_scale"):
        module.weight_scale = store.get_scalar(weight_scale_name, 1.0)

def build_transformer_from_mlkl(
    store: TensorStore,
    config: Flux2Config,
    dtype: torch.dtype,
    dequant_fp8: bool,
):
    transformer = Flux2Transformer2DModelTorch(config)
    state: Dict[str, torch.Tensor] = {}
    scale_map: List[Tuple[str, str]] = []

    state["time_guidance_embed.timestep_embedder.linear_1.weight"] = _get_weight(
        store, "time_in.in_layer.weight", dtype, dequant_fp8
    )
    scale_map.append(("time_guidance_embed.timestep_embedder.linear_1", "time_in.in_layer.weight"))
    state["time_guidance_embed.timestep_embedder.linear_2.weight"] = _get_weight(
        store, "time_in.out_layer.weight", dtype, dequant_fp8
    )
    scale_map.append(("time_guidance_embed.timestep_embedder.linear_2", "time_in.out_layer.weight"))
    state["double_stream_modulation_img.linear.weight"] = _get_weight(
        store, "double_stream_modulation_img.lin.weight", dtype, dequant_fp8
    )
    scale_map.append(("double_stream_modulation_img.linear", "double_stream_modulation_img.lin.weight"))
    state["double_stream_modulation_txt.linear.weight"] = _get_weight(
        store, "double_stream_modulation_txt.lin.weight", dtype, dequant_fp8
    )
    scale_map.append(("double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin.weight"))
    state["single_stream_modulation.linear.weight"] = _get_weight(
        store, "single_stream_modulation.lin.weight", dtype, dequant_fp8
    )
    scale_map.append(("single_stream_modulation.linear", "single_stream_modulation.lin.weight"))
    state["x_embedder.weight"] = _get_weight(store, "img_in.weight", dtype, dequant_fp8)
    scale_map.append(("x_embedder", "img_in.weight"))
    state["context_embedder.weight"] = _get_weight(store, "txt_in.weight", dtype, dequant_fp8)
    scale_map.append(("context_embedder", "txt_in.weight"))
    state["norm_out.linear.weight"] = _get_weight(
        store, "final_layer.adaLN_modulation.1.weight", dtype, dequant_fp8
    )
    scale_map.append(("norm_out.linear", "final_layer.adaLN_modulation.1.weight"))
    state["proj_out.weight"] = _get_weight(store, "final_layer.linear.weight", dtype, dequant_fp8)
    scale_map.append(("proj_out", "final_layer.linear.weight"))

    for i in range(config.num_layers):
        qkv = _get_weight(store, f"double_blocks.{i}.img_attn.qkv.weight", dtype, dequant_fp8)
        q, k, v = qkv.chunk(3, dim=0)
        state[f"transformer_blocks.{i}.attn.to_q.weight"] = q
        state[f"transformer_blocks.{i}.attn.to_k.weight"] = k
        state[f"transformer_blocks.{i}.attn.to_v.weight"] = v
        scale_map.append((f"transformer_blocks.{i}.attn.to_q", f"double_blocks.{i}.img_attn.qkv.weight"))
        scale_map.append((f"transformer_blocks.{i}.attn.to_k", f"double_blocks.{i}.img_attn.qkv.weight"))
        scale_map.append((f"transformer_blocks.{i}.attn.to_v", f"double_blocks.{i}.img_attn.qkv.weight"))

        state[f"transformer_blocks.{i}.attn.norm_q.weight"] = _get_weight(
            store, f"double_blocks.{i}.img_attn.norm.query_norm.scale", dtype, dequant_fp8
        )
        state[f"transformer_blocks.{i}.attn.norm_k.weight"] = _get_weight(
            store, f"double_blocks.{i}.img_attn.norm.key_norm.scale", dtype, dequant_fp8
        )
        state[f"transformer_blocks.{i}.attn.to_out.0.weight"] = _get_weight(
            store, f"double_blocks.{i}.img_attn.proj.weight", dtype, dequant_fp8
        )
        scale_map.append((f"transformer_blocks.{i}.attn.to_out.0", f"double_blocks.{i}.img_attn.proj.weight"))

        qkv_txt = _get_weight(store, f"double_blocks.{i}.txt_attn.qkv.weight", dtype, dequant_fp8)
        tq, tk, tv = qkv_txt.chunk(3, dim=0)
        state[f"transformer_blocks.{i}.attn.add_q_proj.weight"] = tq
        state[f"transformer_blocks.{i}.attn.add_k_proj.weight"] = tk
        state[f"transformer_blocks.{i}.attn.add_v_proj.weight"] = tv
        scale_map.append((f"transformer_blocks.{i}.attn.add_q_proj", f"double_blocks.{i}.txt_attn.qkv.weight"))
        scale_map.append((f"transformer_blocks.{i}.attn.add_k_proj", f"double_blocks.{i}.txt_attn.qkv.weight"))
        scale_map.append((f"transformer_blocks.{i}.attn.add_v_proj", f"double_blocks.{i}.txt_attn.qkv.weight"))

        state[f"transformer_blocks.{i}.attn.norm_added_q.weight"] = _get_weight(
            store, f"double_blocks.{i}.txt_attn.norm.query_norm.scale", dtype, dequant_fp8
        )
        state[f"transformer_blocks.{i}.attn.norm_added_k.weight"] = _get_weight(
            store, f"double_blocks.{i}.txt_attn.norm.key_norm.scale", dtype, dequant_fp8
        )
        state[f"transformer_blocks.{i}.attn.to_add_out.weight"] = _get_weight(
            store, f"double_blocks.{i}.txt_attn.proj.weight", dtype, dequant_fp8
        )
        scale_map.append((f"transformer_blocks.{i}.attn.to_add_out", f"double_blocks.{i}.txt_attn.proj.weight"))

        state[f"transformer_blocks.{i}.ff.linear_in.weight"] = _get_weight(
            store, f"double_blocks.{i}.img_mlp.0.weight", dtype, dequant_fp8
        )
        state[f"transformer_blocks.{i}.ff.linear_out.weight"] = _get_weight(
            store, f"double_blocks.{i}.img_mlp.2.weight", dtype, dequant_fp8
        )
        scale_map.append((f"transformer_blocks.{i}.ff.linear_in", f"double_blocks.{i}.img_mlp.0.weight"))
        scale_map.append((f"transformer_blocks.{i}.ff.linear_out", f"double_blocks.{i}.img_mlp.2.weight"))

        state[f"transformer_blocks.{i}.ff_context.linear_in.weight"] = _get_weight(
            store, f"double_blocks.{i}.txt_mlp.0.weight", dtype, dequant_fp8
        )
        state[f"transformer_blocks.{i}.ff_context.linear_out.weight"] = _get_weight(
            store, f"double_blocks.{i}.txt_mlp.2.weight", dtype, dequant_fp8
        )
        scale_map.append((f"transformer_blocks.{i}.ff_context.linear_in", f"double_blocks.{i}.txt_mlp.0.weight"))
        scale_map.append((f"transformer_blocks.{i}.ff_context.linear_out", f"double_blocks.{i}.txt_mlp.2.weight"))

    for i in range(config.num_single_layers):
        state[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"] = _get_weight(
            store, f"single_blocks.{i}.linear1.weight", dtype, dequant_fp8
        )
        state[f"single_transformer_blocks.{i}.attn.norm_q.weight"] = _get_weight(
            store, f"single_blocks.{i}.norm.query_norm.scale", dtype, dequant_fp8
        )
        state[f"single_transformer_blocks.{i}.attn.norm_k.weight"] = _get_weight(
            store, f"single_blocks.{i}.norm.key_norm.scale", dtype, dequant_fp8
        )
        state[f"single_transformer_blocks.{i}.attn.to_out.weight"] = _get_weight(
            store, f"single_blocks.{i}.linear2.weight", dtype, dequant_fp8
        )
        scale_map.append((f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj", f"single_blocks.{i}.linear1.weight"))
        scale_map.append((f"single_transformer_blocks.{i}.attn.to_out", f"single_blocks.{i}.linear2.weight"))

    if dequant_fp8:
        missing, unexpected = transformer.load_state_dict(state, strict=False)
        if missing:
            print("MLKL mapping missing keys:", len(missing))
        if unexpected:
            print("MLKL mapping unexpected keys:", len(unexpected))
    else:
        for key, tensor in state.items():
            if not key.endswith(".weight"):
                continue
            module_path = key[: -len(".weight")]
            module = _get_module_by_path(transformer, module_path)
            if hasattr(module, "weight"):
                module.weight = nn.Parameter(tensor)

    for module_path, weight_name in scale_map:
        _apply_scales(transformer, module_path, store, weight_name, dequant_fp8)

    return transformer

def run_diffusers_model(
    transformer,
    img_input: torch.Tensor,
    txt_input: torch.Tensor,
    timestep: float,
    img_seq_len_x: int,
    img_seq_len_y: int,
    device: torch.device,
):
    transformer = transformer.to(device)
    transformer.eval()

    batch = img_input.shape[0]
    txt_seq_len = txt_input.shape[1]
    txt_ids, img_ids = build_ids(batch, txt_seq_len, img_seq_len_x, img_seq_len_y, device)
    timestep_tensor = torch.tensor([timestep] * batch, device=device, dtype=torch.float32)
    guidance = torch.zeros((batch,), device=device, dtype=torch.float32)

    kwargs = {
        "hidden_states": img_input,
        "encoder_hidden_states": txt_input,
        "timestep": timestep_tensor,
        "txt_ids": txt_ids,
        "img_ids": img_ids,
        "guidance": guidance,
    }
    try:
        output = transformer(**kwargs)
    except TypeError:
        kwargs.pop("timestep")
        kwargs["timesteps"] = timestep_tensor
        output = transformer(**kwargs)

    if isinstance(output, tuple):
        output = output[0]
    elif hasattr(output, "sample"):
        output = output.sample
    return output

def write_tensor_bin(path: str, tensor: torch.Tensor):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    array = tensor.detach().cpu().float().numpy()
    array.tofile(path)

def diff_stats(a: torch.Tensor, b: torch.Tensor):
    a = a.float()
    b = b.float()
    diff = a - b
    abs_diff = diff.abs()
    mse = (diff * diff).mean()
    denom = (b * b).mean()
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    dot = torch.dot(a_flat, b_flat)
    denom_cos = torch.norm(a_flat) * torch.norm(b_flat) + 1e-8
    return {
        "max_abs": float(abs_diff.max().item()),
        "mean_abs": float(abs_diff.mean().item()),
        "nmse": float((mse / (denom + 1e-8)).item()),
        "cosine": float((dot / denom_cos).item()),
    }

def parse_args():
    parser = argparse.ArgumentParser(description="Flux2 FP8 denoiser reference generator")
    parser.add_argument(
        "--fp8-weights",
        default="models/flux-2/black-forest-labs_FLUX.2-klein-4B/flux-2-klein-4b-fp8-patched.safetensors",
        help="Path to flux-2-klein-4b-fp8(-patched).safetensors",
    )
    parser.add_argument("--base-model", required=True, help="Path to base BF16 model (local directory)")
    parser.add_argument("--config", default="", help="Path to transformer config.json (optional)")
    parser.add_argument("--out-dir", default="test_data/flux2/denoiser", help="Output directory")
    parser.add_argument("--batch", type=int, default=1, help="Batch size")
    parser.add_argument("--img-seq-len-x", type=int, default=32, help="Image sequence length X")
    parser.add_argument("--img-seq-len-y", type=int, default=32, help="Image sequence length Y")
    parser.add_argument("--txt-seq-len", type=int, default=77, help="Text sequence length")
    parser.add_argument("--timestep", type=float, default=1000.0, help="Timestep value")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", default="cuda", help="Device for FP8 forward")
    parser.add_argument("--cache-device", action="store_true", help="Cache weights on device")
    parser.add_argument("--no-final-norm", action="store_true", help="Disable final norm before output")
    parser.add_argument("--debug-nan", action="store_true", help="Raise on first NaN/Inf occurrence")
    parser.add_argument(
        "--force-math-attn",
        action="store_true",
        help="Force math SDPA backend to align reference attention.",
    )
    parser.add_argument(
        "--manual-attn",
        action="store_true",
        help="Use explicit matmul+softmax attention instead of SDPA.",
    )
    parser.add_argument(
        "--disable-tf32",
        action="store_true",
        help="Disable TF32 for matmul/conv to reduce attention drift.",
    )
    parser.add_argument(
        "--fp8-dequant",
        action="store_true",
        help="Dequantize FP8 weights to BF16 and skip input quantization",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    global FORCE_MATH_SDP
    FORCE_MATH_SDP = args.force_math_attn
    global FORCE_MANUAL_ATTN
    FORCE_MANUAL_ATTN = args.manual_attn
    global DISABLE_TF32
    DISABLE_TF32 = args.disable_tf32 or args.manual_attn
    if DISABLE_TF32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
    fp8_path = os.path.abspath(args.fp8_weights)
    base_path = args.base_model
    if os.path.exists(base_path):
        base_path = os.path.abspath(base_path)
    if args.config:
        config_path = os.path.abspath(args.config)
    else:
        config_path = os.path.join(base_path, "transformer", "config.json")

    if not os.path.isfile(fp8_path):
        raise FileNotFoundError(f"FP8 weights not found: {fp8_path}")
    device = torch.device(args.device)
    weights_path = fp8_path
    store = TensorStore(weights_path, cache_device=args.cache_device)
    config = load_config(config_path, store)

    torch.manual_seed(args.seed)
    img_seq_len = args.img_seq_len_x * args.img_seq_len_y
    img_input = torch.randn(
        args.batch, img_seq_len, config.in_channels, device=device, dtype=torch.bfloat16
    )
    txt_input = torch.randn(
        args.batch, args.txt_seq_len, config.joint_attention_dim, device=device, dtype=torch.bfloat16
    )

    img_input_name = "img_input.bin"
    txt_input_name = "txt_input.bin"
    write_tensor_bin(os.path.join(args.out_dir, img_input_name), img_input)
    write_tensor_bin(os.path.join(args.out_dir, txt_input_name), txt_input)
    transformer_mlkl = build_transformer_from_mlkl(
        store,
        config,
        dtype=torch.bfloat16,
        dequant_fp8=args.fp8_dequant,
    ).to(device)
    with torch.no_grad():
        fp8_out = run_diffusers_model(
            transformer_mlkl,
            img_input.to(device),
            txt_input.to(device),
            timestep=args.timestep,
            img_seq_len_x=args.img_seq_len_x,
            img_seq_len_y=args.img_seq_len_y,
            device=device,
        )
        fp8_out = fp8_out.detach().cpu()

    # Free GPU memory
    del transformer_mlkl
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    fp8_out_name = "final_fp8.bin"
    fp8_out_path = os.path.join(args.out_dir, fp8_out_name)
    write_tensor_bin(fp8_out_path, fp8_out)

    meta = {
        "batch_size": args.batch,
        "img_seq_len_x": args.img_seq_len_x,
        "img_seq_len_y": args.img_seq_len_y,
        "txt_seq_len": args.txt_seq_len,
        "timestep": args.timestep,
        "apply_final_norm": not args.no_final_norm,
        "seed": args.seed,
        "img_input": img_input_name,
        "txt_input": txt_input_name,
        "fp8_output": fp8_out_name,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved outputs to:", args.out_dir)

if __name__ == "__main__":
    main()
