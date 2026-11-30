from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple

import torch

from .config import _PALIGEMMA_TOKENIZER_REPO


def is_orbax_checkpoint_dir(path: Path) -> bool:
    return (path / "params" / "_METADATA").is_file() and (path / "params" / "manifest.ocdbt").is_file()


def _require_orbax_deps(target_path: Path):
    if importlib.util.find_spec("tensorstore") is None or importlib.util.find_spec("numpy") is None:
        raise ImportError(
            f"Loading JAX/Orbax checkpoint at {target_path} requires tensorstore and numpy. "
            "Install with: pip install 'duort[orbax]'"
        )
    import numpy as np
    import tensorstore as ts

    return np, ts


def _load_orbax_pytree_cpu(params_dir: Path) -> Dict[str, Any]:
    np, ts = _require_orbax_deps(params_dir)

    meta_file = params_dir / "_METADATA"
    if not meta_file.is_file():
        raise FileNotFoundError(f"Missing Orbax _METADATA in {params_dir}")
    tree_meta = json.loads(meta_file.read_text(encoding="utf-8")).get("tree_metadata")
    if not isinstance(tree_meta, dict) or not tree_meta:
        raise ValueError(f"Invalid or empty tree_metadata in {meta_file}")

    key_tuples: List[Tuple[str, ...]] = []
    for entry in tree_meta.values():
        km = entry.get("key_metadata", [])
        kt = tuple(str(x["key"]) for x in km)
        if not kt:
            raise ValueError(f"Empty key_metadata entry in {meta_file}")
        key_tuples.append(kt)

    ctx = ts.Context({"cache_pool": {"total_bytes_limit": 64 * 1024 * 1024}})
    base_kv_spec = {"driver": "ocdbt", "base": {"driver": "file", "path": str(params_dir.resolve())}}
    kvs = ts.KvStore.open(base_kv_spec, context=ctx).result()
    probe_prefix = ".".join(key_tuples[0])
    has_zarr3 = kvs.read(f"{probe_prefix}/zarr.json").result().state == "value"
    zarr_driver = "zarr3" if has_zarr3 else "zarr"

    root: Dict[str, Any] = {}
    for kt in key_tuples:
        ocdbt_path = ".".join(kt)
        spec = {
            "driver": zarr_driver,
            "kvstore": {
                "driver": "ocdbt",
                "base": {"driver": "file", "path": str(params_dir.resolve())},
                "path": ocdbt_path,
            },
        }
        raw = ts.open(spec, context=ctx).result().read().result()
        arr_f32 = np.ascontiguousarray(raw, dtype=np.float32)
        del raw
        t_bf16 = torch.from_numpy(arr_f32).to(dtype=torch.bfloat16).contiguous()
        del arr_f32
        norm_kt = kt[1:] if kt[0] == "params" else kt
        if norm_kt and norm_kt[-1] == "value":
            norm_kt = norm_kt[:-1]
        cur = root
        for part in norm_kt[:-1]:
            cur = cur.setdefault(part, {})
        cur[norm_kt[-1]] = t_bf16
    return root


def _flatten_slash(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        full = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_slash(v, full))
        else:
            out[full] = v
    return out


def _own_bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(dtype=torch.bfloat16).contiguous().clone()


def convert_orbax_pi05_checkpoint(
    orbax_dir: Path,
    cache_root: Path,
    *,
    chunk_size: int = 50,
    discrete_state_input: bool = True,
    num_cameras: int = 3,
) -> Path:
    """Converts an OpenPI JAX/Orbax Pi0.5 directory into a cached safetensors checkpoint."""
    _require_orbax_deps(orbax_dir)
    from safetensors.torch import save_file

    from ..hub import download_hf_file

    orbax_dir = orbax_dir.resolve()
    params_dir = orbax_dir / "params"
    if not params_dir.is_dir():
        raise FileNotFoundError(f"Expected Orbax params/ directory inside {orbax_dir}")

    meta_bytes = (params_dir / "_METADATA").read_bytes()
    digest = hashlib.sha256(
        meta_bytes + f"|{orbax_dir}|c={chunk_size}|d={int(discrete_state_input)}|n={num_cameras}".encode()
    ).hexdigest()[:16]
    out_dir = cache_root / "orbax_converted" / f"{orbax_dir.name}-{digest}"
    if (out_dir / "config.json").is_file() and (out_dir / "model.safetensors").is_file():
        return out_dir

    tmp_dir = out_dir.with_name(f"{out_dir.name}.tmp.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[duort] Converting OpenPI Orbax checkpoint {orbax_dir} -> safetensors cache...", flush=True)
        params = _load_orbax_pytree_cpu(params_dir)
        if "PaliGemma" not in params:
            raise ValueError(f"Unsupported Orbax checkpoint structure in {orbax_dir} (missing 'PaliGemma')")
        if "time_mlp_in" not in params or "time_mlp_out" not in params:
            raise ValueError(
                f"Orbax checkpoint at {orbax_dir} is a pi0 (non-pi0.5) checkpoint; "
                "DuoRT's built-in pi05 architecture requires pi0.5 adaRMS weights"
            )
        pg_flat = _flatten_slash(params.pop("PaliGemma"))
        if "llm/layers/pre_attention_norm_1/Dense_0/kernel" not in pg_flat:
            raise ValueError(
                f"Orbax checkpoint at {orbax_dir} lacks pi0.5 expert adaRMS layers ('pre_attention_norm_1/Dense_0')"
            )

        sd: Dict[str, torch.Tensor] = {}

        vis_hidden, vis_layers = 1152, 27
        p_vis = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
        sd[f"{p_vis}.embeddings.patch_embedding.weight"] = _own_bf16(
            pg_flat.pop("img/embedding/kernel").permute(3, 2, 0, 1)
        )
        sd[f"{p_vis}.embeddings.patch_embedding.bias"] = _own_bf16(pg_flat.pop("img/embedding/bias"))
        sd[f"{p_vis}.embeddings.position_embedding.weight"] = _own_bf16(
            pg_flat.pop("img/pos_embedding").reshape(-1, vis_hidden)
        )

        vis_qkv = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel")
        vis_k = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/kernel")
        vis_v = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/kernel")
        vis_o = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/kernel")
        vis_qb = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/bias")
        vis_kb = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/bias")
        vis_vb = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/bias")
        vis_ob = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/bias")
        vis_ln0_s = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_0/scale")
        vis_ln0_b = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_0/bias")
        vis_ln1_s = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_1/scale")
        vis_ln1_b = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_1/bias")
        vis_fc1_w = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel")
        vis_fc1_b = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_0/bias")
        vis_fc2_w = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_1/kernel")
        vis_fc2_b = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_1/bias")

        for i in range(vis_layers):
            lp = f"{p_vis}.encoder.layers.{i}"
            sd[f"{lp}.layer_norm1.weight"] = _own_bf16(vis_ln0_s[i])
            sd[f"{lp}.layer_norm1.bias"] = _own_bf16(vis_ln0_b[i])
            sd[f"{lp}.self_attn.q_proj.weight"] = _own_bf16(vis_qkv[i].reshape(vis_hidden, vis_hidden).T)
            sd[f"{lp}.self_attn.q_proj.bias"] = _own_bf16(vis_qb[i].reshape(vis_hidden))
            sd[f"{lp}.self_attn.k_proj.weight"] = _own_bf16(vis_k[i].reshape(vis_hidden, vis_hidden).T)
            sd[f"{lp}.self_attn.k_proj.bias"] = _own_bf16(vis_kb[i].reshape(vis_hidden))
            sd[f"{lp}.self_attn.v_proj.weight"] = _own_bf16(vis_v[i].reshape(vis_hidden, vis_hidden).T)
            sd[f"{lp}.self_attn.v_proj.bias"] = _own_bf16(vis_vb[i].reshape(vis_hidden))
            sd[f"{lp}.self_attn.out_proj.weight"] = _own_bf16(vis_o[i].reshape(vis_hidden, vis_hidden).T)
            sd[f"{lp}.self_attn.out_proj.bias"] = _own_bf16(vis_ob[i])
            sd[f"{lp}.layer_norm2.weight"] = _own_bf16(vis_ln1_s[i])
            sd[f"{lp}.layer_norm2.bias"] = _own_bf16(vis_ln1_b[i])
            sd[f"{lp}.mlp.fc1.weight"] = _own_bf16(vis_fc1_w[i].T)
            sd[f"{lp}.mlp.fc1.bias"] = _own_bf16(vis_fc1_b[i])
            sd[f"{lp}.mlp.fc2.weight"] = _own_bf16(vis_fc2_w[i].T)
            sd[f"{lp}.mlp.fc2.bias"] = _own_bf16(vis_fc2_b[i])
        del (
            vis_qkv,
            vis_k,
            vis_v,
            vis_o,
            vis_qb,
            vis_kb,
            vis_vb,
            vis_ob,
            vis_ln0_s,
            vis_ln0_b,
            vis_ln1_s,
            vis_ln1_b,
            vis_fc1_w,
            vis_fc1_b,
            vis_fc2_w,
            vis_fc2_b,
        )

        sd[f"{p_vis}.post_layernorm.weight"] = _own_bf16(pg_flat.pop("img/Transformer/encoder_norm/scale"))
        sd[f"{p_vis}.post_layernorm.bias"] = _own_bf16(pg_flat.pop("img/Transformer/encoder_norm/bias"))

        p_mm = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear"
        sd[f"{p_mm}.weight"] = _own_bf16(pg_flat.pop("img/head/kernel").T)
        sd[f"{p_mm}.bias"] = _own_bf16(pg_flat.pop("img/head/bias"))

        vlm_width, exp_width, num_layers = 2048, 1024, 18
        num_heads, num_kv_heads, head_dim = 8, 1, 256
        p_llm = "paligemma_with_expert.paligemma.model.language_model"
        p_exp = "paligemma_with_expert.gemma_expert.model"

        sd["paligemma_with_expert.paligemma.lm_head.weight"] = _own_bf16(
            pg_flat.pop("llm/embedder/input_embedding")
        )

        vlm_in_ln = pg_flat.pop("llm/layers/pre_attention_norm/scale")
        vlm_post_ln = pg_flat.pop("llm/layers/pre_ffw_norm/scale")
        vlm_q = pg_flat.pop("llm/layers/attn/q_einsum/w")
        vlm_kv = pg_flat.pop("llm/layers/attn/kv_einsum/w")
        vlm_o = pg_flat.pop("llm/layers/attn/attn_vec_einsum/w")
        vlm_gating = pg_flat.pop("llm/layers/mlp/gating_einsum")
        vlm_down = pg_flat.pop("llm/layers/mlp/linear")

        for i in range(num_layers):
            vl = f"{p_llm}.layers.{i}"
            sd[f"{vl}.input_layernorm.weight"] = _own_bf16(vlm_in_ln[i])
            sd[f"{vl}.post_attention_layernorm.weight"] = _own_bf16(vlm_post_ln[i])
            sd[f"{vl}.self_attn.q_proj.weight"] = _own_bf16(
                vlm_q[i].permute(0, 2, 1).reshape(num_heads * head_dim, vlm_width)
            )
            sd[f"{vl}.self_attn.k_proj.weight"] = _own_bf16(
                vlm_kv[i, 0].permute(0, 2, 1).reshape(num_kv_heads * head_dim, vlm_width)
            )
            sd[f"{vl}.self_attn.v_proj.weight"] = _own_bf16(
                vlm_kv[i, 1].permute(0, 2, 1).reshape(num_kv_heads * head_dim, vlm_width)
            )
            sd[f"{vl}.self_attn.o_proj.weight"] = _own_bf16(
                vlm_o[i].reshape(num_heads * head_dim, vlm_width).T
            )
            sd[f"{vl}.mlp.gate_proj.weight"] = _own_bf16(vlm_gating[i, 0].T)
            sd[f"{vl}.mlp.up_proj.weight"] = _own_bf16(vlm_gating[i, 1].T)
            sd[f"{vl}.mlp.down_proj.weight"] = _own_bf16(vlm_down[i].T)
        del vlm_in_ln, vlm_post_ln, vlm_q, vlm_kv, vlm_o, vlm_gating, vlm_down

        exp_ada0_w = pg_flat.pop("llm/layers/pre_attention_norm_1/Dense_0/kernel")
        exp_ada0_b = pg_flat.pop("llm/layers/pre_attention_norm_1/Dense_0/bias")
        exp_ada1_w = pg_flat.pop("llm/layers/pre_ffw_norm_1/Dense_0/kernel")
        exp_ada1_b = pg_flat.pop("llm/layers/pre_ffw_norm_1/Dense_0/bias")
        exp_q = pg_flat.pop("llm/layers/attn/q_einsum_1/w")
        exp_kv = pg_flat.pop("llm/layers/attn/kv_einsum_1/w")
        exp_o = pg_flat.pop("llm/layers/attn/attn_vec_einsum_1/w")
        exp_gating = pg_flat.pop("llm/layers/mlp_1/gating_einsum")
        exp_down = pg_flat.pop("llm/layers/mlp_1/linear")

        for i in range(num_layers):
            el = f"{p_exp}.layers.{i}"
            sd[f"{el}.input_layernorm.dense.weight"] = _own_bf16(exp_ada0_w[i].T)
            sd[f"{el}.input_layernorm.dense.bias"] = _own_bf16(exp_ada0_b[i])
            sd[f"{el}.post_attention_layernorm.dense.weight"] = _own_bf16(exp_ada1_w[i].T)
            sd[f"{el}.post_attention_layernorm.dense.bias"] = _own_bf16(exp_ada1_b[i])
            sd[f"{el}.self_attn.q_proj.weight"] = _own_bf16(
                exp_q[i].permute(0, 2, 1).reshape(num_heads * head_dim, exp_width)
            )
            sd[f"{el}.self_attn.k_proj.weight"] = _own_bf16(
                exp_kv[i, 0].permute(0, 2, 1).reshape(num_kv_heads * head_dim, exp_width)
            )
            sd[f"{el}.self_attn.v_proj.weight"] = _own_bf16(
                exp_kv[i, 1].permute(0, 2, 1).reshape(num_kv_heads * head_dim, exp_width)
            )
            sd[f"{el}.self_attn.o_proj.weight"] = _own_bf16(
                exp_o[i].reshape(num_heads * head_dim, exp_width).T
            )
            sd[f"{el}.mlp.gate_proj.weight"] = _own_bf16(exp_gating[i, 0].T)
            sd[f"{el}.mlp.up_proj.weight"] = _own_bf16(exp_gating[i, 1].T)
            sd[f"{el}.mlp.down_proj.weight"] = _own_bf16(exp_down[i].T)
        del exp_ada0_w, exp_ada0_b, exp_ada1_w, exp_ada1_b, exp_q, exp_kv, exp_o, exp_gating, exp_down

        sd[f"{p_llm}.norm.weight"] = _own_bf16(pg_flat.pop("llm/final_norm/scale"))
        sd[f"{p_exp}.norm.dense.weight"] = _own_bf16(pg_flat.pop("llm/final_norm_1/Dense_0/kernel").T)
        sd[f"{p_exp}.norm.dense.bias"] = _own_bf16(pg_flat.pop("llm/final_norm_1/Dense_0/bias"))

        if pg_flat:
            raise RuntimeError(f"Unconsumed PaliGemma Orbax keys: {sorted(pg_flat.keys())}")

        proj_keys = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")
        extra_top = set(params.keys()) - set(proj_keys)
        if extra_top:
            raise RuntimeError(f"Unconsumed top-level Orbax keys: {sorted(extra_top)}")
        for proj_k in proj_keys:
            sub = params.pop(proj_k)
            sd[f"{proj_k}.weight"] = _own_bf16(sub["kernel"].T)
            sd[f"{proj_k}.bias"] = _own_bf16(sub["bias"])

        max_action_dim = int(sd["action_out_proj.bias"].numel())
        save_file(sd, str(tmp_dir / "model.safetensors"))
        del sd
        state_dim, action_dim = max_action_dim, max_action_dim
        state_norm_mode = "IDENTITY"
        action_norm_mode = "IDENTITY"
        norm_files = sorted((orbax_dir / "assets").rglob("norm_stats.json")) if (orbax_dir / "assets").exists() else []
        if norm_files:
            norm_raw = json.loads(norm_files[0].read_text(encoding="utf-8"))
            shutil.copy2(norm_files[0], tmp_dir / "norm_stats.json")
            ns = norm_raw.get("norm_stats", norm_raw)
            st_ns = ns.get("state", {})
            ac_ns = ns.get("actions", {})
            if "q01" in st_ns and "q99" in st_ns:
                state_dim = len(st_ns["q01"])
                state_norm_mode = "QUANTILES"
            elif "mean" in st_ns and "std" in st_ns:
                state_dim = len(st_ns["mean"])
                state_norm_mode = "MEAN_STD"
            if "q01" in ac_ns and "q99" in ac_ns:
                action_dim = len(ac_ns["q01"])
                action_norm_mode = "QUANTILES"
            elif "mean" in ac_ns and "std" in ac_ns:
                action_dim = len(ac_ns["mean"])
                action_norm_mode = "MEAN_STD"
            else:
                raise KeyError(f"Unsupported norm_stats.json schema in {norm_files[0]}")

        max_state_dim = max(32, state_dim)
        in_features: Dict[str, Any] = {}
        for cam_i in range(num_cameras):
            key = "observation.images.image" if cam_i == 0 else f"observation.images.image{cam_i + 1}"
            in_features[key] = {"type": "VISUAL", "shape": [3, 224, 224]}
        in_features["observation.state"] = {"type": "STATE", "shape": [state_dim]}

        cfg_out = {
            "type": "pi05",
            "input_features": in_features,
            "output_features": {"action": {"type": "ACTION", "shape": [action_dim]}},
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "dtype": "bfloat16",
            "chunk_size": int(chunk_size),
            "n_action_steps": int(chunk_size),
            "max_state_dim": max_state_dim,
            "max_action_dim": max_action_dim,
            "num_inference_steps": 10,
            "min_period": 0.004,
            "max_period": 4.0,
            "image_resolution": [224, 224],
            "tokenizer_max_length": 200,
            "discrete_state_input": bool(discrete_state_input),
            "normalization_mapping": {
                "ACTION": action_norm_mode,
                "STATE": state_norm_mode,
                "VISUAL": "IDENTITY",
            },
        }
        (tmp_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

        base_tok_path = download_hf_file(_PALIGEMMA_TOKENIZER_REPO, "tokenizer.json")
        tok_json = json.loads(base_tok_path.read_text(encoding="utf-8"))
        tok_json["post_processor"] = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
            },
        }
        (tmp_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        if (out_dir / "config.json").is_file() and (out_dir / "model.safetensors").is_file():
            shutil.rmtree(tmp_dir)
            return out_dir
        try:
            tmp_dir.replace(out_dir)
        except OSError:
            if (out_dir / "config.json").is_file() and (out_dir / "model.safetensors").is_file():
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                return out_dir
            raise
    except BaseException:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise

    return out_dir
