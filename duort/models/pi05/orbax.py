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

    base_kv_spec = {"driver": "ocdbt", "base": {"driver": "file", "path": str(params_dir.resolve())}}
    kvs = ts.KvStore.open(base_kv_spec).result()
    probe_prefix = ".".join(key_tuples[0])
    has_zarr3 = kvs.read(f"{probe_prefix}/zarr.json").result().state == "value"
    zarr_driver = "zarr3" if has_zarr3 else "zarr"

    futs = []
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
        futs.append((kt, ts.open(spec)))

    read_futs = [(kt, open_fut.result().read()) for kt, open_fut in futs]
    raw_arrays: Dict[Tuple[str, ...], Any] = {}
    for kt, rfut in read_futs:
        arr = np.asarray(rfut.result(), dtype=np.float32)
        if kt[0] == "params":
            kt = kt[1:]
        if kt and kt[-1] == "value":
            kt = kt[:-1]
        raw_arrays[kt] = arr

    root: Dict[str, Any] = {}
    for kt, arr in raw_arrays.items():
        cur = root
        for part in kt[:-1]:
            cur = cur.setdefault(part, {})
        cur[kt[-1]] = arr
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


def convert_orbax_pi05_checkpoint(
    orbax_dir: Path,
    cache_root: Path,
    *,
    chunk_size: int = 50,
    discrete_state_input: bool = True,
    num_cameras: int = 3,
) -> Path:
    """Converts an OpenPI JAX/Orbax Pi0.5 directory into a cached safetensors checkpoint."""
    np, _ = _require_orbax_deps(orbax_dir)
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
        pg_flat = _flatten_slash(params["PaliGemma"])
        if "llm/layers/pre_attention_norm_1/Dense_0/kernel" not in pg_flat:
            raise ValueError(
                f"Orbax checkpoint at {orbax_dir} lacks pi0.5 expert adaRMS layers ('pre_attention_norm_1/Dense_0')"
            )

        sd: Dict[str, torch.Tensor] = {}

        vis_hidden, vis_layers = 1152, 27
        p_vis = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
        sd[f"{p_vis}.embeddings.patch_embedding.weight"] = torch.from_numpy(
            pg_flat.pop("img/embedding/kernel").transpose(3, 2, 0, 1).copy()
        )
        sd[f"{p_vis}.embeddings.patch_embedding.bias"] = torch.from_numpy(pg_flat.pop("img/embedding/bias").copy())
        sd[f"{p_vis}.embeddings.position_embedding.weight"] = torch.from_numpy(
            pg_flat.pop("img/pos_embedding").reshape(-1, vis_hidden).copy()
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
            sd[f"{lp}.layer_norm1.weight"] = torch.from_numpy(vis_ln0_s[i].copy())
            sd[f"{lp}.layer_norm1.bias"] = torch.from_numpy(vis_ln0_b[i].copy())
            sd[f"{lp}.self_attn.q_proj.weight"] = torch.from_numpy(
                vis_qkv[i].reshape(vis_hidden, vis_hidden).T.copy()
            )
            sd[f"{lp}.self_attn.q_proj.bias"] = torch.from_numpy(vis_qb[i].reshape(vis_hidden).copy())
            sd[f"{lp}.self_attn.k_proj.weight"] = torch.from_numpy(
                vis_k[i].reshape(vis_hidden, vis_hidden).T.copy()
            )
            sd[f"{lp}.self_attn.k_proj.bias"] = torch.from_numpy(vis_kb[i].reshape(vis_hidden).copy())
            sd[f"{lp}.self_attn.v_proj.weight"] = torch.from_numpy(
                vis_v[i].reshape(vis_hidden, vis_hidden).T.copy()
            )
            sd[f"{lp}.self_attn.v_proj.bias"] = torch.from_numpy(vis_vb[i].reshape(vis_hidden).copy())
            sd[f"{lp}.self_attn.out_proj.weight"] = torch.from_numpy(
                vis_o[i].reshape(vis_hidden, vis_hidden).T.copy()
            )
            sd[f"{lp}.self_attn.out_proj.bias"] = torch.from_numpy(vis_ob[i].copy())
            sd[f"{lp}.layer_norm2.weight"] = torch.from_numpy(vis_ln1_s[i].copy())
            sd[f"{lp}.layer_norm2.bias"] = torch.from_numpy(vis_ln1_b[i].copy())
            sd[f"{lp}.mlp.fc1.weight"] = torch.from_numpy(vis_fc1_w[i].T.copy())
            sd[f"{lp}.mlp.fc1.bias"] = torch.from_numpy(vis_fc1_b[i].copy())
            sd[f"{lp}.mlp.fc2.weight"] = torch.from_numpy(vis_fc2_w[i].T.copy())
            sd[f"{lp}.mlp.fc2.bias"] = torch.from_numpy(vis_fc2_b[i].copy())

        sd[f"{p_vis}.post_layernorm.weight"] = torch.from_numpy(
            pg_flat.pop("img/Transformer/encoder_norm/scale").copy()
        )
        sd[f"{p_vis}.post_layernorm.bias"] = torch.from_numpy(
            pg_flat.pop("img/Transformer/encoder_norm/bias").copy()
        )

        p_mm = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear"
        sd[f"{p_mm}.weight"] = torch.from_numpy(pg_flat.pop("img/head/kernel").T.copy())
        sd[f"{p_mm}.bias"] = torch.from_numpy(pg_flat.pop("img/head/bias").copy())

        vlm_width, exp_width, num_layers = 2048, 1024, 18
        num_heads, num_kv_heads, head_dim = 8, 1, 256
        p_llm = "paligemma_with_expert.paligemma.model.language_model"
        p_exp = "paligemma_with_expert.gemma_expert.model"

        sd["paligemma_with_expert.paligemma.lm_head.weight"] = torch.from_numpy(
            pg_flat.pop("llm/embedder/input_embedding").copy()
        )

        vlm_in_ln = pg_flat.pop("llm/layers/pre_attention_norm/scale")
        vlm_post_ln = pg_flat.pop("llm/layers/pre_ffw_norm/scale")
        vlm_q = pg_flat.pop("llm/layers/attn/q_einsum/w")
        vlm_kv = pg_flat.pop("llm/layers/attn/kv_einsum/w")
        vlm_o = pg_flat.pop("llm/layers/attn/attn_vec_einsum/w")
        vlm_gating = pg_flat.pop("llm/layers/mlp/gating_einsum")
        vlm_down = pg_flat.pop("llm/layers/mlp/linear")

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
            vl = f"{p_llm}.layers.{i}"
            sd[f"{vl}.input_layernorm.weight"] = torch.from_numpy(vlm_in_ln[i].copy())
            sd[f"{vl}.post_attention_layernorm.weight"] = torch.from_numpy(vlm_post_ln[i].copy())
            sd[f"{vl}.self_attn.q_proj.weight"] = torch.from_numpy(
                vlm_q[i].transpose(0, 2, 1).reshape(num_heads * head_dim, vlm_width).copy()
            )
            sd[f"{vl}.self_attn.k_proj.weight"] = torch.from_numpy(
                vlm_kv[i, 0].transpose(0, 2, 1).reshape(num_kv_heads * head_dim, vlm_width).copy()
            )
            sd[f"{vl}.self_attn.v_proj.weight"] = torch.from_numpy(
                vlm_kv[i, 1].transpose(0, 2, 1).reshape(num_kv_heads * head_dim, vlm_width).copy()
            )
            sd[f"{vl}.self_attn.o_proj.weight"] = torch.from_numpy(
                vlm_o[i].reshape(num_heads * head_dim, vlm_width).T.copy()
            )
            sd[f"{vl}.mlp.gate_proj.weight"] = torch.from_numpy(vlm_gating[i, 0].T.copy())
            sd[f"{vl}.mlp.up_proj.weight"] = torch.from_numpy(vlm_gating[i, 1].T.copy())
            sd[f"{vl}.mlp.down_proj.weight"] = torch.from_numpy(vlm_down[i].T.copy())

            el = f"{p_exp}.layers.{i}"
            sd[f"{el}.input_layernorm.dense.weight"] = torch.from_numpy(exp_ada0_w[i].T.copy())
            sd[f"{el}.input_layernorm.dense.bias"] = torch.from_numpy(exp_ada0_b[i].copy())
            sd[f"{el}.post_attention_layernorm.dense.weight"] = torch.from_numpy(exp_ada1_w[i].T.copy())
            sd[f"{el}.post_attention_layernorm.dense.bias"] = torch.from_numpy(exp_ada1_b[i].copy())
            sd[f"{el}.self_attn.q_proj.weight"] = torch.from_numpy(
                exp_q[i].transpose(0, 2, 1).reshape(num_heads * head_dim, exp_width).copy()
            )
            sd[f"{el}.self_attn.k_proj.weight"] = torch.from_numpy(
                exp_kv[i, 0].transpose(0, 2, 1).reshape(num_kv_heads * head_dim, exp_width).copy()
            )
            sd[f"{el}.self_attn.v_proj.weight"] = torch.from_numpy(
                exp_kv[i, 1].transpose(0, 2, 1).reshape(num_kv_heads * head_dim, exp_width).copy()
            )
            sd[f"{el}.self_attn.o_proj.weight"] = torch.from_numpy(
                exp_o[i].reshape(num_heads * head_dim, exp_width).T.copy()
            )
            sd[f"{el}.mlp.gate_proj.weight"] = torch.from_numpy(exp_gating[i, 0].T.copy())
            sd[f"{el}.mlp.up_proj.weight"] = torch.from_numpy(exp_gating[i, 1].T.copy())
            sd[f"{el}.mlp.down_proj.weight"] = torch.from_numpy(exp_down[i].T.copy())

        sd[f"{p_llm}.norm.weight"] = torch.from_numpy(pg_flat.pop("llm/final_norm/scale").copy())
        sd[f"{p_exp}.norm.dense.weight"] = torch.from_numpy(pg_flat.pop("llm/final_norm_1/Dense_0/kernel").T.copy())
        sd[f"{p_exp}.norm.dense.bias"] = torch.from_numpy(pg_flat.pop("llm/final_norm_1/Dense_0/bias").copy())

        if pg_flat:
            raise RuntimeError(f"Unconsumed PaliGemma Orbax keys: {sorted(pg_flat.keys())}")

        for proj_k in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
            sd[f"{proj_k}.weight"] = torch.from_numpy(np.asarray(params[proj_k]["kernel"]).T.copy())
            sd[f"{proj_k}.bias"] = torch.from_numpy(np.asarray(params[proj_k]["bias"]).copy())

        extra_top = set(params.keys()) - {
            "PaliGemma",
            "action_in_proj",
            "action_out_proj",
            "time_mlp_in",
            "time_mlp_out",
        }
        if extra_top:
            raise RuntimeError(f"Unconsumed top-level Orbax keys: {sorted(extra_top)}")

        sd = {k: v.to(dtype=torch.bfloat16).contiguous() for k, v in sd.items()}
        save_file(sd, str(tmp_dir / "model.safetensors"))

        max_action_dim = int(sd["action_out_proj.bias"].numel())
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
