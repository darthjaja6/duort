"""Unit tests for native Spirit-v1.8 MoT dual-system plugin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pytest
from safetensors.torch import save_file
import torch

from duort.models.base import FlowFastHead, ModelRegistry
from duort.models.hub import DeploymentWeightMap, WeightBinder, resolve_checkpoint
from duort.models.layers import _SlowCalibrationCapture
from duort.models.spirit import (
    SpiritConfig,
    SpiritFastHead,
    SpiritProcessor,
    SpiritSlowStage,
    discretize_spirit_state_text,
    spirit_smart_resize,
)


def _tiny_spirit_config_dict(*, use_state: bool = True) -> dict:
    return {
        "format_version": 1,
        "state_dim": 6,
        "action_dim": 6,
        "max_state_dim": 8,
        "max_action_dim": 8,
        "horizon": 4,
        "denoise_steps": 2,
        "use_state": use_state,
        "state_bins": 256,
        "state_mask_indices": [2],
        "action_clip": 3.0,
        "expert_width": 32,
        "expert_layers": 2,
        "expert_intermediate": 64,
        "image_sizes": {
            "observation.images.cam_high": [64, 64],
            "observation.images.cam_wrist": [64, 64],
        },
        "backbone_config": {
            "model_type": "qwen3_vl",
            "pad_token_id": 0,
            "vision_start_token_id": 3,
            "vision_end_token_id": 4,
            "image_token_id": 5,
            "vision_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "depth": 3,
                "num_heads": 4,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [0, 1, 2],
            },
            "text_config": {
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "rms_norm_eps": 1e-6,
                "vocab_size": 64,
                "rope_scaling": {
                    "rope_theta": 10000.0,
                    "mrope_section": [12, 10, 10],
                },
            },
        },
    }


def test_spirit_processor_discretization_and_pipeline_deepstack(tmp_path: Path) -> None:
    assert spirit_smart_resize(240, 320, factor=32, min_pixels=65536, max_pixels=16777216) == (256, 320)
    assert discretize_spirit_state_text([-1.0, 0.0, 0.9, 1.0], state_mask_indices=[2], state_bins=256) == (
        "0 128 128 255"
    )

    ckpt = tmp_path / "spirit_ckpt"
    (ckpt / "assets").mkdir(parents=True)
    (ckpt / "assets" / "preprocessor_config.json").write_text(
        json.dumps({"min_pixels": 4096, "max_pixels": 65536}),
        encoding="utf-8",
    )
    cfg_raw = _tiny_spirit_config_dict(use_state=True)
    (ckpt / "config.json").write_text(json.dumps(cfg_raw), encoding="utf-8")

    cfg = SpiritConfig.from_config_dict(cfg_raw, checkpoint_dir=ckpt, text_slot_capacity=32)
    assert cfg.vlm_layers == 4
    assert cfg.expert_layers == 2
    assert cfg.layer_offset == 2
    assert cfg.pad_token_id == 0

    slow = SpiritSlowStage(cfg, checkpoint_dir=ckpt, device="cpu")
    fast = SpiritFastHead(cfg, mrope_position_delta=slow.mrope_position_delta, device="cpu")
    assert isinstance(fast, FlowFastHead)
    assert fast.base_noise.shape == (1, cfg.model_chunk_size, cfg.max_action_dim)
    assert fast.resolve_step_dt_ms() >= 33.3
    assert torch.equal(
        fast.state_valid_mask,
        torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
    )
    fast.validate_channel(slow.channel)

    wmap = DeploymentWeightMap()
    slow.bind_weights(WeightBinder(wmap, tag="slow"))
    fast.bind_weights(WeightBinder(wmap, tag="fast"))
    # Untied checkpoints (tie_word_embeddings=False) must NOT alias lm_head.weight onto embed_tokens.weight
    assert wmap._resolve_routes("model.paligemma_with_expert.qwen.lm_head.weight") is None
    assert wmap._resolve_routes("vlm.lm_head.weight") is None

    torch.manual_seed(23)
    sd: Dict[str, torch.Tensor] = {
        "model.paligemma_with_expert.qwen.model.language_model.embed_tokens.weight": (
            torch.randn(64, 128, dtype=torch.bfloat16) * 0.02
        ),
        "normalize_inputs.buffer_observation_state.min": torch.full((6,), -2.0, dtype=torch.float32),
        "normalize_inputs.buffer_observation_state.max": torch.full((6,), 2.0, dtype=torch.float32),
        "unnormalize_outputs.buffer_action.min": torch.full((6,), -4.0, dtype=torch.float32),
        "unnormalize_outputs.buffer_action.max": torch.full((6,), 4.0, dtype=torch.float32),
    }
    for _sid, p_key in wmap._slot_primary_key.items():
        if p_key in sd:
            continue
        rt = wmap._routes[p_key][0]
        if rt.kind == "param":
            sd[p_key] = torch.randn(rt.binding.target.shape, dtype=rt.binding.target.dtype) * 0.02
    for g in wmap._groups:
        for k, sh in zip(g.keys, g.shapes):
            sd[k] = torch.randn(sh, dtype=g.dtype) * 0.02
    save_file(sd, str(ckpt / "model.safetensors"))

    res = wmap.load(
        {k: v for k, v in sd.items() if not k.startswith(("normalize_inputs.", "unnormalize_outputs."))},
        strict_unexpected=True,
        require_complete=True,
    )
    assert res.loaded_keys > 0

    # Buffer-backed _F32Linear boundary projections preserve FP32 across module .to(torch.bfloat16)
    fast.to(dtype=torch.bfloat16)
    assert fast.state_proj.weight.dtype == torch.float32
    assert fast.action_in_proj.weight.dtype == torch.float32
    assert fast.action_out_proj.weight.dtype == torch.float32

    cfg_dict, resolved_dir = resolve_checkpoint(ckpt)
    proc = ModelRegistry.build_processor(resolved_dir, config=cfg_dict)
    assert isinstance(proc, SpiritProcessor)

    obs_proc = proc.preprocess_observation(
        {
            "observation.images.cam_high": torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
            "observation.images.cam_wrist": torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
            "observation.state": torch.zeros((6,), dtype=torch.float32),
            "task": "grasp handle",
        },
        slow_obs_shape=(2, 3, 64, 64),
        fast_obs_shape=(8,),
    )
    assert obs_proc.slow_obs is not None and obs_proc.slow_obs.shape == (2, 3, 64, 64)
    assert obs_proc.norm_state is not None and torch.allclose(obs_proc.norm_state, torch.zeros(6), atol=1e-5)
    unnorm = proc.postprocess_actions(torch.full((1, 8, 8), 0.5))
    assert unnorm.device.type == "cpu" and unnorm.shape == (1, 4, 6)
    assert pytest.approx(float(unnorm[0, 0, 0].item()), abs=1e-5) == 2.0
    assert proc.prompt_capacity_for("grasp handle " * 30) > proc.cfg.text_slot_capacity

    # Overridden --num-cameras=3 slow_obs_shape extracts 3 views cleanly
    obs_3cam = proc.preprocess_observation(
        {
            "image0": torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
            "image1": torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
            "image2": torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
            "observation.state": torch.zeros((6,), dtype=torch.float32),
            "task": "grasp handle",
        },
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(8,),
    )
    assert obs_3cam.slow_obs is not None and obs_3cam.slow_obs.shape == (3, 3, 64, 64)

    # Long-horizon (chunk_size=50, Franka 15 Hz) preserves >=33.3 ms step spacing (>1.6s chunk span)
    cfg_50 = SpiritConfig.from_config_dict(cfg_raw, checkpoint_dir=ckpt, chunk_size=50)
    fast_50 = SpiritFastHead(cfg_50, device="cpu")
    assert (fast_50.chunk_size - 1) * fast_50.resolve_step_dt_ms() > 1600.0

    # Verify P=2 pipeline split carries remaining DeepStack visual tensor (layer 2) cleanly across stages 0 -> 1
    tok_prompt = [1] * 14 + [3, 5, 5, 5, 5, 4, 12, 3, 5, 5, 5, 5, 4, 9, 10, 2]
    slow.set_prompt(tok_prompt, state=torch.zeros(6))
    with pytest.raises(ValueError, match="out of vocabulary range"):
        slow.set_prompt(tok_prompt + [99], state=torch.zeros(6))

    split_stages = slow.split_pipeline(["cpu", "cpu"])
    assert len(split_stages) == 2
    stg0, stg1 = split_stages

    cap_single = _SlowCalibrationCapture(slow.channel.layers)
    cap_pipe = _SlowCalibrationCapture(slow.channel.layers)

    vis_in = obs_proc.slow_obs.unsqueeze(0).to(dtype=torch.bfloat16)
    out_s = slow(vis_in, cap_single)
    inter = stg0(vis_in, cap_pipe)
    assert inter.shape == (1, stg1.obs_shape[0], stg1.obs_shape[1])
    out_p = stg1(inter, cap_pipe)
    assert torch.equal(out_s, out_p)
    assert len(cap_single.k_layers) == 2 and len(cap_pipe.k_layers) == 2
    for l_idx in (0, 1):
        assert cap_single.k_layers[l_idx] is not None and cap_pipe.k_layers[l_idx] is not None
        assert cap_single.v_layers[l_idx] is not None and cap_pipe.v_layers[l_idx] is not None
        assert torch.equal(cap_single.k_layers[l_idx], cap_pipe.k_layers[l_idx])
        assert torch.equal(cap_single.v_layers[l_idx], cap_pipe.v_layers[l_idx])

    # Also verify raw MoT checkpoint config.json format ("type": "spirit_qwen_dit_mot_cotrain")
    mot_raw = {
        "type": "spirit_qwen_dit_mot_cotrain",
        "qwen3_expert_gating_mode": "headwise",
        "qwen3_expert_fusion_mode": "mot",
        "qwen3_expert_layer_mapping_mode": "last",
        "enable_action_token": False,
        "enable_dit": True,
        "use_state": False,
        "chunk_size": 4,
        "n_action_steps": 4,
        "num_steps": 2,
        "max_state_dim": 8,
        "max_action_dim": 8,
        "qwen3_expert_hidden_size": 32,
        "qwen3_expert_num_layers": 2,
        "qwen3_expert_intermediate_size": 64,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [6]},
            "observation.images.cam_high": {"type": "VISUAL", "shape": [3, 64, 64]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [6]}},
        "backbone_config": cfg_raw["backbone_config"],
    }
    mot_cfg = SpiritConfig.from_config_dict(mot_raw, checkpoint_dir=ckpt, text_slot_capacity=32)
    assert mot_cfg.use_state is False
    assert mot_cfg.camera_keys == ("observation.images.cam_high",)
