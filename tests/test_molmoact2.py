from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from duort.models import ModelRegistry
from duort.models.base import FlowFastHead
from duort.models.hub import DeploymentWeightMap, WeightBinder
from duort.models.molmoact2 import (
    MolmoAct2Config,
    MolmoAct2FastHead,
    MolmoAct2Processor,
    MolmoAct2SlowStage,
    build_molmoact2,
)
from duort.models.molmoact2.processor import (
    build_molmoact2_discrete_state_string,
    normalize_molmoact2_question_text,
)


def _tiny_molmoact2_dict(**extra: object) -> dict[str, object]:
    d: dict[str, object] = {
        "model_type": "molmoact2",
        "architectures": ["MolmoAct2ForConditionalGeneration"],
        "action_mode": "both",
        "add_action_expert": True,
        "add_setup_tokens": True,
        "add_control_tokens": True,
        "mask_action_dim_padding": True,
        "max_action_dim": 16,
        "max_action_horizon": 6,
        "flow_matching_num_steps": 3,
        "n_obs_steps": 1,
        "num_state_tokens": 256,
        "bos_token_id": 5,
        "eos_token_id": 5,
        "pad_token_id": 0,
        "image_start_token_id": 100,
        "image_end_token_id": 101,
        "image_patch_id": 102,
        "image_col_id": 103,
        "low_res_image_start_token_id": 104,
        "image_low_res_id": 105,
        "frame_start_token_id": 106,
        "frame_end_token_id": 107,
        "action_output_token_id": 80,
        "action_start_token_id": 81,
        "action_end_token_id": 82,
        "vit_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "image_default_input_size": [28, 28],
            "image_patch_size": 14,
            "image_num_pos": 4,
            "float32_attention": True,
        },
        "adapter_config": {
            "vit_layers": [-1, -3],
            "pooling_attention_mask": True,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "float32_attention": True,
            "hidden_act": "silu",
            "intermediate_size": 64,
            "text_hidden_size": 64,
        },
        "text_config": {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 96,
            "additional_vocab_size": 16,
            "qkv_bias": False,
            "intermediate_size": 128,
            "hidden_act": "silu",
            "max_position_embeddings": 256,
            "rope_theta": 10000.0,
            "use_qk_norm": True,
            "qk_norm_type": "qwen3",
            "layer_norm_eps": 1e-6,
            "norm_after": False,
        },
        "action_expert_config": {
            "hidden_size": 48,
            "num_layers": 2,
            "num_heads": 3,
            "mlp_ratio": 2.0,
            "ffn_multiple_of": 16,
            "timestep_embed_dim": 16,
            "context_layer_norm": True,
            "qk_norm": True,
            "qk_norm_eps": 1e-6,
            "rope": True,
            "causal_attn": False,
        },
    }
    d.update(extra)
    return d


def _write_tiny_norm_stats(ckpt_dir: Path, *, multi_tag: bool = False) -> None:
    payload = {
        "norm_mode": "q01_q99",
        "metadata_by_tag": {
            "libero": {
                "setup_type": "single franka robotic arm in libero",
                "control_mode": "delta end-effector pose",
                "camera_keys": ["observation.images.image", "observation.images.wrist_image"],
                "action_horizon": 5,
                "n_action_steps": 4,
                "state_stats": {
                    "q01": [-1.0] * 8,
                    "q99": [1.0] * 8,
                    "min": [-1.0] * 8,
                    "max": [1.0] * 8,
                },
                "action_stats": {
                    "q01": [-2.0] * 7,
                    "q99": [2.0] * 7,
                },
            }
        },
    }
    if multi_tag:
        payload["metadata_by_tag"]["franka_droid"] = {
            "setup_type": "single franka robotic arm in droid",
            "control_mode": "absolute joint pose",
            "camera_keys": [
                "observation.images.exterior_1_left",
                "observation.images.exterior_2_left",
                "observation.images.wrist_left",
            ],
            "action_horizon": 6,
            "n_action_steps": 6,
            "state_stats": {"q01": [0.0] * 8, "q99": [2.0] * 8},
            "action_stats": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
        }
    (ckpt_dir / "norm_stats.json").write_text(json.dumps(payload), encoding="utf-8")
    (ckpt_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "image_use_col_tokens": True,
                "use_single_crop_col_tokens": False,
                "use_single_crop_start_token": True,
                "image_processor": {
                    "crop_mode": "resize",
                    "size": {"height": 28, "width": 28},
                    "patch_size": 14,
                    "pooling_size": [2, 2],
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                },
            }
        ),
        encoding="utf-8",
    )


def test_molmoact2_registry_prompt_formatting_and_processor(tmp_path: Path) -> None:
    assert "molmoact2" in ModelRegistry.list_models()
    assert ModelRegistry.resolve({"model_type": "molmoact2"}) is build_molmoact2
    assert ModelRegistry.resolve({"architectures": ["MolmoAct2ForConditionalGeneration"]}) is build_molmoact2
    assert ModelRegistry.resolve_processor_cls({"model_type": "molmoact2"}) is MolmoAct2Processor

    assert normalize_molmoact2_question_text("Task: Pick up the bowl! Place it down.") == "pick up the bowl; place it down"
    assert build_molmoact2_discrete_state_string(np.array([-1.0, 0.0, 1.0], dtype=np.float32), 256) == (
        "<state_start><state_0><state_128><state_255><state_end>"
    )

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    _write_tiny_norm_stats(single_dir, multi_tag=False)
    proc = MolmoAct2Processor(_tiny_molmoact2_dict(), single_dir)
    assert proc.norm_tag == "libero"
    assert proc.cfg.action_dim == 7
    assert proc.cfg.chunk_size == 5
    assert proc.default_action_horizon == 4
    assert proc.model_init_kwargs() == {"embodiment_tag": "libero"}

    img_main = np.zeros((32, 32, 3), dtype=np.uint8)
    img_wrist = np.full((32, 32, 3), 255, dtype=np.uint8)
    obs = proc.preprocess_observation(
        {
            "observation/image": img_main,
            "observation/wrist_image": img_wrist,
            "observation/state": np.zeros((8,), dtype=np.float32),
            "prompt": "Pick up the alphabet soup.",
        },
        slow_obs_shape=(2, 3, 28, 28),
        fast_obs_shape=(5, 16),
    )
    assert obs.slow_obs is not None and obs.slow_obs.shape == (2, 3, 28, 28)
    assert float(obs.slow_obs[0].mean()) == 0.0
    assert pytest.approx(float(obs.slow_obs[1].mean()), abs=1e-5) == 1.0
    assert obs.norm_state is not None and torch.allclose(obs.norm_state, torch.zeros(8))
    assert obs.fast_obs is None
    assert obs.prompt == "Pick up the alphabet soup."

    # Unnormalizes [-1, 1] -> [-2, 2] and slices to default_action_horizon=4, action_dim=7
    raw_chunk = torch.full((5, 16), 0.5, dtype=torch.float32)
    post = proc.postprocess_actions(raw_chunk)
    assert post.shape == (4, 7)
    torch.testing.assert_close(post, torch.ones((4, 7), dtype=torch.float32))

    # Multi-tag checkpoint requires --embodiment-tag and supports DROID 2-view preset into 3-camera slow_obs
    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    _write_tiny_norm_stats(multi_dir, multi_tag=True)
    with pytest.raises(ValueError, match="--embodiment-tag"):
        MolmoAct2Processor(_tiny_molmoact2_dict(), multi_dir)

    droid_proc = MolmoAct2Processor(_tiny_molmoact2_dict(), multi_dir, embodiment_tag="franka_droid")
    droid_obs = droid_proc.preprocess_observation(
        {
            "images": [img_main, img_wrist],
            "state": np.ones((8,), dtype=np.float32),
            "instruction": "close drawer",
        },
        slow_obs_shape=(3, 3, 28, 28),
        fast_obs_shape=(6, 16),
    )
    assert droid_obs.slow_obs is not None and droid_obs.slow_obs.shape == (3, 3, 28, 28)
    assert bool((droid_obs.slow_obs[2] == -1.0).all())
    assert droid_obs.norm_state is not None and torch.allclose(droid_obs.norm_state, torch.zeros(8))

    # DROID wire-format camera keys ('external_cam'/'wrist_cam' and OpenPI 'observation/exterior_image_1_left')
    droid_wire = droid_proc.preprocess_observation(
        {
            "external_cam": img_main,
            "wrist_cam": img_wrist,
            "state": np.ones((8,), dtype=np.float32),
            "instruction": "close drawer",
        },
        slow_obs_shape=(3, 3, 28, 28),
        fast_obs_shape=(6, 16),
    )
    assert droid_wire.slow_obs is not None and droid_wire.slow_obs.shape == (3, 3, 28, 28)
    torch.testing.assert_close(droid_wire.slow_obs[:2], droid_obs.slow_obs[:2])
    assert bool((droid_wire.slow_obs[2] == -1.0).all())

    openpi_droid = droid_proc.preprocess_observation(
        {
            "observation/exterior_image_1_left": img_main,
            "observation/wrist_image_left": img_wrist,
            "state": np.ones((8,), dtype=np.float32),
            "instruction": "close drawer",
        },
        slow_obs_shape=(3, 3, 28, 28),
        fast_obs_shape=(6, 16),
    )
    assert openpi_droid.slow_obs is not None and openpi_droid.slow_obs.shape == (3, 3, 28, 28)

    # Non-3-channel RGB Tensor raises ValueError instead of failing deep in ViT
    with pytest.raises(ValueError, match="3-channel RGB"):
        proc.preprocess_observation(
            {
                "images": [torch.zeros((16, 16, 4), dtype=torch.uint8)],
                "state": np.zeros((8,), dtype=np.float32),
            },
            slow_obs_shape=(2, 3, 28, 28),
            fast_obs_shape=(5, 16),
        )

    # Missing or malformed norm_stats.json raises explicitly instead of silently skipping normalization
    missing_dir = tmp_path / "missing_stats"
    missing_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="norm_stats.json"):
        MolmoAct2Processor(_tiny_molmoact2_dict(), missing_dir)

    bad_dir = tmp_path / "bad_stats"
    bad_dir.mkdir()
    (bad_dir / "norm_stats.json").write_text(json.dumps({"unexpected": 123}), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata_by_tag"):
        MolmoAct2Processor(_tiny_molmoact2_dict(), bad_dir)

    # prompt_len acts as text prompt budget added to camera tokens (does not overwrite total max_seq_len)
    cfg_pl = MolmoAct2Config.from_dict(
        _tiny_molmoact2_dict(),
        checkpoint_dir=multi_dir,
        embodiment_tag="franka_droid",
        prompt_len=256,
    )
    assert cfg_pl.prompt_len == 256
    assert cfg_pl.max_seq_len >= 512


def test_molmoact2_slow_fast_weight_binding_masking_and_cpu_forward(tmp_path: Path) -> None:
    _write_tiny_norm_stats(tmp_path, multi_tag=False)
    cfg = MolmoAct2Config.from_dict(_tiny_molmoact2_dict(), checkpoint_dir=tmp_path, max_seq_len=64)
    assert cfg.vit_active_layers == 4
    assert cfg.pooled_tokens_per_camera == 1
    assert cfg.action_head_dim == 16

    slow = MolmoAct2SlowStage(cfg, device="cpu")
    fast = MolmoAct2FastHead(cfg, device="cpu")
    assert isinstance(fast, FlowFastHead)
    fast.validate_channel(slow.channel)

    wmap = DeploymentWeightMap()
    slow.bind_weights(WeightBinder(wmap, tag="slow"))
    fast.bind_weights(WeightBinder(wmap, tag="fast"))

    state_dict: dict[str, torch.Tensor] = {}
    for _sid, p_key in wmap._slot_primary_key.items():
        rt = wmap._routes[p_key][0]
        if rt.kind == "param":
            state_dict[f"model.{p_key}"] = torch.randn(tuple(rt.binding.target.shape), dtype=torch.bfloat16) * 0.02
        elif rt.kind == "cpu":
            exp_shape = rt.binding.expected_shape
            assert exp_shape is not None
            state_dict[f"model.{p_key}"] = torch.randn(exp_shape, dtype=torch.bfloat16) * 0.02

    res = wmap.load(state_dict, strict_unexpected=True, require_complete=True)
    assert res.loaded_keys == len(state_dict)

    with pytest.raises(ValueError, match="at least 1 token"):
        slow.set_prompt([])

    # Sequence with BOS (5 == eos_token_id), two <im_patch> (102), user tokens, <im_end> (5), and <action_output> (80)
    token_ids = [5, 100, 102, 101, 100, 102, 101, 12, 13, 5, 14, 80]
    slow.set_prompt(token_ids)

    # EOS tokens (index 0 and index 9) and padding (>=12) are excluded from encoder_attention_mask in action_mode='both'
    enc_mask = slow.slot_var_enc_masks[0, 2]
    assert bool(enc_mask[0].item()) is False
    assert bool(enc_mask[9].item()) is False
    assert bool(enc_mask[1:9].all().item()) is True
    assert bool(enc_mask[10:12].all().item()) is True
    assert bool(enc_mask[12:].any().item()) is False

    slow_obs = torch.rand((1, 2, 3, 28, 28), dtype=torch.float32)
    ch_out = slow.encode_kv_channel(slow_obs)
    assert isinstance(ch_out, torch.Tensor)
    assert ch_out.shape == (1, cfg.max_seq_len, cfg.channel_hidden_dim)

    init_noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), dtype=torch.bfloat16)
    frozen_pref = torch.full((1, 2, cfg.action_dim), 0.125, dtype=torch.bfloat16)
    step_fn = fast.prepare_flow_velocity_from_channel(ch_out)
    actions = fast.integrate_flow(step_fn, init_noise, frozen_prefix=frozen_pref)
    assert actions.shape == (1, cfg.chunk_size, cfg.action_dim)
    assert torch.isfinite(actions).all()
    torch.testing.assert_close(actions[:, :2, :], frozen_pref)


def test_molmoact2_multi_step_state_depth_gate_and_zero_additional_vocab(tmp_path: Path) -> None:
    _write_tiny_norm_stats(tmp_path, multi_tag=False)
    proc_multi_obs = MolmoAct2Processor(_tiny_molmoact2_dict(n_obs_steps=2), tmp_path)
    assert proc_multi_obs.max_action_horizon == 4
    assert proc_multi_obs.default_action_horizon == 4
    obs_hist = proc_multi_obs.preprocess_observation(
        {
            "images": [np.zeros((16, 16, 3), dtype=np.uint8)],
            "state": np.stack([np.full(8, -1.0, dtype=np.float32), np.full(8, 3.0, dtype=np.float32)], axis=0),
            "instruction": "stack block",
        },
        slow_obs_shape=(2, 3, 28, 28),
        fast_obs_shape=(5, 16),
    )
    assert obs_hist.context == {}
    assert obs_hist.norm_state is not None and obs_hist.norm_state.shape == (16,)
    torch.testing.assert_close(obs_hist.norm_state[:8], torch.full((8,), -1.0))
    torch.testing.assert_close(obs_hist.norm_state[8:], torch.full((8,), 1.0))
    sliced = proc_multi_obs.postprocess_actions(torch.zeros((5, 16), dtype=torch.float32))
    assert sliced.shape == (4, 7)

    # action_expert_depth_gate=True + additional_vocab_size=0
    cfg_dg = MolmoAct2Config.from_dict(
        _tiny_molmoact2_dict(
            action_expert_depth_gate=True,
            depth_output_token_id=90,
            depth_start_token_id=91,
            depth_end_token_id=92,
            text_config={
                **_tiny_molmoact2_dict()["text_config"],  # type: ignore[dict-item]
                "vocab_size": 112,
                "additional_vocab_size": 0,
            },
        ),
        checkpoint_dir=tmp_path,
        max_seq_len=64,
    )
    assert cfg_dg.depth_gate_token_ids == (90, 91, 92)
    slow_dg = MolmoAct2SlowStage(cfg_dg, device="cpu")
    fast_dg = MolmoAct2FastHead(cfg_dg, device="cpu")
    wmap = DeploymentWeightMap()
    slow_dg.bind_weights(WeightBinder(wmap, tag="slow"))
    fast_dg.bind_weights(WeightBinder(wmap, tag="fast"))
    assert "model.transformer.wte.new_embedding" in wmap._routes
    assert wmap._resolve_routes("transformer.wte.new_embedding") is not None
    assert wmap._resolve_routes("model.model.transformer.wte.new_embedding") is not None
    sd: dict[str, torch.Tensor] = {}
    for _sid, p_key in wmap._slot_primary_key.items():
        rt = wmap._routes[p_key][0]
        shape = tuple(rt.binding.target.shape) if rt.kind == "param" else rt.binding.expected_shape
        assert shape is not None
        sd[f"model.{p_key}"] = torch.randn(shape, dtype=torch.bfloat16) * 0.02
    wmap.load(sd, strict_unexpected=True, require_complete=True)

    # Token sequence including depth tokens (91, 92) sets tail[:, :, 1] depth_mask and gates KV
    slow_dg.set_prompt([5, 100, 102, 101, 91, 92, 80])
    obs_1cam = torch.cat(
        [torch.rand((1, 1, 3, 28, 28)), torch.full((1, 1, 3, 28, 28), -1.0)],
        dim=1,
    )
    ch_dg = slow_dg.encode_kv_channel(obs_1cam)
    assert isinstance(ch_dg, torch.Tensor)
    assert bool((ch_dg[0, 4:6, -3] == 1.0).all())
    noise = torch.randn((1, cfg_dg.chunk_size, cfg_dg.max_action_dim), dtype=torch.bfloat16)
    out_dg = fast_dg.integrate_flow(fast_dg.prepare_flow_velocity_from_channel(ch_dg), noise)
    assert out_dg.shape == (1, cfg_dg.chunk_size, cfg_dg.action_dim)
    assert torch.isfinite(out_dg).all()

    # Multi-stage Slow pipeline (P=2) passes a single bfloat16 Tensor between stages and returns ln_f(x)
    from duort.models.layers import _SlowCalibrationCapture

    stg0 = MolmoAct2SlowStage(cfg_dg, layer_start=0, layer_end=1, is_first_stage=True, is_last_stage=False, device="cpu")
    stg1 = MolmoAct2SlowStage(cfg_dg, layer_start=1, layer_end=2, is_first_stage=False, is_last_stage=True, device="cpu")
    with torch.no_grad():
        assert stg0.vision_backbone is not None and slow_dg.vision_backbone is not None
        stg0.vision_backbone.load_state_dict(slow_dg.vision_backbone.state_dict())
        stg0._base_embed_cpu = slow_dg._base_embed_cpu
        stg0._embed_weight_cpu = slow_dg._embed_weight_cpu
        stg0.blocks[0].load_state_dict(slow_dg.blocks[0].state_dict())
        stg1.blocks[0].load_state_dict(slow_dg.blocks[1].state_dict())
        assert stg1.ln_f is not None and slow_dg.ln_f is not None
        stg1.ln_f.load_state_dict(slow_dg.ln_f.state_dict())
    stg0.set_prompt([5, 100, 102, 101, 91, 92, 80])

    cap_single = _SlowCalibrationCapture(slow_dg.channel.layers)
    cap_single.prompt_slot_ids = torch.zeros((1,), dtype=torch.int64)
    cap_single.seq_lens = torch.full((1,), cfg_dg.max_seq_len, dtype=torch.int32)
    top_single = slow_dg(obs_1cam.to(dtype=torch.bfloat16), cap_single)
    assert top_single.shape == (1, cfg_dg.max_seq_len, cfg_dg.hidden_size)
    assert int(cap_single.seq_lens.item()) == 7

    cap_pipe = _SlowCalibrationCapture(slow_dg.channel.layers)
    cap_pipe.prompt_slot_ids = torch.zeros((1,), dtype=torch.int64)
    cap_pipe.seq_lens = torch.full((1,), cfg_dg.max_seq_len, dtype=torch.int32)
    inter = stg0(obs_1cam.to(dtype=torch.bfloat16), cap_pipe)
    assert isinstance(inter, torch.Tensor) and inter.dtype == torch.bfloat16
    top_pipe = stg1(inter, cap_pipe)
    torch.testing.assert_close(top_pipe, top_single)
    assert cap_pipe.hidden is not None and cap_single.hidden is not None
    torch.testing.assert_close(cap_pipe.hidden, cap_single.hidden)
    assert int(cap_pipe.seq_lens.item()) == 7
    assert slow_dg.get_stream_prompt_meta(0)[0] == cfg_dg.max_seq_len


def test_molmoact2_lerobot_finetuned_checkpoint_and_short_horizon_timing(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    # 1. Short-horizon tags (chunk_size=3 google_robot_fractal, chunk_size=5 widowx_bridge) satisfy >= 85ms serve span
    for short_h in (3, 5, 10, 15, 30):
        c_short = MolmoAct2Config(chunk_size=short_h, max_action_horizon=30, max_seq_len=640)
        f_short = MolmoAct2FastHead(c_short, device="cpu")
        assert (f_short.chunk_size - 1) * f_short.resolve_step_dt_ms() >= 99.9

    # 2. Base HF metadata directory + fine-tuned LeRobot MolmoAct2 checkpoint directory
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps(_tiny_molmoact2_dict()), encoding="utf-8")

    lr_dir = tmp_path / "lerobot_ft"
    lr_dir.mkdir()
    lr_cfg = {
        "type": "molmoact2",
        "checkpoint_path": str(base_dir),
        "chunk_size": 8,
        "n_action_steps": 6,
        "action_mode": "continuous",
        "setup_type": "single franka robotic arm in libero",
        "control_mode": "delta end-effector pose",
        "image_keys": ["observation.images.image", "observation.images.wrist_image"],
        "normalize_language": False,
        "add_setup_tokens": True,
        "add_control_tokens": True,
        "num_state_tokens": 256,
        "num_inference_steps": 4,
    }
    (lr_dir / "config.json").write_text(json.dumps(lr_cfg), encoding="utf-8")

    # Incomplete directory without preprocessor/postprocessor safetensors must fail validate_checkpoint_dir
    assert MolmoAct2Processor.validate_checkpoint_dir(lr_cfg, lr_dir) is False

    pre_sf = "policy_preprocessor_step_2_molmoact2_masked_normalizer.safetensors"
    post_sf = "policy_postprocessor_step_1_molmoact2_masked_unnormalizer.safetensors"
    (lr_dir / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_preprocessor",
                "steps": [
                    {
                        "registry_name": "molmoact2_masked_normalizer",
                        "config": {"norm_map": {"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}},
                        "state_file": pre_sf,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lr_dir / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_postprocessor",
                "steps": [
                    {
                        "registry_name": "molmoact2_masked_unnormalizer",
                        "config": {"norm_map": {"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}},
                        "state_file": post_sf,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert MolmoAct2Processor.validate_checkpoint_dir(lr_cfg, lr_dir) is False

    save_file(
        {
            "observation.state.q01": torch.full((8,), -2.0, dtype=torch.float32),
            "observation.state.q99": torch.full((8,), 2.0, dtype=torch.float32),
            "observation.state.mask": torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float32),
        },
        str(lr_dir / pre_sf),
    )
    save_file(
        {
            "action.q01": torch.full((7,), -4.0, dtype=torch.float32),
            "action.q99": torch.full((7,), 4.0, dtype=torch.float32),
            "action.mask": torch.tensor([1, 1, 1, 1, 1, 1, 0], dtype=torch.float32),
        },
        str(lr_dir / post_sf),
    )
    assert MolmoAct2Processor.validate_checkpoint_dir(lr_cfg, lr_dir) is True

    # Write fine-tuned double-prefixed model.model.* + model.lm_head.weight safetensors
    cfg_probe = MolmoAct2Config.from_dict(lr_cfg, checkpoint_dir=lr_dir)
    assert cfg_probe.chunk_size == 8
    assert cfg_probe.max_action_horizon == 8
    assert cfg_probe.action_mode == "continuous"
    assert cfg_probe.normalize_language is False
    assert cfg_probe.num_inference_steps == 4

    s_probe = MolmoAct2SlowStage(cfg_probe, device="cpu")
    f_probe = MolmoAct2FastHead(cfg_probe, device="cpu")
    wm = DeploymentWeightMap(
        ignore_keys=("lm_head.weight", "transformer.rotary_emb.inv_freq", "model.model.transformer.rotary_emb.inv_freq")
    )
    s_probe.bind_weights(WeightBinder(wm, tag="slow"))
    f_probe.bind_weights(WeightBinder(wm, tag="fast"))
    ft_sd: dict[str, torch.Tensor] = {"model.lm_head.weight": torch.randn((112, 64), dtype=torch.bfloat16)}
    for _sid, p_key in wm._slot_primary_key.items():
        rt = wm._routes[p_key][0]
        sh = tuple(rt.binding.target.shape) if rt.kind == "param" else rt.binding.expected_shape
        assert sh is not None
        ft_sd[f"model.{p_key}"] = torch.randn(sh, dtype=torch.bfloat16) * 0.02
    save_file(ft_sd, str(lr_dir / "model.safetensors"))

    wm.load(ft_sd, strict_unexpected=True, require_complete=True)

    proc_lr = MolmoAct2Processor(lr_cfg, lr_dir)
    assert proc_lr.ckpt_dir == lr_dir
    assert proc_lr.default_action_horizon == 6
    assert proc_lr.camera_keys == ("observation.images.image", "observation.images.wrist_image")
    obs_lr = proc_lr.preprocess_observation(
        {
            "observation.images.image": np.zeros((16, 16, 3), dtype=np.uint8),
            "observation.images.wrist_image": np.zeros((16, 16, 3), dtype=np.uint8),
            "observation.state": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5], dtype=np.float32),
            "task": "Pick Bowl!",
        },
        slow_obs_shape=(2, 3, 28, 28),
        fast_obs_shape=(8, 16),
    )
    assert obs_lr.norm_state is not None
    assert pytest.approx(float(obs_lr.norm_state[0].item()), abs=1e-5) == 0.0
    assert pytest.approx(float(obs_lr.norm_state[7].item()), abs=1e-5) == -0.5
    post_lr = proc_lr.postprocess_actions(torch.full((8, 16), 0.5, dtype=torch.float32))
    assert post_lr.shape == (6, 7)
    assert pytest.approx(float(post_lr[0, 0].item()), abs=1e-5) == 2.0
    assert pytest.approx(float(post_lr[0, 6].item()), abs=1e-5) == 0.5


def test_molmoact2_so100_frame_transforms_image_fallback_and_in_memory_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors.torch import save_file

    import duort.models.molmoact2.modeling as modeling_mod
    from duort.models.molmoact2.modeling import build_molmoact2

    base_dir = tmp_path / "base_so100"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps(_tiny_molmoact2_dict()), encoding="utf-8")

    so_dir = tmp_path / "lerobot_so100"
    so_dir.mkdir()
    so_cfg = {
        "type": "molmoact2",
        "checkpoint_path": str(base_dir),
        "norm_tag": "so100_101",
        "chunk_size": 6,
        "n_action_steps": 4,
        "n_obs_steps": 2,
        "image_keys": [],
        "input_features": {
            "observation.images.front": {"type": "VISUAL", "shape": [3, 28, 28]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 28, 28]},
            "observation.state": {"type": "STATE", "shape": [6]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [6]}},
    }
    (so_dir / "config.json").write_text(json.dumps(so_cfg), encoding="utf-8")

    pre_sf = "pre_norm.safetensors"
    post_sf = "post_norm.safetensors"
    signs = [1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
    offsets = [0.0, 90.0, 90.0, 0.0, 0.0, 0.0]
    (so_dir / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_preprocessor",
                "steps": [
                    {
                        "registry_name": "molmoact2_state_frame_transform",
                        "config": {"joint_signs": signs, "joint_offsets": offsets},
                    },
                    {
                        "registry_name": "molmoact2_masked_normalizer",
                        "config": {"norm_map": {"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}},
                        "state_file": pre_sf,
                    },
                    {
                        "registry_name": "molmoact2_pack_inputs",
                        "config": {"image_keys": [], "allow_image_key_fallback": True},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (so_dir / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_postprocessor",
                "steps": [
                    {
                        "registry_name": "molmoact2_masked_unnormalizer",
                        "config": {"norm_map": {"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}},
                        "state_file": post_sf,
                    },
                    {
                        "registry_name": "molmoact2_action_frame_transform",
                        "config": {"joint_signs": signs, "joint_offsets": offsets},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Training joint frame band: joint 1 in [40, 140] (midpoint 90), joint 2 in [40, 140] (midpoint 90)
    q01 = torch.tensor([-50.0, 40.0, 40.0, -50.0, -50.0, 0.0], dtype=torch.float32)
    q99 = torch.tensor([50.0, 140.0, 140.0, 50.0, 50.0, 100.0], dtype=torch.float32)
    mask = torch.ones((6,), dtype=torch.float32)
    save_file({"observation.state.q01": q01, "observation.state.q99": q99, "observation.state.mask": mask}, str(so_dir / pre_sf))
    save_file({"action.q01": q01, "action.q99": q99, "action.mask": mask}, str(so_dir / post_sf))
    save_file({"dummy": torch.zeros((1,), dtype=torch.bfloat16)}, str(so_dir / "model.safetensors"))

    proc_so = MolmoAct2Processor(so_cfg, so_dir)
    assert proc_so.embodiment_tag == "so100_101"
    assert proc_so.supports_stepwise_postprocess is False
    assert proc_so.camera_keys == ("observation.images.front", "observation.images.wrist")
    assert proc_so.allow_image_key_fallback is True

    # LeRobot rollout fallback keys observation.images.cam0 / cam1 + joint frame transform:
    # raw state [0, 0, 0, 0, 0, 50] -> transformed [0, 90, 90, 0, 0, 50] -> exact midpoint 0.0 for all 6 joints!
    raw_st = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 50.0], [0.0, -50.0, 50.0, 0.0, 0.0, 50.0]], dtype=np.float32)
    obs_so = proc_so.preprocess_observation(
        {
            "observation.images.cam0": np.zeros((16, 16, 3), dtype=np.uint8),
            "observation.images.cam1": np.full((16, 16, 3), 255, dtype=np.uint8),
            "observation.state": raw_st,
            "task": "Grasp block",
        },
        slow_obs_shape=(2, 3, 28, 28),
        fast_obs_shape=(6, 16),
    )
    assert obs_so.slow_obs is not None and obs_so.slow_obs.shape == (2, 3, 28, 28)
    assert obs_so.norm_state is not None and obs_so.norm_state.shape == (12,)
    torch.testing.assert_close(obs_so.norm_state[:6], torch.zeros(6), atol=1e-5, rtol=1e-5)
    # Second step: joint 1 raw=-50 -> (-1)*(-50)+90 = 140 -> normalized +1.0; joint 2 raw=+50 -> 50+90=140 -> +1.0
    assert pytest.approx(float(obs_so.norm_state[7].item()), abs=1e-5) == 1.0
    assert pytest.approx(float(obs_so.norm_state[8].item()), abs=1e-5) == 1.0

    # Action inverse frame transform: normalized [0, +1, +1, 0, 0, 0] -> training [0, 140, 140, 0, 0, 50]
    # -> signs * (training - offsets) = [0, -1*(140-90)=-50, 1*(140-90)=+50, 0, 0, 50]
    norm_chunk = torch.zeros((6, 16), dtype=torch.float32)
    norm_chunk[:, 1] = 1.0
    norm_chunk[:, 2] = 1.0
    post_so = proc_so.postprocess_actions(norm_chunk)
    assert post_so.shape == (4, 6)
    torch.testing.assert_close(
        post_so[0],
        torch.tensor([0.0, -50.0, 50.0, 0.0, 0.0, 50.0], dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )

    # In-memory build_molmoact2 (checkpoint_dir=None) auto-sizes prompt_len for long string prompts
    class _StubEncoded:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _StubTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> _StubEncoded:
            del add_special_tokens
            return _StubEncoded([12] * max(1, len(text) // 2))

    monkeypatch.setattr(modeling_mod, "load_hf_tokenizer", lambda repo, checkpoint_dir=None: _StubTok())
    in_mem_cfg = dict(_tiny_molmoact2_dict())
    in_mem_cfg["prompt_len"] = 24
    # Verify prompt measurement path directly on CPU without overriding torch.device globally
    orig_bds = modeling_mod.build_dual_system

    def _cpu_build_dual_system(**bds_kw: object) -> object:
        orig_make_slow = bds_kw["make_slow_stage"]
        orig_make_fast = bds_kw["make_fast_head"]
        bds_kw["make_slow_stage"] = lambda lo, hi, is_first, is_last, _dev: orig_make_slow(  # type: ignore[misc]
            lo, hi, is_first, is_last, torch.device("cpu")
        )
        bds_kw["make_fast_head"] = lambda _dev, init_w: orig_make_fast(  # type: ignore[misc]
            torch.device("cpu"), init_w
        )
        return orig_bds(**bds_kw)  # type: ignore[arg-type]

    monkeypatch.setattr(modeling_mod, "build_dual_system", _cpu_build_dual_system)
    dep_cpu = build_molmoact2(
        in_mem_cfg,
        checkpoint_dir=None,
        weights={},
        strict_weights=False,
        slow_devices=((0,),),
        fast_devices=(0,),
        prompt=[5, 100, 102, 101, 12, 5, 80],
    )
    assert dep_cpu.slow_replicas[0][0].cfg.prompt_len == 24
    long_prompt = "pick up the red block and place it carefully inside the top wooden drawer " * 4
    dep_long = build_molmoact2(
        in_mem_cfg,
        checkpoint_dir=None,
        weights={},
        strict_weights=False,
        slow_devices=((0,),),
        fast_devices=(0,),
        prompt=long_prompt,
    )
    assert dep_long.slow_replicas[0][0].cfg.prompt_len > 24
