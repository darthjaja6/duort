"""Unified 9-model GPU CUDA Graph parity, eager reference, FP8 fidelity, and NVTX tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple, Union

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
import yaml

from duort import (
    DualSystemDeployment,
    Engine,
    ModelRegistry,
    SemanticStateView,
    is_nvtx_enabled,
    nvtx_range,
    set_nvtx_enabled,
)
from duort.channel import _CLS_COMPILE_CACHE, _compile_fast_module_inplace, _load_ext
from duort.models.gr00t.config import GR00TConfig
from duort.models.gr00t.modeling import GR00TFastHead, GR00TSlowStage
from duort.models.lambda0 import Lambda0Config, Lambda0DatasetNormalizer, Lambda0FastHead, Lambda0SlowStage
from duort.models.layers import _SlowCalibrationCapture
from duort.models.lingbot.config import LingBotConfig
from duort.models.lingbot.modeling import LingBotFastHead, LingBotSlowStage
from duort.models.molmoact2 import MolmoAct2Config, MolmoAct2FastHead, MolmoAct2SlowStage
from duort.models.pi05.config import Pi05Config
from duort.models.pi05.modeling import Pi05FastHead, Pi05SlowStage
from duort.models.reki import RekiConfig, RekiFastHead, RekiSlowStage
from duort.models.smolvla.config import SmolVLAConfig
from duort.models.smolvla.modeling import SmolVLAFastHead, SmolVLASlowStage
from duort.models.spirit import SpiritConfig, SpiritFastHead, SpiritSlowStage
from duort.models.xvla import XVLAConfig, XVLAFastHead, XVLASlowStage

PromptVal = Union[Sequence[int], torch.Tensor]


def _synthesize_weights_from_bf16(
    dep_bf16: DualSystemDeployment,
    seed: int,
    *,
    default_cpu_shape: Tuple[int, int] = (128, 256),
) -> Dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    wmap = dep_bf16.weight_map()
    sd: Dict[str, torch.Tensor] = {}
    for _sid, p_key in wmap._slot_primary_key.items():
        if p_key in sd:
            continue
        rt = wmap._routes[p_key][0]
        if rt.kind == "param":
            t = rt.binding.target
            sd[p_key] = (torch.randn(tuple(t.shape), generator=gen, dtype=torch.float32) * 0.02).to(dtype=t.dtype)
        elif rt.kind == "cpu":
            exp_shape = rt.binding.expected_shape if rt.binding.expected_shape is not None else default_cpu_shape
            sd[p_key] = (torch.randn(tuple(exp_shape), generator=gen, dtype=torch.float32) * 0.02).to(
                dtype=rt.binding.dtype
            )
    for g in wmap._groups:
        for k, sh in zip(g.keys, g.shapes):
            sd[k] = (torch.randn(tuple(sh), generator=gen, dtype=torch.float32) * 0.02).to(dtype=g.dtype)
    return sd


def _wrap_single_gpu_deployment(
    slow: torch.nn.Module,
    fast: torch.nn.Module,
    *,
    action_dim: int,
    chunk_size: int,
) -> DualSystemDeployment:
    return DualSystemDeployment(
        channel=slow.channel,  # type: ignore[arg-type]
        slow_replicas=[[slow]],
        fast_shards=[fast],  # type: ignore[list-item]
        action_dim=action_dim,
        chunk_size=chunk_size,
        slow_obs_shape=tuple(slow.obs_shape),  # type: ignore[arg-type]
        fast_obs_shape=tuple(fast.obs_shape),  # type: ignore[arg-type]
        fast_obs_is_noise=bool(fast.fast_obs_is_noise),
    )


def _build_pi05(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    del tmp_path
    cfg = Pi05Config(
        num_layers=2,
        vlm_width=256,
        vlm_mlp_dim=512,
        expert_width=256,
        expert_mlp_dim=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vision_width=256,
        vision_mlp_dim=512,
        vision_layers=1,
        vision_heads=4,
        image_size=56,
        patch_size=14,
        num_cameras=1,
        prompt_len=8,
        vocab_size=128,
        chunk_size=6,
        action_dim=4,
        max_action_dim=16,
        num_inference_steps=3,
        fast_precision=precision,
    )
    dep = _wrap_single_gpu_deployment(
        Pi05SlowStage(cfg, device=dev),
        Pi05FastHead(cfg, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [2, 5, 7, 9]


def _build_smolvla(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    del tmp_path
    cfg = SmolVLAConfig(
        num_layers=2,
        vlm_width=256,
        vlm_mlp_dim=512,
        expert_width=256,
        expert_mlp_dim=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vision_width=256,
        vision_mlp_dim=512,
        vision_layers=1,
        vision_heads=4,
        image_size=56,
        patch_size=14,
        num_cameras=1,
        prompt_len=8,
        vocab_size=128,
        max_state_dim=16,
        chunk_size=6,
        action_dim=4,
        max_action_dim=16,
        num_inference_steps=3,
        fast_precision=precision,
    )
    dep = _wrap_single_gpu_deployment(
        SmolVLASlowStage(cfg, device=dev),
        SmolVLAFastHead(cfg, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [1, 4, 6, 8]


def _build_gr00t(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    del tmp_path
    cfg = GR00TConfig(
        backbone_type="eagle2",
        llm_layers=2,
        llm_width=256,
        llm_mlp_dim=512,
        llm_heads=4,
        llm_kv_heads=2,
        llm_head_dim=64,
        vocab_size=128,
        vision_width=256,
        vision_mlp_dim=512,
        vision_layers=1,
        vision_heads=4,
        image_size=56,
        patch_size=14,
        num_cameras=1,
        prompt_len=8,
        vl_sa_layers=1,
        vl_sa_heads=4,
        vl_sa_head_dim=64,
        vl_sa_mlp_dim=512,
        dit_layers=2,
        dit_heads=4,
        dit_head_dim=64,
        dit_output_dim=256,
        num_embodiments=2,
        embodiment_id=0,
        state_dim=8,
        action_dim=7,
        chunk_size=6,
        dit_action_horizon=6,
        num_inference_steps=3,
        fast_precision=precision,
    )
    dep = _wrap_single_gpu_deployment(
        GR00TSlowStage(cfg, device=dev),
        GR00TFastHead(cfg, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [2, 6, 9, 11]


def _build_lingbot(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    del tmp_path
    cfg = LingBotConfig(
        num_layers=2,
        vlm_width=128,
        vlm_mlp_dim=256,
        expert_width=128,
        expert_mlp_dim=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        mrope_section=(16, 8, 8),
        action_heads=4,
        action_kv_heads=2,
        action_head_dim=64,
        vision_width=128,
        vision_mlp_dim=256,
        vision_layers=2,
        vision_heads=4,
        image_size=32,
        patch_size=16,
        num_vision_pos_embeds=16,
        deepstack_visual_indexes=(0,),
        num_cameras=1,
        prompt_len=8,
        vocab_size=128,
        use_depth_align=True,
        use_moe=True,
        num_experts=4,
        top_k=2,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        max_state_dim=16,
        chunk_size=6,
        action_dim=7,
        max_action_dim=16,
        num_inference_steps=3,
        fast_precision=precision,
    )
    dep = _wrap_single_gpu_deployment(
        LingBotSlowStage(cfg, device=dev),
        LingBotFastHead(cfg, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    gen = torch.Generator(device="cpu").manual_seed(31)
    prompt_emb = torch.randn((4, cfg.vlm_width), generator=gen, dtype=torch.bfloat16) * 0.1
    return dep, prompt_emb


def _build_xvla(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    del tmp_path
    cfg = XVLAConfig.from_dict(
        {
            "model_type": "xvla",
            "architectures": ["XVLA"],
            "action_mode": "ee6d",
            "hidden_size": 64,
            "depth": 2,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "num_domains": 8,
            "len_soft_prompts": 4,
            "dim_time": 16,
            "max_len_seq": 128,
            "num_actions": 6,
            "max_action_dim": 20,
            "real_action_dim": 7,
            "language_max_length": 8,
            "image_size": 64,
            "num_denoising_steps": 3,
            "florence_config": {
                "projection_dim": 64,
                "vocab_size": 128,
                "vision_config": {
                    "depths": [1, 1, 1, 1],
                    "dim_embed": [16, 32, 48, 64],
                    "num_heads": [2, 4, 4, 8],
                    "num_groups": [2, 4, 4, 8],
                    "patch_size": [7, 3, 3, 3],
                    "patch_stride": [4, 2, 2, 2],
                    "patch_padding": [3, 1, 1, 1],
                    "patch_prenorm": [False, True, True, True],
                    "window_size": 4,
                    "image_feature_source": ["spatial_avg_pool", "temporal_avg_pool"],
                    "image_pos_embed": {"type": "learned_abs_2d", "max_pos_embeddings": 16},
                    "visual_temporal_embedding": {"type": "COSINE", "max_temporal_embeddings": 16},
                    "projection_dim": 64,
                },
                "text_config": {
                    "vocab_size": 128,
                    "d_model": 64,
                    "encoder_layers": 2,
                    "encoder_attention_heads": 4,
                    "encoder_ffn_dim": 128,
                    "max_position_embeddings": 64,
                    "scale_embedding": False,
                    "bos_token_id": 0,
                    "pad_token_id": 1,
                    "eos_token_id": 2,
                },
            },
        },
        fast_precision=precision,
    )
    dep = _wrap_single_gpu_deployment(
        XVLASlowStage(cfg, device=dev),
        XVLAFastHead(cfg, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [0, 5, 8, 2]


def _build_molmoact2(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    ckpt = tmp_path / f"molmo_{precision}"
    ckpt.mkdir(parents=True, exist_ok=True)
    norm_payload = {
        "norm_mode": "q01_q99",
        "metadata_by_tag": {
            "libero": {
                "setup_type": "single franka robotic arm in libero",
                "control_mode": "delta end-effector pose",
                "camera_keys": ["observation.images.image", "observation.images.wrist_image"],
                "action_horizon": 6,
                "n_action_steps": 6,
                "state_stats": {"q01": [-1.0] * 8, "q99": [1.0] * 8, "min": [-1.0] * 8, "max": [1.0] * 8},
                "action_stats": {"q01": [-2.0] * 7, "q99": [2.0] * 7},
            }
        },
    }
    (ckpt / "norm_stats.json").write_text(json.dumps(norm_payload), encoding="utf-8")
    cfg = MolmoAct2Config.from_dict(
        {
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
                "hidden_size": 64,
                "num_layers": 2,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "ffn_multiple_of": 16,
                "timestep_embed_dim": 16,
                "context_layer_norm": True,
                "qk_norm": True,
                "qk_norm_eps": 1e-6,
                "rope": True,
                "causal_attn": False,
            },
        },
        checkpoint_dir=ckpt,
        max_seq_len=64,
        fast_precision=precision,
    )
    dep = _wrap_single_gpu_deployment(
        MolmoAct2SlowStage(cfg, device=dev),
        MolmoAct2FastHead(cfg, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [5, 100, 102, 101, 100, 102, 101, 12, 13, 5, 14, 80]


def _build_lambda0(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    ckpt = tmp_path / f"lambda0_{precision}"
    ckpt.mkdir(parents=True, exist_ok=True)
    norm_payload = {
        "schema_version": 1,
        "release_contract": "lambda0_velocity_v1",
        "method": "q01_q99",
        "dataset_name": "unit_g1_sim",
        "action_space": "robot_g1_simple_sim",
        "coordinate_contract": "psi_simple_absolute_v1",
        "normalization_contract": "quantile_q01_q99_v1",
        "action_dim": 4,
        "proprio_dim": 3,
        "action": {"q01": [-1.0, -2.0, -0.5, 0.0], "location": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 2.0, 0.5, 1.0]},
        "proprio": {"q01": [-1.0, 0.0, -2.0], "location": [0.0, 1.0, 0.0], "scale": [1.0, 1.0, 2.0]},
    }
    (ckpt / "normalization.json").write_text(json.dumps(norm_payload), encoding="utf-8")
    (ckpt / "processor_config.json").write_text(
        json.dumps({"image_processor": {"size": {"shortest_edge": 4096, "longest_edge": 65536}}}),
        encoding="utf-8",
    )
    cfg_raw = {
        "model_type": "lambda0",
        "image_size": 64,
        "num_cameras": 2,
        "num_actions": 6,
        "num_inference_steps": 3,
        "expert_hidden_size": 64,
        "expert_num_heads": 4,
        "expert_mlp_ratio": 2.0,
        "num_domains": 4,
        "soft_prompt_length": 4,
        "dim_time": 16,
        "text_slot_capacity": 24,
        "state_conditioning_mode": "discrete_vlm",
        "state_discrete_bins": 256,
        "prediction_type": "velocity",
        "training_contract": "lambda0_velocity_v1",
        "default_embodiment_id": 1,
        "default_action_space_id": 3,
        "rtc_conditioning_supported": True,
        "action_space_specs": [
            {"id": 0, "name": "aux_space", "action_dim": 5, "proprio_dim": 2},
            {"id": 3, "name": "robot_g1_simple_sim", "action_dim": 4, "proprio_dim": 3},
        ],
        "qwen_config": {
            "pad_token_id": 0,
            "im_start_token_id": 1,
            "im_end_token_id": 2,
            "vision_start_token_id": 3,
            "vision_end_token_id": 4,
            "image_token_id": 5,
            "vision_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "depth": 2,
                "num_heads": 4,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 16,
            },
            "text_config": {
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "full_attention"],
                "vocab_size": 64,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [2, 1, 1],
                },
            },
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg_raw), encoding="utf-8")
    norm = Lambda0DatasetNormalizer(ckpt / "normalization.json")
    cfg = Lambda0Config.from_dict(cfg_raw, checkpoint_dir=ckpt, normalizer=norm)
    dep = _wrap_single_gpu_deployment(
        Lambda0SlowStage(cfg, checkpoint_dir=ckpt, device=dev),
        Lambda0FastHead(cfg, fast_precision=precision, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [1, 3, 5, 5, 5, 5, 4, 9, 10, 2]


def _build_reki(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    ckpt = tmp_path / f"reki_{precision}"
    ckpt.mkdir(parents=True, exist_ok=True)
    train_cfg = {
        "vision_width": 32,
        "vision_mlp_dim": 64,
        "vision_layers": 2,
        "vision_heads": 4,
        "vlm_hidden_size": 128,
        "vlm_intermediate_size": 128,
        "num_layers": 2,
        "vlm_num_heads": 4,
        "vlm_num_kv_heads": 2,
        "vlm_head_dim": 16,
        "linear_num_k_heads": 2,
        "linear_num_v_heads": 4,
        "linear_head_k_dim": 16,
        "linear_head_v_dim": 16,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "partial_rotary_factor": 0.5,
        "mrope_section": [2, 1, 1],
        "vocab_size": 64,
        "pad_token_id": 0,
        "im_start_token_id": 1,
        "im_end_token_id": 2,
        "vision_start_token_id": 3,
        "vision_end_token_id": 4,
        "image_token_id": 5,
        "action_expert_hidden_size": 64,
        "action_expert_intermediate_size": 128,
        "action_expert_num_layers": 2,
        "action_expert_num_heads": 4,
        "action_expert_num_registers": 4,
        "history_k": 3,
        "max_action_dim": 8,
        "chunk_size": 6,
        "num_inference_steps": 3,
        "state_encoding": "adaln",
        "state_mlp_embodiments": {"single_arm_ee_euler": 8},
        "use_camera_role_tokens": False,
        "prompt_verbosity": 1,
        "prompt_len": 16,
    }
    (ckpt / "train_config.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    spec = {
        "format_version": 1,
        "dataset": "libero",
        "embodiment": "single_arm_ee_euler",
        "robot_type": "franka",
        "control_mode": "delta end-effector",
        "camera_keys": ["camera_top", "camera_wrist_left"],
        "camera_indices": [0, 1],
        "prompt_fps": 10.0,
        "chunk_size": 6,
        "n_action_steps": 6,
        "state_dim": 8,
        "action_dim": 7,
        "state_euler_blocks": [[3, 6]],
        "state_recenter_roll": True,
        "euler_rot_dims": [3, 6],
        "per_task_stats": False,
    }
    (ckpt / "reki_inference.json").write_text(json.dumps(spec), encoding="utf-8")
    save_file(
        {
            "shared/state/qk01": torch.full((8,), -1.0, dtype=torch.float32),
            "shared/state/qk99": torch.full((8,), 1.0, dtype=torch.float32),
            "shared/action/qk01": torch.full((7,), -1.0, dtype=torch.float32),
            "shared/action/qk99": torch.full((7,), 1.0, dtype=torch.float32),
        },
        str(ckpt / "reki_stats.safetensors"),
    )
    (ckpt / "config.json").write_text(json.dumps({"type": "reki", "fps": 10.0, "n_action_steps": 6}), encoding="utf-8")
    cfg = RekiConfig.from_dict(
        train_cfg,
        checkpoint_dir=ckpt,
        camera_resolutions=((64, 64), (64, 64)),
    )
    dep = _wrap_single_gpu_deployment(
        RekiSlowStage(cfg, checkpoint_dir=ckpt, device=dev),
        RekiFastHead(cfg, fast_precision=precision, device=dev),
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    gen = torch.Generator(device="cpu").manual_seed(41)
    prompt_emb = torch.randn((4 + cfg.total_vision_tokens + 4, cfg.vlm_hidden_size), generator=gen, dtype=torch.bfloat16) * 0.1
    return dep, prompt_emb


def _build_spirit(tmp_path: Path, dev: torch.device, precision: str) -> Tuple[DualSystemDeployment, PromptVal]:
    ckpt = tmp_path / f"spirit_{precision}"
    (ckpt / "assets").mkdir(parents=True, exist_ok=True)
    (ckpt / "assets" / "preprocessor_config.json").write_text(
        json.dumps({"min_pixels": 4096, "max_pixels": 65536}),
        encoding="utf-8",
    )
    cfg_raw = {
        "format_version": 1,
        "state_dim": 6,
        "action_dim": 6,
        "max_state_dim": 8,
        "max_action_dim": 8,
        "horizon": 6,
        "denoise_steps": 3,
        "use_state": True,
        "state_bins": 256,
        "state_mask_indices": [2],
        "action_clip": 3.0,
        "expert_width": 64,
        "expert_layers": 2,
        "expert_intermediate": 128,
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
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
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
    (ckpt / "config.json").write_text(json.dumps(cfg_raw), encoding="utf-8")
    cfg = SpiritConfig.from_config_dict(cfg_raw, checkpoint_dir=ckpt, text_slot_capacity=32)
    slow = SpiritSlowStage(cfg, checkpoint_dir=ckpt, device=dev)
    fast = SpiritFastHead(cfg, mrope_position_delta=slow.mrope_position_delta, fast_precision=precision, device=dev)
    dep = _wrap_single_gpu_deployment(
        slow,
        fast,
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
    )
    return dep, [3, 5, 5, 5, 5, 4, 3, 5, 5, 5, 5, 4, 9, 10]


_TINY_MODEL_BUILDERS: Dict[str, Callable[[Path, torch.device, str], Tuple[DualSystemDeployment, PromptVal]]] = {
    "gr00t": _build_gr00t,
    "lambda0": _build_lambda0,
    "lingbot": _build_lingbot,
    "molmoact2": _build_molmoact2,
    "pi05": _build_pi05,
    "reki": _build_reki,
    "smolvla": _build_smolvla,
    "spirit": _build_spirit,
    "xvla": _build_xvla,
}


def _populate_tsc_from_slow(
    dep: DualSystemDeployment,
    slow_obs: torch.Tensor,
    dev: torch.device,
) -> Tuple[object, SemanticStateView]:
    _C = _load_ext()
    ch = dep.channel
    slow = dep.slow_replicas[0][0]
    fast = dep.fast_shards[0]
    bsz = int(slow_obs.size(0))
    slow.ensure_stream_capacity(bsz)

    cap = _SlowCalibrationCapture(ch.layers)
    metas = [slow.get_stream_prompt_meta(b) for b in range(bsz)]
    cap.prompt_slot_ids = torch.tensor([m[1] for m in metas], dtype=torch.int64, device=dev)
    cap.seq_lens = torch.tensor([m[0] for m in metas], dtype=torch.int32, device=dev)
    with torch.no_grad(), torch.cuda.device(dev):
        slow(slow_obs, cap)
    assert cap.seq_lens is not None
    eff_seql = cap.seq_lens.to(device=dev, dtype=torch.int32).contiguous()

    num_p = math.ceil(ch.max_seq_len / ch.page_size)
    max_pages = bsz * num_p + 16
    kv_mode = ch.mode == "kv"
    tsc = _C.TemporalStateCache(
        bsz,
        1,
        max_pages,
        ch.layers,
        ch.page_size,
        ch.num_kv_heads,
        ch.head_dim,
        ch.max_seq_len,
        kv_mode,
        max(64, dep.chunk_size, fast.max_q_len),
        fast.max_q_heads,
        dev.index or 0,
    )
    t_ns = 100_000_000
    if kv_mode:
        k_all = torch.stack([t for t in cap.k_layers if t is not None], dim=0)
        v_all = torch.stack([t for t in cap.v_layers if t is not None], dim=0)
        for b in range(bsz):
            tsc.write_single_stream_kv(b, k_all[:, b : b + 1].contiguous(), v_all[:, b : b + 1].contiguous(), t_ns, False)
    else:
        assert cap.hidden is not None
        for b in range(bsz):
            tsc.write_single_stream_hidden(b, cap.hidden[b : b + 1].contiguous(), t_ns)

    d_pt = torch.empty((bsz, tsc.max_pages_per_slot), dtype=torch.int32, device=dev)
    d_sl = torch.empty((bsz,), dtype=torch.int32, device=dev)
    d_tn = torch.empty((bsz,), dtype=torch.int64, device=dev)
    sids: List[int] = list(range(bsz))
    tsc.acquire_read_batch(0, sids, [t_ns] * bsz, d_pt, d_sl, d_tn)
    d_sl.copy_(eff_seql)
    view = SemanticStateView(
        k_pool=tsc.k_pool if kv_mode else None,
        v_pool=tsc.v_pool,
        page_timestamps=tsc.page_timestamps,
        splitk_partial_out=tsc.splitk_partial_out(0) if kv_mode else None,
        splitk_partial_lse=tsc.splitk_partial_lse(0) if kv_mode else None,
        page_table=d_pt,
        seq_lens=d_sl,
        t_now_ns=d_tn,
        relative_time_rope=ch.relative_time_rope,
        max_seq_len=ch.max_seq_len,
        mode=ch.mode,
    )
    return tsc, view


_CPU_VOCAB_SHAPES: Dict[str, Tuple[int, int]] = {
    "gr00t": (151680, 256),
    "lambda0": (64, 128),
    "lingbot": (151680, 128),
    "molmoact2": (112, 64),
    "pi05": (128, 256),
    "reki": (64, 128),
    "smolvla": (49280, 256),
    "spirit": (64, 128),
    "xvla": (128, 64),
}


def test_all_registered_models_covered_in_parity_guardrail() -> None:
    registered_builders = {ModelRegistry.resolve({"model_type": name}) for name in ModelRegistry.list_models()}
    covered_builders = {ModelRegistry.resolve({"model_type": name}) for name in _TINY_MODEL_BUILDERS}
    assert covered_builders == registered_builders


def test_nvtx_range_toggle_and_dynamo_fullgraph_safety() -> None:
    orig = is_nvtx_enabled()
    try:
        set_nvtx_enabled(True)
        assert is_nvtx_enabled() is True
        with nvtx_range("duort.test.eager"):
            x = torch.ones((2, 4), dtype=torch.float32)
            y = x + 1.0
        assert float(y.sum().item()) == 16.0

        @torch.compile(fullgraph=True)
        def _compiled_fn(inp: torch.Tensor) -> torch.Tensor:
            with nvtx_range("duort.test.compiled"):
                return inp * 2.0 + 1.0

        out = _compiled_fn(x)
        torch.testing.assert_close(out, torch.full((2, 4), 3.0))

        set_nvtx_enabled(False)
        assert is_nvtx_enabled() is False
        with nvtx_range("duort.test.disabled"):
            z = x * 3.0
        torch.testing.assert_close(z, torch.full((2, 4), 3.0))
    finally:
        set_nvtx_enabled(orig)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph parity guardrails")
@pytest.mark.parametrize("model_name", sorted(_TINY_MODEL_BUILDERS))
def test_compiled_vs_cudagraph_bitwise_and_eager_reference_parity(model_name: str, tmp_path: Path) -> None:
    if model_name == "lingbot":
        pytest.importorskip("triton")

    dev = torch.device("cuda:0")
    builder = _TINY_MODEL_BUILDERS[model_name]

    dep_eager, prompt_val = builder(tmp_path / "eager", dev, "bf16")
    sd = _synthesize_weights_from_bf16(
        dep_eager,
        seed=101 + len(model_name),
        default_cpu_shape=_CPU_VOCAB_SHAPES[model_name],
    )
    dep_eager.load_weights(sd, strict=True)
    dep_eager.slow_replicas[0][0].set_prompt(prompt_val)

    dep_comp, _ = builder(tmp_path / "comp", dev, "bf16")
    dep_comp.load_weights(sd, strict=True)
    dep_comp.slow_replicas[0][0].set_prompt(prompt_val)

    dep_graph, _ = builder(tmp_path / "graph", dev, "bf16")
    dep_graph.load_weights(sd, strict=True)
    dep_graph.slow_replicas[0][0].set_prompt(prompt_val)

    dep_eng, _ = builder(tmp_path / "eng", dev, "bf16")
    dep_eng.load_weights(sd, strict=True)
    dep_eng.slow_replicas[0][0].set_prompt(prompt_val)

    bsz = 2
    gen = torch.Generator(device="cpu").manual_seed(2026)
    slow_obs_a = torch.rand((bsz, *dep_eager.slow_obs_shape), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=torch.bfloat16
    )
    slow_obs_b = torch.rand((bsz, *dep_eager.slow_obs_shape), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=torch.bfloat16
    )
    fast_obs_a = (torch.randn((bsz, *dep_eager.fast_obs_shape), generator=gen, dtype=torch.float32) * 0.5).to(
        device=dev, dtype=torch.bfloat16
    )
    fast_obs_b = (torch.randn((bsz, *dep_eager.fast_obs_shape), generator=gen, dtype=torch.float32) * 0.5).to(
        device=dev, dtype=torch.bfloat16
    )
    pref_empty = torch.zeros((bsz, 0, dep_eager.action_dim), dtype=torch.bfloat16, device=dev)

    # 1. Uncompiled eager reference output
    _tsc_e, view_e = _populate_tsc_from_slow(dep_eager, slow_obs_b, dev)
    with torch.no_grad(), torch.cuda.device(dev):
        y_eager = dep_eager.fast_shards[0](fast_obs_b, view_e, pref_empty).float()
    assert torch.isfinite(y_eager).all()

    # 2. Compiled graph-outside vs captured CUDA Graph replay MUST be bitwise identical
    _CLS_COMPILE_CACHE.clear()
    _compile_fast_module_inplace(dep_comp.fast_shards[0])
    _compile_fast_module_inplace(dep_graph.fast_shards[0])

    _tsc_c_warm, view_c_warm = _populate_tsc_from_slow(dep_comp, slow_obs_a, dev)
    _tsc_g_warm, view_g_warm = _populate_tsc_from_slow(dep_graph, slow_obs_a, dev)

    st = torch.cuda.Stream(device=dev)
    f_in_st = fast_obs_a.clone()
    f_out_st = torch.empty((bsz, dep_graph.chunk_size, dep_graph.action_dim), dtype=torch.bfloat16, device=dev)

    with torch.no_grad(), torch.cuda.device(dev), torch.cuda.stream(st):
        for _ in range(3):
            _ = dep_comp.fast_shards[0](fast_obs_a, view_c_warm, pref_empty)
            f_out_st.copy_(dep_graph.fast_shards[0](f_in_st, view_g_warm, pref_empty))
        st.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=st):
            f_out_st.copy_(dep_graph.fast_shards[0](f_in_st, view_g_warm, pref_empty))
    st.synchronize()

    for d_copy in (dep_comp, dep_graph):
        fh = d_copy.fast_shards[0]
        if hasattr(fh, "reset_episode"):
            fh.reset_episode()  # type: ignore[operator]

    _tsc_c_b, view_c_b = _populate_tsc_from_slow(dep_comp, slow_obs_b, dev)
    _tsc_g_b, view_g_b = _populate_tsc_from_slow(dep_graph, slow_obs_b, dev)
    assert view_g_warm.v_pool is not None and view_g_b.v_pool is not None
    view_g_warm.v_pool.copy_(view_g_b.v_pool)
    if view_g_warm.k_pool is not None and view_g_b.k_pool is not None:
        view_g_warm.k_pool.copy_(view_g_b.k_pool)
    view_g_warm.page_timestamps.copy_(view_g_b.page_timestamps)
    view_g_warm.page_table.copy_(view_g_b.page_table)
    view_g_warm.seq_lens.copy_(view_g_b.seq_lens)
    view_g_warm.t_now_ns.copy_(view_g_b.t_now_ns)
    f_in_st.copy_(fast_obs_b)

    with torch.no_grad(), torch.cuda.device(dev), torch.cuda.stream(st):
        y_compiled_outside = dep_comp.fast_shards[0](fast_obs_b, view_c_b, pref_empty).clone()
        g.replay()
    st.synchronize()
    assert torch.equal(y_compiled_outside, f_out_st), (
        f"{model_name}: compiled graph-outside execution and CUDA Graph replay diverged "
        f"(max diff={(y_compiled_outside.float() - f_out_st.float()).abs().max().item()})"
    )

    # 3. Full Engine (Slow piecewise CUDA Graph + Fast bucket CUDA Graph) vs Eager reference
    with Engine(
        deployment=dep_eng,
        num_streams=bsz,
        slow_batch_size=bsz,
        buckets=(1, 2),
        max_slice_ms=50.0,
        step_dt_ms=25.0,
        rtc_inpaint=False,
    ) as eng:
        y_eng = eng.infer_batch(slow_obs_b, fast_obs_b, wait_slow=True, cpu=False)
        assert y_eng.shape == (bsz, dep_eng.chunk_size, dep_eng.action_dim)
        if model_name != "reki":
            assert torch.equal(y_eng, y_compiled_outside.float()), (
                f"{model_name}: full Engine CUDA Graph output differed from direct compiled output "
                f"(max diff={(y_eng - y_compiled_outside.float()).abs().max().item()})"
            )

    cos = float(F.cosine_similarity(y_eager.flatten(), y_eng.flatten(), dim=0).item())
    assert cos >= 0.999, f"{model_name}: eager vs Engine cosine similarity {cos:.6f} < 0.999"
    torch.testing.assert_close(y_eng, y_eager, atol=2e-2, rtol=2e-2)


_HAS_FP8 = torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 9)


@pytest.mark.skipif(not _HAS_FP8, reason="SM89+ FP8 Tensor Core GPU required")
@pytest.mark.parametrize("model_name", sorted(_TINY_MODEL_BUILDERS))
def test_fp8_cudagraph_determinism_and_bf16_fidelity(model_name: str, tmp_path: Path) -> None:
    if model_name == "lingbot":
        pytest.importorskip("triton")

    dev = torch.device("cuda:0")
    builder = _TINY_MODEL_BUILDERS[model_name]

    dep_bf16, prompt_val = builder(tmp_path / "bf16", dev, "bf16")
    sd = _synthesize_weights_from_bf16(
        dep_bf16,
        seed=505 + len(model_name),
        default_cpu_shape=_CPU_VOCAB_SHAPES[model_name],
    )
    dep_bf16.load_weights(sd, strict=True)
    dep_bf16.slow_replicas[0][0].set_prompt(prompt_val)

    dep_fp8_a, _ = builder(tmp_path / "fp8_a", dev, "fp8")
    dep_fp8_a.load_weights(sd, strict=True)
    dep_fp8_a.slow_replicas[0][0].set_prompt(prompt_val)
    dep_fp8_a.calibrate_fp8()

    dep_fp8_b, _ = builder(tmp_path / "fp8_b", dev, "fp8")
    dep_fp8_b.load_weights(sd, strict=True)
    dep_fp8_b.slow_replicas[0][0].set_prompt(prompt_val)
    dep_fp8_b.calibrate_fp8()

    bsz = 2
    gen = torch.Generator(device="cpu").manual_seed(4090)
    slow_obs = torch.rand((bsz, *dep_bf16.slow_obs_shape), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=torch.bfloat16
    )
    fast_obs = (torch.randn((bsz, *dep_bf16.fast_obs_shape), generator=gen, dtype=torch.float32) * 0.5).to(
        device=dev, dtype=torch.bfloat16
    )
    pref_empty = torch.zeros((bsz, 0, dep_bf16.action_dim), dtype=torch.bfloat16, device=dev)

    _CLS_COMPILE_CACHE.clear()
    _compile_fast_module_inplace(dep_fp8_a.fast_shards[0])
    _tsc_a, view_a = _populate_tsc_from_slow(dep_fp8_a, slow_obs, dev)
    with torch.no_grad(), torch.cuda.device(dev):
        for _ in range(2):
            _ = dep_fp8_a.fast_shards[0](fast_obs, view_a, pref_empty)
        if hasattr(dep_fp8_a.fast_shards[0], "reset_episode"):
            dep_fp8_a.fast_shards[0].reset_episode()  # type: ignore[operator]
        y_fp8_outside = dep_fp8_a.fast_shards[0](fast_obs, view_a, pref_empty).float()

    with Engine(
        deployment=dep_bf16,
        num_streams=bsz,
        slow_batch_size=bsz,
        buckets=(1, 2),
        max_slice_ms=50.0,
        step_dt_ms=25.0,
        rtc_inpaint=False,
    ) as eng_bf16:
        y_bf16 = eng_bf16.infer_batch(slow_obs, fast_obs, wait_slow=True, cpu=False)

    with Engine(
        deployment=dep_fp8_b,
        num_streams=bsz,
        slow_batch_size=bsz,
        buckets=(1, 2),
        max_slice_ms=50.0,
        step_dt_ms=25.0,
        rtc_inpaint=False,
    ) as eng_fp8:
        y_fp8_eng = eng_fp8.infer_batch(slow_obs, fast_obs, wait_slow=True, cpu=False)

    assert torch.isfinite(y_fp8_eng).all()
    if model_name != "reki":
        assert torch.equal(y_fp8_eng, y_fp8_outside), (
            f"{model_name} FP8: Engine CUDA Graph output differed from direct compiled FP8 output"
        )
    if y_bf16.norm().item() > 1e-4:
        cos = float(F.cosine_similarity(y_bf16.flatten(), y_fp8_eng.flatten(), dim=0).item())
        assert cos >= 0.985, f"{model_name}: FP8 vs BF16 cosine similarity {cos:.6f} < 0.985"


@pytest.mark.skipif(not _HAS_FP8, reason="SM89+ FP8 Tensor Core GPU required")
def test_fp8_per_channel_weight_scale_and_real_obs_calibration(tmp_path: Path) -> None:
    from duort.models.layers import FP8Linear

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(77)
    w = torch.randn((32, 32), generator=gen, dtype=torch.float32)
    w[:16] *= 8.0
    w[16:] *= 0.02
    w_bf16 = w.to(device=dev, dtype=torch.bfloat16)

    lin_bf16 = FP8Linear(32, 32, use_fp8=False, device=dev)
    lin_bf16.set_weight(w_bf16)
    lin_fp8 = FP8Linear(32, 32, use_fp8=True, device=dev)
    lin_fp8.set_weight(w_bf16)

    x = torch.randn((8, 32), generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    lin_fp8.begin_calibration()
    _ = lin_fp8(x)
    lin_fp8.finish_calibration()

    y_ref = lin_bf16(x).float()
    y_fp8 = lin_fp8(x).float()
    small_cos = float(F.cosine_similarity(y_ref[:, 16:].flatten(), y_fp8[:, 16:].flatten(), dim=0).item())
    assert small_cos > 0.995, f"Per-channel FP8Linear lost small-magnitude output channels (cos={small_cos:.6f})"

    dep_bf16, prompt_val = _TINY_MODEL_BUILDERS["pi05"](tmp_path / "cal_bf16", dev, "bf16")
    sd = _synthesize_weights_from_bf16(dep_bf16, seed=911, default_cpu_shape=_CPU_VOCAB_SHAPES["pi05"])
    cal_obs = torch.randint(0, 256, (3, *dep_bf16.slow_obs_shape), generator=gen, dtype=torch.uint8)

    dep_fp8, _ = _TINY_MODEL_BUILDERS["pi05"](tmp_path / "cal_fp8", dev, "fp8")
    dep_fp8.load_weights(sd, strict=True)
    dep_fp8.slow_replicas[0][0].set_prompt(prompt_val)
    dep_fp8.calibrate_fp8(slow_obs=cal_obs)
    assert dep_fp8._calibration_obs is not None and dep_fp8._calibration_obs.device.type == "cpu"
    scales_first = [
        m.act_scale.item() for m in dep_fp8.fast_shards[0].modules() if isinstance(m, FP8Linear) and m.use_fp8
    ]
    dep_fp8.calibrate_fp8()
    scales_recal = [
        m.act_scale.item() for m in dep_fp8.fast_shards[0].modules() if isinstance(m, FP8Linear) and m.use_fp8
    ]
    assert scales_first == scales_recal


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prompt_dedup_deferred_sync_and_set_state_invalidation() -> None:
    from duort.channel import SlowCaptureContext, TemporalChannel
    from duort.models.base import SlowBackbone, _defer_prompt_sync

    dev = torch.device("cuda:0")

    class _TrackedSlow(SlowBackbone):
        def __init__(self) -> None:
            super().__init__()
            self.channel = TemporalChannel(mode="hidden", hidden_dim=16, seq_len=4, page_size=16)
            self.obs_shape = (16,)
            self._init_prompt_ring(prompt_len=4, embed_dim=16, default_seq_len=4, device=dev, state_dim=4)
            self.calls = 0
            self.resets = 0

        def set_state(self, state: torch.Tensor) -> None:
            assert self.slot_states is not None
            self.slot_states.copy_(state.to(device=dev, dtype=torch.bfloat16).view(1, 4).expand_as(self.slot_states))

        def set_prompt(
            self,
            prompt,
            *,
            state=None,
            reset_episode: bool = False,
            stream_id=None,
            busy_rows=(-1, -1),
        ) -> None:
            self.calls += 1
            if reset_episode:
                self.resets += 1
            emb_dev = dev if (isinstance(state, torch.Tensor) and state.is_cuda) else torch.device("cpu")
            emb = torch.full((4, 16), float(len(prompt)), dtype=torch.bfloat16, device=emb_dev)
            st_t = state.to(dtype=torch.bfloat16) if isinstance(state, torch.Tensor) else None
            self._write_prompt_slot(emb, 4, stream_id, busy_rows, state=st_t)

        def forward(self, obs: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
            del ctx
            return obs

    slow = _TrackedSlow()
    slow.ensure_stream_capacity(4)
    st_a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    st_b = torch.tensor([5.0, 6.0, 7.0, 8.0])

    with _defer_prompt_sync([(slow, s) for s in range(4)]):
        for s in range(4):
            slow.set_prompt("pick bowl", state=st_a, stream_id=s)
    assert slow.calls == 4

    with _defer_prompt_sync([(slow, s) for s in range(4)]):
        for s in range(4):
            slow.set_prompt("pick bowl", state=st_a, stream_id=s, busy_rows=(0, 1))
    assert slow.calls == 4, "Identical per-stream prompt + state calls should short-circuit"

    slow.set_prompt("pick bowl", state=st_b, stream_id=2)
    assert slow.calls == 5

    # Imperative reset_episode=True must run immediately without being persisted into refresh_prompts().
    slow.set_prompt("pick bowl", state=st_b, reset_episode=True, stream_id=2)
    assert slow.calls == 6 and slow.resets == 1
    slow.set_prompt("pick bowl", state=st_b, reset_episode=False, stream_id=2)
    assert slow.calls == 6

    slow.set_state(st_b)
    slow.set_prompt("pick bowl", state=st_a, stream_id=0)
    assert slow.calls == 7, "set_state() must invalidate cached per-stream prompt/state signatures"

    slow.refresh_prompts()
    assert slow.calls == 11 and slow.resets == 1

    with _defer_prompt_sync([(slow, s) for s in range(4)]):
        for s in range(4):
            gpu_tmp_state = torch.full((4,), float(s + 1), device=dev)
            slow.set_prompt("gpu_state", state=gpu_tmp_state, stream_id=s)
    for s in range(4):
        _, active_row = slow.get_stream_prompt_meta(s)
        assert slow.slot_states is not None
        torch.testing.assert_close(
            slow.slot_states[active_row].float(),
            torch.full((4,), float(s + 1), device=dev),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_batched_camera_resize_and_sync_batch_parity(tmp_path: Path) -> None:
    from duort.models.processing import extract_camera_tensor

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(314)
    c0 = torch.randint(0, 256, (128, 160, 3), generator=gen, dtype=torch.uint8)
    c1 = torch.randint(0, 256, (128, 160, 3), generator=gen, dtype=torch.uint8)
    c2 = torch.randint(0, 256, (96, 96, 3), generator=gen, dtype=torch.uint8)

    obs_cpu = {"images": {"cam0": c0.numpy(), "cam1": c1.numpy(), "cam2": c2.numpy()}}
    obs_gpu = {"images": {"cam0": c0.to(dev), "cam1": c1.to(dev), "cam2": c2.to(dev)}}

    out_cpu = extract_camera_tensor(obs_cpu, (3, 3, 64, 64), letter_box=True)
    out_gpu_auto = extract_camera_tensor(obs_gpu, (3, 3, 64, 64), letter_box=True)
    out_gpu_explicit = extract_camera_tensor(obs_cpu, (3, 3, 64, 64), letter_box=True, device=dev)

    assert out_cpu is not None and out_cpu.device.type == "cpu" and out_cpu.shape == (3, 3, 64, 64)
    assert out_gpu_auto is not None and out_gpu_auto.device == dev and out_gpu_auto.shape == (3, 3, 64, 64)
    assert out_gpu_explicit is not None and out_gpu_explicit.device == dev
    assert torch.equal(out_gpu_auto, out_gpu_explicit)
    assert (out_cpu.int() - out_gpu_auto.cpu().int()).abs().max().item() <= 1

    dep, prompt_val = _TINY_MODEL_BUILDERS["smolvla"](tmp_path / "sync_par", dev, "bf16")
    sd = _synthesize_weights_from_bf16(dep, seed=424, default_cpu_shape=_CPU_VOCAB_SHAPES["smolvla"])
    dep.load_weights(sd, strict=True)
    dep.slow_replicas[0][0].set_prompt(prompt_val)

    bsz = 4
    slow_obs = torch.rand((bsz, *dep.slow_obs_shape), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=torch.bfloat16
    )
    fast_obs = torch.randn((bsz, *dep.fast_obs_shape), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=torch.bfloat16
    )

    with Engine(
        deployment=dep,
        num_streams=bsz,
        slow_batch_size=2,
        buckets=(1, 2, 4),
        max_slice_ms=50.0,
        step_dt_ms=25.0,
        rtc_inpaint=False,
    ) as eng:
        custom_st = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(custom_st):
            staged_slow = slow_obs.clone()
            staged_fast = fast_obs.clone()
            y_sync = eng.infer_batch(staged_slow, staged_fast, wait_slow=True, cpu=False)
        custom_st.synchronize()
        t_s = eng.push_slow_batch(slow_obs)
        assert eng.scheduler.wait_slow_settled(list(range(bsz)), t_s, 5.0)
        t_f = eng.push_fast_batch(fast_obs)
        assert eng.scheduler.wait_fast_committed(list(range(bsz)), t_f, 5.0)
        y_async = torch.stack([eng.read_stream_chunk(s, cpu=False) for s in range(bsz)], dim=0)
        assert torch.equal(y_sync, y_async)
