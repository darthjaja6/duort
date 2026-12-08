"""Unit tests for Qwen3.5 hybrid layers and native Lambda0 and Reki dual-system plugins."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import pytest
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F
import yaml

from duort.channel import SemanticStateView
from duort.models.base import ModelRegistry
from duort.models.hub import DeploymentWeightMap, WeightBinder, resolve_checkpoint
from duort.models.lambda0 import (
    Lambda0Config,
    Lambda0DatasetNormalizer,
    Lambda0FastHead,
    Lambda0Processor,
    Lambda0SlowStage,
    discretize_lambda0_state_text,
)
from duort.models.layers import (
    Qwen3_5DecoderLayer,
    _SlowCalibrationCapture,
    build_qwen3_5_mrope_cos_sin,
    torch_chunk_gated_delta_rule,
)
from duort.models.reki import (
    RekiConfig,
    RekiFastHead,
    RekiProcessor,
    RekiSlowStage,
    build_reki,
    euler_xyz_to_rotvec,
    rotvec_to_euler_xyz,
)


def _recurrent_gated_delta_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    q = F.normalize(query.float(), p=2.0, dim=-1)
    k = F.normalize(key.float(), p=2.0, dim=-1)
    v = value.float()
    g_f = g.float()
    b_f = beta.float()
    bsz, seq_len, n_heads, k_dim = q.shape
    v_dim = v.size(-1)
    scale = 1.0 / math.sqrt(k_dim)
    q = q * scale
    state = torch.zeros((bsz, n_heads, k_dim, v_dim), dtype=torch.float32)
    outs = []
    for t in range(seq_len):
        decay = g_f[:, t].exp().unsqueeze(-1).unsqueeze(-1)
        state = state * decay
        k_t = k[:, t]
        v_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, t] - v_mem) * b_f[:, t].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        y_t = (state * q[:, t].unsqueeze(-1)).sum(dim=-2)
        outs.append(y_t)
    return torch.stack(outs, dim=1)


def test_qwen3_5_chunk_gated_delta_rule_and_padding_invariance() -> None:
    torch.manual_seed(7)
    bsz, seq_len, n_heads, k_dim, v_dim = 2, 70, 4, 16, 16
    q = torch.randn(bsz, seq_len, n_heads, k_dim)
    k = torch.randn(bsz, seq_len, n_heads, k_dim)
    v = torch.randn(bsz, seq_len, n_heads, v_dim)
    g = -torch.rand(bsz, seq_len, n_heads) * 0.5
    beta = torch.sigmoid(torch.randn(bsz, seq_len, n_heads))

    chunk_out = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=32)
    ref_out = _recurrent_gated_delta_reference(q, k, v, g, beta)
    assert torch.allclose(chunk_out, ref_out, atol=1e-4, rtol=1e-4)

    layer = Qwen3_5DecoderLayer(
        layer_type="linear_attention",
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        linear_num_k_heads=2,
        linear_num_v_heads=4,
        linear_head_k_dim=16,
        linear_head_v_dim=16,
        linear_conv_kernel_dim=4,
        device=torch.device("cpu"),
    )
    pos_3d = torch.arange(12, dtype=torch.long).view(1, 1, 12).expand(3, 1, 12)
    cos, sin = build_qwen3_5_mrope_cos_sin(
        pos_3d, head_dim=16, rope_theta=10000.0, partial_rotary_factor=0.5, mrope_section=(2, 1, 1)
    )
    x_a = torch.randn(1, 12, 64, dtype=torch.bfloat16)
    x_b = x_a.clone()
    x_b[:, 7:] = torch.randn(1, 5, 64, dtype=torch.bfloat16) * 50.0
    valid = torch.arange(12).unsqueeze(0) < 7

    y_a = layer(x_a, cos, sin, valid_mask=valid)
    y_b = layer(x_b, cos, sin, valid_mask=valid)
    assert torch.equal(y_a[:, :7], y_b[:, :7])
    assert float(y_b[:, 7:].abs().max().item()) == 0.0


class _CpuHiddenStateView(SemanticStateView):
    def __init__(self, hidden: torch.Tensor, *, prefix_valid: bool = False) -> None:
        bsz, seq_len, _ = hidden.shape
        self._cpu_hidden = hidden.contiguous()
        self._cpu_seq_lens = torch.full((bsz,), seq_len, dtype=torch.int32, device=hidden.device)
        super().__init__(
            k_pool=torch.empty(0),
            v_pool=torch.empty(0),
            page_timestamps=torch.zeros((1,), dtype=torch.int64),
            splitk_partial_out=torch.empty(0),
            splitk_partial_lse=torch.empty(0),
            page_table=torch.zeros((bsz, 1), dtype=torch.int32),
            seq_lens=self._cpu_seq_lens,
            t_now_ns=torch.zeros((bsz,), dtype=torch.int64),
            relative_time_rope=False,
            max_seq_len=seq_len,
            mode="hidden",
            prefix_valid=torch.full((bsz,), prefix_valid, dtype=torch.bool, device=hidden.device),
        )

    def read_hidden(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._cpu_hidden, self._cpu_seq_lens


def _make_synthetic_hidden_view(hidden: torch.Tensor, *, prefix_valid: bool = False) -> SemanticStateView:
    return _CpuHiddenStateView(hidden, prefix_valid=prefix_valid)


def _populate_synthetic_weights(
    wmap: DeploymentWeightMap, embed_key: str, vocab_size: int, hid: int, seed: int
) -> Dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    sd: Dict[str, torch.Tensor] = {
        embed_key: torch.randn(vocab_size, hid, dtype=torch.bfloat16) * 0.02,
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
    return sd


def test_lambda0_plugin_pipeline_and_rtc(tmp_path: Path) -> None:
    ckpt = tmp_path / "lambda0_ckpt"
    ckpt.mkdir(parents=True)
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

    cfg_raw = {
        "model_type": "lambda0",
        "image_size": 64,
        "num_cameras": 2,
        "num_actions": 6,
        "num_inference_steps": 2,
        "expert_hidden_size": 32,
        "expert_num_heads": 4,
        "expert_mlp_ratio": 2.0,
        "num_domains": 4,
        "soft_prompt_length": 4,
        "dim_time": 8,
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
    (ckpt / "processor_config.json").write_text(
        json.dumps({"image_processor": {"size": {"shortest_edge": 4096, "longest_edge": 65536}}}),
        encoding="utf-8",
    )

    norm = Lambda0DatasetNormalizer(ckpt / "normalization.json")
    assert torch.allclose(norm.normalize_proprio(torch.tensor([0.0, 1.0, 0.0])), torch.zeros(3), atol=1e-6)
    assert torch.allclose(
        norm.denormalize_action(torch.zeros((1, 4))),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        atol=1e-6,
    )
    assert discretize_lambda0_state_text("pick cube", torch.tensor([-1.0, 0.0, 1.0])) == (
        "Task: pick cube, State: 0 128 255;\nAction:"
    )

    cfg = Lambda0Config.from_dict(cfg_raw, checkpoint_dir=ckpt, normalizer=norm)
    slow = Lambda0SlowStage(cfg, checkpoint_dir=ckpt, device="cpu")
    fast = Lambda0FastHead(cfg, device="cpu")
    fast.validate_channel(slow.channel)

    wmap = DeploymentWeightMap()
    slow.bind_weights(WeightBinder(wmap, tag="slow"))
    fast.bind_weights(WeightBinder(wmap, tag="fast"))
    sd = _populate_synthetic_weights(wmap, "vlm.language_model.embed_tokens.weight", 64, 128, seed=11)
    save_file(sd, str(ckpt / "model.safetensors"))
    res = wmap.load(sd, strict_unexpected=True, require_complete=True)
    assert res.loaded_keys == len(sd)

    cfg_dict, resolved_dir = resolve_checkpoint(ckpt)
    proc = ModelRegistry.build_processor(resolved_dir, config=cfg_dict)
    assert isinstance(proc, Lambda0Processor)
    with pytest.raises(ValueError, match="embodiment_id"):
        proc.preprocess_observation(
            {
                "images": [torch.zeros((64, 64, 3), dtype=torch.uint8), torch.zeros((64, 64, 3), dtype=torch.uint8)],
                "state": [0.0, 1.0, 0.0],
                "prompt": "pick cube",
                "embodiment_id": 2,
            },
            slow_obs_shape=slow.obs_shape,
            fast_obs_shape=fast.obs_shape,
            fast_obs_is_noise=False,
        )

    tok_prompt = [1, 3, 5, 5, 5, 5, 4, 9, 10, 2]
    slow.set_prompt(tok_prompt)
    with pytest.raises(ValueError, match="out of vocabulary range"):
        slow.set_prompt([1, 3, 5, 5, 5, 5, 4, 99, 2])

    split_stages = slow.split_pipeline(["cpu", "cpu"])
    assert len(split_stages) == 2
    stg0, stg1 = split_stages

    obs = torch.rand((1, 2, 3, 64, 64), dtype=torch.bfloat16)
    ctx1 = _SlowCalibrationCapture(slow.channel.layers)
    ctx1.seq_lens = torch.tensor([slow.channel.frame_seq_len], dtype=torch.int32)
    out1 = slow(obs, ctx1)
    assert int(ctx1.seq_lens.item()) == slow.channel.frame_seq_len
    assert ctx1.hidden is not None

    ctx2 = _SlowCalibrationCapture(slow.channel.layers)
    ctx2.seq_lens = torch.tensor([slow.channel.frame_seq_len], dtype=torch.int32)
    mid = stg0(obs, ctx2)
    assert isinstance(mid, torch.Tensor)
    out2 = stg1(mid, ctx2)
    assert torch.equal(out1, out2)
    assert ctx2.hidden is not None and torch.equal(ctx1.hidden, ctx2.hidden)
    assert int(ctx2.seq_lens.item()) == slow.channel.frame_seq_len

    fast_obs = torch.zeros((1, 3), dtype=torch.bfloat16)
    prefix = torch.full((1, 2, 4), 0.25, dtype=torch.bfloat16)
    act_rtc = fast(fast_obs, _make_synthetic_hidden_view(ctx1.hidden, prefix_valid=True), prefix)
    assert act_rtc.shape == (1, 6, 4)
    assert torch.allclose(act_rtc[:, :2].float(), prefix.float(), atol=1e-3)

    # Configured chunk_size < num_actions slices returned action chunk horizon
    cfg_short = Lambda0Config.from_dict(cfg_raw, checkpoint_dir=ckpt, normalizer=norm, chunk_size=4)
    fast_short = Lambda0FastHead(cfg_short, device="cpu")
    wmap_short = DeploymentWeightMap()
    slow.bind_weights(WeightBinder(wmap_short, tag="slow"))
    fast_short.bind_weights(WeightBinder(wmap_short, tag="fast"))
    wmap_short.load(sd, strict_unexpected=True, require_complete=True)
    act_short = fast_short(fast_obs, _make_synthetic_hidden_view(ctx1.hidden, prefix_valid=True), prefix)
    assert act_short.shape == (1, 4, 4)
    assert torch.allclose(act_short[:, :2].float(), prefix.float(), atol=1e-3)

    # Dynamic embodiment switching and external RTC prefix buffers (arbitrary prefix length)
    fast.active_embodiment_id.fill_(2)
    fast.rtc_ext_prefix.zero_()
    fast.rtc_ext_prefix[0, :3] = -0.35
    fast.rtc_ext_len.fill_(3)
    act_ext = fast(
        fast_obs,
        _make_synthetic_hidden_view(ctx1.hidden, prefix_valid=False),
        torch.empty((1, 0, 4), dtype=torch.bfloat16),
    )
    assert act_ext.shape == (1, 6, 4)
    assert torch.allclose(act_ext[:, :3].float(), torch.full((1, 3, 4), -0.35), atol=1e-3)
    fast.rtc_ext_len.zero_()


def test_reki_rotations_spec_override_pipeline_and_register_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rv = torch.tensor([[0.25, -0.4, 0.15], [0.0, 0.0, 0.0], [-1.1, 0.7, -0.3]], dtype=torch.float32)
    eul = rotvec_to_euler_xyz(rv)
    rv_back = euler_xyz_to_rotvec(eul)
    assert torch.allclose(rv, rv_back, atol=1e-5)

    sd: Dict[str, torch.Tensor] = {}
    for raw_only in (True, False):
        ckpt = tmp_path / ("reki_raw" if raw_only else "reki_exported")
        ckpt.mkdir(parents=True)
        train_cfg = {
            "vlm_model_id": "Qwen/Qwen3.5-2B",
            "image_size": 64,
            "min_pixels": 4096,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "num_vision_pos_embeds": 16,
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
            "action_expert_hidden_size": 32,
            "action_expert_intermediate_size": 64,
            "action_expert_num_layers": 2,
            "action_expert_num_heads": 4,
            "action_expert_num_registers": 4,
            "history_k": 3,
            "max_action_dim": 8,
            "chunk_size": 50,
            "num_inference_steps": 2,
            "state_encoding": "adaln",
            "state_mlp_embodiments": {"single_arm_ee_euler": 8, "aloha": 14},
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
            "chunk_size": 10,
            "n_action_steps": 10,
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
        if not raw_only:
            (ckpt / "config.json").write_text(
                json.dumps({"type": "reki", "fps": 10.0, "n_action_steps": 10}),
                encoding="utf-8",
            )

        cfg = RekiConfig.from_dict(train_cfg, checkpoint_dir=ckpt, camera_resolutions=((64, 64), (64, 64)))
        slow = RekiSlowStage(cfg, checkpoint_dir=ckpt, device="cpu")
        fast = RekiFastHead(cfg, device="cpu")
        fast.validate_channel(slow.channel)
        wmap = DeploymentWeightMap()
        slow.bind_weights(WeightBinder(wmap, tag="slow"))
        fast.bind_weights(WeightBinder(wmap, tag="fast"))
        sd = _populate_synthetic_weights(wmap, "model.vlm_with_expert.vlm.lm_head.weight", 64, 128, seed=19)
        save_file(sd, str(ckpt / "model.safetensors"), metadata={"format": "pt", "tied_lm_head": "true"})
        if raw_only:
            ema_bf16_key = "model.vlm_with_expert.action_expert.registers"
            ema_fp32_key = "model.action_out_proj.bias"
            save_file(
                {
                    ema_bf16_key: torch.full(sd[ema_bf16_key].shape, 0.25, dtype=torch.float32),
                    ema_fp32_key: torch.full_like(sd[ema_fp32_key], 0.125),
                },
                str(ckpt / "ema.safetensors"),
            )

    raw_cfg, raw_resolved = resolve_checkpoint(tmp_path / "reki_raw")
    assert raw_cfg["type"] == "reki"
    assert (raw_resolved / "model.safetensors").exists()
    raw_loaded = load_file(str(raw_resolved / "model.safetensors"))
    assert raw_loaded["model.vlm_with_expert.action_expert.registers"].dtype == torch.bfloat16
    assert torch.allclose(
        raw_loaded["model.vlm_with_expert.action_expert.registers"].float(),
        torch.full_like(raw_loaded["model.vlm_with_expert.action_expert.registers"].float(), 0.25),
        atol=1e-3,
    )
    assert raw_loaded["model.action_out_proj.bias"].dtype == torch.float32
    assert torch.allclose(raw_loaded["model.action_out_proj.bias"].float(), torch.full((8,), 0.125), atol=1e-3)
    with safe_open(str(raw_resolved / "model.safetensors"), framework="pt", device="cpu") as sf_raw:
        assert sf_raw.metadata() == {"format": "pt", "tied_lm_head": "true"}

    ckpt = tmp_path / "reki_exported"
    cfg_dict, resolved_dir = resolve_checkpoint(ckpt)
    proc = RekiProcessor.from_checkpoint(
        cfg_dict,
        resolved_dir,
        camera_resolutions=((64, 64), (64, 64)),
    )
    assert isinstance(proc, RekiProcessor)
    assert proc.cfg.chunk_size == 10
    assert dict(proc.cfg.state_mlp_embodiments) == {"aloha": 14, "single_arm_ee_euler": 8}

    decoded = proc.postprocess_actions(torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]]]))
    assert pytest.approx(float(decoded[0, 0, 6].item()), abs=1e-5) == -0.5

    cfg = proc.cfg
    slow1 = RekiSlowStage(cfg, checkpoint_dir=resolved_dir, device="cpu")
    fast1 = RekiFastHead(cfg, device="cpu")
    wmap1 = DeploymentWeightMap()
    slow1.bind_weights(WeightBinder(wmap1, tag="slow"))
    fast1.bind_weights(WeightBinder(wmap1, tag="fast"))
    wmap1.load(sd, strict_unexpected=True, require_complete=True)

    # _RekiF32Linear keeps float32 buffers even across module .to(torch.bfloat16)
    fast1.to(dtype=torch.bfloat16)
    assert fast1.action_in_proj.weight.dtype == torch.float32
    assert fast1.action_out_proj.weight.dtype == torch.float32
    assert fast1.time_mlp_in.weight.dtype == torch.float32
    assert fast1.time_mlp_out.weight.dtype == torch.float32
    assert fast1.state_adaln_proj is not None and fast1.state_adaln_proj.weight.dtype == torch.float32

    # Unused state_mlps.<extra_emb>.* keys in checkpoint load cleanly under strict_weights=True
    import duort.models.reki.modeling as reki_mod

    orig_bds = reki_mod.build_dual_system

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

    monkeypatch.setattr(reki_mod, "build_dual_system", _cpu_build_dual_system)
    sd_with_extra = dict(sd)
    sd_with_extra["model.vlm_with_expert.state_mlps.unitree_g1.0.weight"] = torch.zeros((32, 28), dtype=torch.bfloat16)
    sd_with_extra["model.vlm_with_expert.state_mlps.unitree_g1.0.bias"] = torch.zeros((32,), dtype=torch.bfloat16)
    tok_prompt = [1, 3, 5, 5, 5, 5, 4, 3, 5, 5, 5, 5, 4, 9, 2]
    dep_cpu = build_reki(
        cfg_dict,
        resolved_dir,
        slow_devices=((0,),),
        fast_devices=(0,),
        prompt=tok_prompt,
        weights=sd_with_extra,
        strict_weights=True,
        camera_resolutions=((64, 64), (64, 64)),
    )
    assert len(dep_cpu.slow_replicas) == 1
    dep_slow0 = dep_cpu.slow_replicas[0][0]
    dep_fast0 = dep_cpu.fast_shards[0]
    assert isinstance(dep_slow0, RekiSlowStage) and isinstance(dep_fast0, RekiFastHead)
    dep_slow0.ensure_stream_capacity(80)
    assert dep_fast0.stream_capacity == 80
    assert dep_fast0.reg_cache_k.size(0) == 80

    slow1.set_prompt(tok_prompt)
    with pytest.raises(ValueError, match="out of vocabulary range"):
        slow1.set_prompt([1, 3, 5, 5, 5, 5, 4, 3, 5, 5, 5, 5, 4, 100, 2])

    split_stages = slow1.split_pipeline(["cpu", "cpu"])
    assert len(split_stages) == 2
    stg0, stg1 = split_stages

    obs = torch.rand((1, 2, 3, 64, 64), dtype=torch.bfloat16)
    c1 = _SlowCalibrationCapture(slow1.channel.layers)
    c1.seq_lens = torch.tensor([slow1.channel.frame_seq_len], dtype=torch.int32)
    out1 = slow1(obs, c1)
    assert int(c1.seq_lens.item()) == slow1.channel.frame_seq_len
    assert c1.hidden is not None
    frame1_hid = c1.hidden.clone()

    c2 = _SlowCalibrationCapture(slow1.channel.layers)
    c2.seq_lens = torch.tensor([slow1.channel.frame_seq_len], dtype=torch.int32)
    mid = stg0(obs, c2)
    out2 = stg1(mid, c2)
    assert torch.equal(out1, out2)
    assert c2.hidden is not None and torch.equal(frame1_hid, c2.hidden)
    assert int(c2.seq_lens.item()) == slow1.channel.frame_seq_len

    fast_obs = torch.zeros((1, 8), dtype=torch.bfloat16)
    empty_pref = torch.empty((1, 0, 7), dtype=torch.bfloat16)
    zero_hid = torch.zeros_like(frame1_hid)
    _ = fast1(fast_obs, _make_synthetic_hidden_view(zero_hid), empty_pref)
    assert int(fast1.reg_cache_n_valid[0].item()) == 0

    out_f1_t1 = fast1(fast_obs, _make_synthetic_hidden_view(frame1_hid), empty_pref)
    assert int(fast1.reg_cache_n_valid[0].item()) == 1
    # Repeating the identical Slow frame on async Fast ticks must NOT duplicate registers or alter outputs
    out_f1_t2 = fast1(fast_obs, _make_synthetic_hidden_view(frame1_hid), empty_pref)
    assert int(fast1.reg_cache_n_valid[0].item()) == 1
    assert torch.equal(out_f1_t1, out_f1_t2)

    # Advancing slow1 (even if set_prompt is re-called with the identical task) produces Slow frame 2 and keeps history
    slow1.set_prompt(tok_prompt)
    c1_f2 = _SlowCalibrationCapture(slow1.channel.layers)
    c1_f2.seq_lens = torch.tensor([slow1.channel.frame_seq_len], dtype=torch.int32)
    _ = slow1(obs * 0.5, c1_f2)
    assert c1_f2.hidden is not None
    frame2_hid = c1_f2.hidden.clone()
    out_f2_t1 = fast1(fast_obs, _make_synthetic_hidden_view(frame2_hid), empty_pref)
    assert int(fast1.reg_cache_n_valid[0].item()) == 2
    out_f2_t2 = fast1(fast_obs, _make_synthetic_hidden_view(frame2_hid), empty_pref)
    assert int(fast1.reg_cache_n_valid[0].item()) == 2
    assert torch.equal(out_f2_t1, out_f2_t2)

    # Switching prompts bumps prompt_epoch and automatically resets episode register history on next Slow frame
    slow1.set_prompt([1, 3, 5, 5, 5, 5, 4, 3, 5, 5, 5, 5, 4, 11, 2])
    c1_new_task = _SlowCalibrationCapture(slow1.channel.layers)
    c1_new_task.seq_lens = torch.tensor([slow1.channel.frame_seq_len], dtype=torch.int32)
    _ = slow1(obs, c1_new_task)
    assert c1_new_task.hidden is not None
    _ = fast1(fast_obs, _make_synthetic_hidden_view(c1_new_task.hidden), empty_pref)
    assert int(fast1.reg_cache_n_valid[0].item()) == 1

    # Stream capacity expansion beyond default 64 streams
    slow1._linked_fast_heads = []
    fast1.ensure_stream_capacity(80)
    assert fast1.stream_capacity == 80
    assert fast1.reg_cache_k.size(0) == 80

    fast1.reset_episode(0)
    assert int(fast1.reg_cache_n_valid[0].item()) == 0
    assert int(fast1.reg_cache_last_frame[0].item()) == -1
