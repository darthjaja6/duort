from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from duort.models import ModelRegistry
from duort.models.xvla import (
    XVLAConfig,
    XVLAFastHead,
    XVLAProcessor,
    XVLASlowStage,
    build_xvla,
    resolve_xvla_domain_id,
)


def _tiny_xvla_dict(action_mode: str = "ee6d", **extra: object) -> dict[str, object]:
    d: dict[str, object] = {
        "model_type": "xvla",
        "architectures": ["XVLA"],
        "action_mode": action_mode,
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
    }
    d.update(extra)
    return d


def test_xvla_registry_and_domain_resolution(tmp_path: Path) -> None:
    assert "xvla" in ModelRegistry.list_models()
    assert ModelRegistry.resolve({"model_type": "xvla"}) is build_xvla
    assert ModelRegistry.resolve({"architectures": ["XVLA"]}) is build_xvla
    assert ModelRegistry.resolve_processor_cls({"model_type": "xvla"}) is XVLAProcessor

    assert resolve_xvla_domain_id("libero") == 3
    assert resolve_xvla_domain_id("Calvin") == 2
    assert resolve_xvla_domain_id("folding") == 5
    assert resolve_xvla_domain_id("7") == 7
    assert resolve_xvla_domain_id(checkpoint_dir=Path("/models/2toINF--X-VLA-Libero")) == 3
    assert resolve_xvla_domain_id(checkpoint_dir=Path("/models/lerobot--xvla-folding")) == 5
    with pytest.raises(ValueError, match="Unknown X-VLA embodiment_tag"):
        resolve_xvla_domain_id("unknown_robot")

    # Supports embodiment_id alias, explicit num_cameras override (<3), and lerobot/xvla-* keys
    (tmp_path / "policy_preprocessor.json").write_text(
        '{"steps": [{"registry_name": "xvla_add_domain_id", "config": {"domain_id": 6}}]}',
        encoding="utf-8",
    )
    lerobot_dict = _tiny_xvla_dict(
        action_mode="auto",
        num_views=None,
        num_image_views=3,
        num_denoising_steps=4,
        max_state_dim=32,
        tokenizer_max_length=12,
        resize_imgs_with_padding=[64, 64],
        output_features={"action": {"type": "ACTION", "shape": [9]}},
    )
    lerobot_dict.pop("num_views", None)
    lerobot_dict.pop("real_action_dim", None)
    lerobot_dict.pop("language_max_length", None)
    cfg_lr = XVLAConfig.from_dict(lerobot_dict, checkpoint_dir=tmp_path)
    assert cfg_lr.domain_id == 6
    assert cfg_lr.action_dim == 9
    assert cfg_lr.proprio_dim == 32
    assert cfg_lr.prompt_len == 12
    assert cfg_lr.rtc_conditioning_supported is False

    cfg_2v = XVLAConfig.from_dict(
        _tiny_xvla_dict(num_image_views=3, num_denoising_steps=4),
        embodiment_id=5,
        num_cameras=2,
    )
    assert cfg_2v.domain_id == 5
    assert cfg_2v.num_views == 2
    assert cfg_2v.num_inference_steps == 4


def test_xvla_slow_and_fast_cpu_shapes_rtc_splice_and_action_modes() -> None:
    for mode, expected_act_dim, expected_prop_dim in (
        ("ee6d", 20, 20),
        ("joint", 14, 14),
        ("auto", 7, 20),
    ):
        cfg = XVLAConfig.from_dict(_tiny_xvla_dict(action_mode=mode), embodiment_tag="libero", num_inference_steps=3)
        assert cfg.domain_id == 3
        assert cfg.action_dim == expected_act_dim
        assert cfg.proprio_dim == expected_prop_dim
        assert cfg.davit_grid_size == 2
        assert cfg.tokens_per_view == 5

        slow = XVLASlowStage(cfg, device="cpu")
        fast = XVLAFastHead(cfg, device="cpu")
        fast.validate_channel(slow.channel)

        # Fail fast if set_prompt called with string/tokens before weights loaded
        with pytest.raises(RuntimeError, match="shared.weight"):
            slow.set_prompt("pick cube")

        # Pre-padded token IDs are not corrupted with duplicate EOS after PAD
        slow._embed_weight_cpu = torch.ones((cfg.vocab_size, cfg.d_model), dtype=torch.bfloat16)
        slow._embed_weight_cpu[1].zero_()
        slow.set_prompt([0, 10, 11, 2, 1, 1])
        assert float(slow.lang_embeds[0, 4:].abs().max()) == 0.0

        # Valid all-black [0, 0, 0] view 1 remains active, while -1.0 view 2 is masked to exact zeros
        obs_2cam = torch.zeros((1, 3, 3, 64, 64), dtype=torch.float32)
        obs_2cam[:, 2].fill_(-1.0)
        hidden = slow.encode_vl_hidden(obs_2cam)
        assert hidden.shape == (1, cfg.channel_seq_len, cfg.projection_dim)
        # View 1 (tokens 13..17) is non-zero despite all-black pixels; View 2 (tokens 18..22) is exact zero
        assert float(hidden[0, 13:18].abs().max()) > 0.0
        assert float(hidden[0, 18:23].abs().max()) == 0.0

        proprio = torch.randn((1, cfg.proprio_dim), dtype=torch.bfloat16)
        frozen_pref = torch.full((1, 2, expected_act_dim), 0.375, dtype=torch.bfloat16)
        out = fast._denoise_actions(proprio, hidden, frozen_prefix=frozen_pref, state=None)
        assert out.shape == (1, cfg.chunk_size, expected_act_dim)
        assert torch.allclose(out[:, :2, :], frozen_pref)
        if mode == "ee6d":
            g = out[0, :, [9, 19]].float()
            assert bool((g >= 0.0).all() and (g <= 1.0).all())


def test_xvla_processor_multiview_padding_and_domain_validation(tmp_path: Path) -> None:
    # Unlocked base checkpoint does not shadow --embodiment-id in model_init_kwargs()
    unlocked = XVLAProcessor(_tiny_xvla_dict(), tmp_path)
    assert unlocked.model_init_kwargs() == {}
    assert unlocked.max_action_horizon is None
    assert unlocked.default_action_horizon is None

    # Float32 [0, 255] and [0, 1] NumPy frames and center-crop preprocessor_config.json are preserved accurately
    crop_dir = tmp_path / "crop_ckpt"
    crop_dir.mkdir()
    (crop_dir / "preprocessor_config.json").write_text(
        '{"do_center_crop": true, "size": {"height": 96, "width": 96}, "crop_size": {"height": 64, "width": 64}}',
        encoding="utf-8",
    )
    crop_proc = XVLAProcessor(
        _tiny_xvla_dict(
            domain_id=0,
            num_views=4,
            input_features={
                "observation.images.wrist_cam": {"type": "VISUAL", "shape": [3, 64, 64]},
                "observation.images.top_cam": {"type": "VISUAL", "shape": [3, 64, 64]},
            },
        ),
        crop_dir,
    )
    f255 = np.zeros((96, 96, 3), dtype=np.float32)
    f255[16:80, 16:80, :] = 127.5  # exact 64x64 center square at 0.5
    f01 = np.full((64, 64, 3), 0.25, dtype=np.float32)
    with pytest.raises(ValueError, match="domain_id=4"):
        crop_proc.preprocess_observation(
            {
                "observation.images.top_cam": f01,
                "observation.images.wrist_cam": f255,
                "proprio": np.ones((10,), dtype=np.float32),
                "domain_id": 4,
            },
            slow_obs_shape=(4, 3, 64, 64),
            fast_obs_shape=(20,),
        )
    declared_out = crop_proc.preprocess_observation(
        {
            "observation.images.top_cam": f01,
            "observation.images.wrist_cam": f255,
            "proprio": np.ones((10,), dtype=np.float32),
            "domain_id": 0,
        },
        slow_obs_shape=(4, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert declared_out.slow_obs is not None
    # Declared input_features order (wrist_cam first, top_cam second) is respected over wrist role heuristic
    assert pytest.approx(float(declared_out.slow_obs[0].mean()), abs=1e-4) == 0.5
    assert pytest.approx(float(declared_out.slow_obs[1].mean()), abs=1e-4) == 0.25
    assert bool((declared_out.slow_obs[2:] == -1.0).all())

    # OpenPI protocol payloads reorder wrist-first when camera_keys declares wrist first, and partial unknown keys fail loudly
    openpi_out = crop_proc.preprocess_observation(
        {
            "observation/image": f01,
            "observation/wrist_image": f255,
            "observation/state": np.ones((10,), dtype=np.float32),
            "language": "fold towel",
        },
        slow_obs_shape=(4, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert openpi_out.slow_obs is not None
    assert pytest.approx(float(openpi_out.slow_obs[0].mean()), abs=1e-4) == 0.5
    assert pytest.approx(float(openpi_out.slow_obs[1].mean()), abs=1e-4) == 0.25
    assert openpi_out.prompt == "fold towel"

    with pytest.raises(KeyError, match="Unrecognized camera key"):
        crop_proc.preprocess_observation(
            {
                "observation.images.wrist_cam": f255,
                "observation.images.typo_cam": f01,
                "proprio": np.ones((10,), dtype=np.float32),
            },
            slow_obs_shape=(4, 3, 64, 64),
            fast_obs_shape=(20,),
        )

    proc = XVLAProcessor(_tiny_xvla_dict(), tmp_path, embodiment_tag="libero")
    assert proc.model_init_kwargs() == {"embodiment_tag": "libero"}
    assert proc.prompt_capacity_for("pick up the bowl") == 8

    img0 = np.zeros((48, 48, 3), dtype=np.uint8)
    img1 = np.full((48, 48, 3), 128, dtype=np.uint8)
    processed = proc.preprocess_observation(
        {
            "image0": img0,
            "image1": img1,
            "proprio": np.ones((10,), dtype=np.float32),
            "language_instruction": "pick up the bowl",
            "domain_id": 3,
        },
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert processed.slow_obs is not None
    assert processed.slow_obs.shape == (3, 3, 64, 64)
    assert float(processed.slow_obs[0].abs().max()) == 0.0
    assert 0.45 < float(processed.slow_obs[1].mean()) < 0.55
    assert bool((processed.slow_obs[2] == -1.0).all())
    assert processed.fast_obs is not None and processed.fast_obs.shape == (20,)
    assert float(processed.fast_obs[:10].sum()) == 10.0
    assert float(processed.fast_obs[10:].abs().max()) == 0.0
    assert processed.prompt == "pick up the bowl"

    with pytest.raises(ValueError, match="domain_id=5"):
        proc.preprocess_observation(
            {"image0": img0, "proprio": np.ones((10,), dtype=np.float32), "domain_id": 5},
            slow_obs_shape=(3, 3, 64, 64),
            fast_obs_shape=(20,),
        )
    proc.set_domain_id(5)
    assert proc.model_init_kwargs() == {"domain_id": 5}
    proc.preprocess_observation(
        {"image0": img0, "proprio": np.ones((10,), dtype=np.float32), "domain_id": 5},
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )


def test_xvla_hf_florence_layout_weight_binding_and_so101_mode() -> None:
    from duort.models.hub import DeploymentWeightMap, WeightBinder

    d = _tiny_xvla_dict(action_mode="so101_bimanual", max_state_dim=32, hf_florence_layout=True)
    d["florence_config"]["vision_config"]["dim_embed"] = [16, 32, 48, 80]  # non-square 80 -> 64 projection
    cfg_hf = XVLAConfig.from_dict(d)
    assert cfg_hf.action_dim == 12
    assert cfg_hf.proprio_dim == 32
    assert cfg_hf.gripper_indices == (5, 11)

    slow_hf = XVLASlowStage(cfg_hf, device="cpu")
    fast_hf = XVLAFastHead(cfg_hf, device="cpu")
    wmap = DeploymentWeightMap()
    slow_hf.bind_weights(WeightBinder(wmap, tag="slow"))
    fast_hf.bind_weights(WeightBinder(wmap, tag="fast"))

    state_dict: dict[str, torch.Tensor] = {}
    for _sid, p_key in wmap._slot_primary_key.items():
        # Every primary key in hf_florence_layout=True must already follow native HF Florence-2 naming
        assert ".fn.dw." not in p_key and ".fn.net." not in p_key and "language_model.model." not in p_key
        rt = wmap._routes[p_key][0]
        if rt.kind == "param":
            tgt = rt.binding.target
            shape = (
                (tgt.shape[1], tgt.shape[0])
                if "multi_modal_projector.image_projection.weight" in p_key
                else tuple(tgt.shape)
            )
            state_dict[f"model.{p_key}"] = torch.randn(shape, dtype=torch.bfloat16) * 0.02
        elif rt.kind == "cpu":
            assert p_key == "vlm.language_model.shared.weight"
            state_dict[f"model.{p_key}"] = torch.randn((cfg_hf.vocab_size, cfg_hf.d_model), dtype=torch.bfloat16)

    res = wmap.load(state_dict, strict_unexpected=True, require_complete=True)
    assert res.loaded_keys == len(state_dict)
    slow_hf.set_prompt([0, 4, 5, 2])
    vis_out = slow_hf.encode_vl_hidden(torch.zeros((1, 3, 3, 64, 64), dtype=torch.float32))
    act_out = fast_hf._denoise_actions(torch.randn((1, 32), dtype=torch.bfloat16), vis_out, None, state=None)
    assert act_out.shape == (1, cfg_hf.chunk_size, 12)
    assert bool(((act_out[0, :, [5, 11]].float() >= 0.0) & (act_out[0, :, [5, 11]].float() <= 1.0)).all())


def test_xvla_live_lerobot_checkpoint_quirks_null_fields_and_stateless_postprocessor(tmp_path: Path) -> None:
    # Mirrors lerobot/xvla-agibot-world & lerobot/xvla-libero HF Hub artifacts:
    # - explicit nulls in florence_config.text_config
    # - tokenizer_max_length=1024 alongside max_len_seq=512 and policy_preprocessor.json max_length=50
    # - stateless unnormalizer_processor in policy_postprocessor.json (no state_file)
    d = _tiny_xvla_dict(
        action_mode="auto",
        max_len_seq=128,
        tokenizer_max_length=1024,
        n_action_steps=4,
        input_features={
            "observation.images.image": {"type": "VISUAL", "shape": [3, 64, 64]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 64, 64]},
        },
        output_features={"action": {"type": "ACTION", "shape": [20]}},
        normalization_mapping={"VISUAL": "IDENTITY", "STATE": "IDENTITY", "ACTION": "MEAN_STD"},
    )
    d.pop("language_max_length", None)
    txt = d["florence_config"]["text_config"]
    assert isinstance(txt, dict)
    txt["encoder_ffn_dim"] = None
    txt["scale_embedding"] = None
    txt["bos_token_id"] = None
    txt["pad_token_id"] = None
    txt["eos_token_id"] = None

    # Even without checkpoint_dir (in-memory state_dict build), overflowing tokenizer_max_length falls back to 50
    cfg_mem = XVLAConfig.from_dict(d)
    assert cfg_mem.prompt_len == 50
    assert cfg_mem.encoder_ffn_dim == 4096
    assert cfg_mem.bos_token_id == 0 and cfg_mem.pad_token_id == 1 and cfg_mem.eos_token_id == 2

    ckpt = tmp_path / "lerobot_xvla"
    ckpt.mkdir()
    (ckpt / "policy_preprocessor.json").write_text(
        '{"steps": ['
        '{"registry_name": "tokenizer_processor", "config": {"max_length": 16}}, '
        '{"registry_name": "xvla_add_domain_id", "config": {"domain_id": 3}}'
        "]}",
        encoding="utf-8",
    )
    (ckpt / "policy_postprocessor.json").write_text(
        '{"steps": ['
        '{"registry_name": "unnormalizer_processor", "config": {"norm_map": {"ACTION": "MEAN_STD"}}}'
        "]}",
        encoding="utf-8",
    )
    proc = XVLAProcessor(d, ckpt)
    assert proc.cfg.prompt_len == 16
    assert proc.cfg.domain_id == 3
    # model_init_kwargs stays empty unless --embodiment-tag or set_domain_id() was explicitly used, so --embodiment-id overrides work
    assert proc.model_init_kwargs() == {}
    assert XVLAConfig.from_dict(d, checkpoint_dir=ckpt, **proc.model_init_kwargs(), embodiment_id=5).domain_id == 5

    # OpenPI observation/image + observation/wrist_image preserves both views on lerobot/xvla-* (image, image2)
    lr_obs = proc.preprocess_observation(
        {
            "observation/image": np.zeros((64, 64, 3), dtype=np.uint8),
            "observation/wrist_image": np.full((64, 64, 3), 255, dtype=np.uint8),
            "observation/state": np.zeros((20,), dtype=np.float32),
            "prompt": "pick block",
        },
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert lr_obs.slow_obs is not None
    assert float(lr_obs.slow_obs[0].mean()) == 0.0
    assert pytest.approx(float(lr_obs.slow_obs[1].mean()), abs=1e-4) == 1.0
    assert bool((lr_obs.slow_obs[2] == -1.0).all())

    # LeRobot short camera keys ("image" + "image2") and mixed nested + top-level rejection
    lr_short = proc.preprocess_observation(
        {
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "image2": np.full((64, 64, 3), 255, dtype=np.uint8),
            "observation.state": np.zeros((20,), dtype=np.float32),
            "task": "pick block",
        },
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert lr_short.slow_obs is not None
    assert float(lr_short.slow_obs[0].mean()) == 0.0
    assert pytest.approx(float(lr_short.slow_obs[1].mean()), abs=1e-4) == 1.0
    with pytest.raises(KeyError, match="Ambiguous top-level"):
        proc.preprocess_observation(
            {
                "image0": np.zeros((64, 64, 3), dtype=np.uint8),
                "video": {"cam": np.zeros((64, 64, 3), dtype=np.uint8)},
            },
            slow_obs_shape=(3, 3, 64, 64),
            fast_obs_shape=(20,),
        )

    # build_xvla with strict_weights=False and square projection still detects HF Florence layout and transposes
    from duort.models.xvla.modeling import build_xvla

    sq_cfg = _tiny_xvla_dict(action_mode="auto", max_action_dim=20, real_action_dim=7)
    hf_proj = torch.arange(64 * 64, dtype=torch.bfloat16).reshape(64, 64)
    dep_partial = build_xvla(
        sq_cfg,
        None,
        slow_devices=[[0]] if torch.cuda.is_available() else [],
        fast_devices=[0] if torch.cuda.is_available() else [],
        weights={"model.vlm.multi_modal_projector.image_projection.weight": hf_proj},
        strict_weights=False,
    ) if torch.cuda.is_available() else None
    if dep_partial is not None:
        torch.testing.assert_close(dep_partial.slow_replicas[0][0].image_projection.cpu(), hf_proj.transpose(0, 1))

    # Action dimension bounds validation
    with pytest.raises(ValueError, match="action_dim"):
        XVLAConfig.from_dict(_tiny_xvla_dict(action_mode="auto", max_action_dim=8, real_action_dim=12))

    # postprocess_actions trims both n_action_steps (4) and real_action_dim (7) despite output_features width 20
    raw_chunk = torch.ones((6, 20), dtype=torch.float32) * 0.42
    trimmed = proc.postprocess_actions(raw_chunk)
    assert trimmed.shape == (4, 7)
    torch.testing.assert_close(trimmed, raw_chunk[:4, :7])

    # XVLAFastHead.set_noise copies in-place without reallocating base_noise (CUDA-Graph pointer safe)
    fast_cpu = XVLAFastHead(proc.cfg, device="cpu")
    ptr_before = fast_cpu.base_noise.data_ptr()
    fast_cpu.set_noise(torch.zeros((proc.cfg.chunk_size, proc.cfg.model_action_dim), dtype=torch.float32))
    assert fast_cpu.base_noise.data_ptr() == ptr_before
    with pytest.raises(ValueError, match="Expected noise shape"):
        fast_cpu.set_noise(torch.zeros((2, proc.cfg.chunk_size, proc.cfg.model_action_dim), dtype=torch.float32))

    # Conversely, if policy_postprocessor.json declares a state_file that is missing on disk, fail loudly
    broken = tmp_path / "broken_xvla"
    broken.mkdir()
    (broken / "policy_postprocessor.json").write_text(
        '{"steps": [{"registry_name": "unnormalizer_processor", '
        '"state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors", '
        '"config": {"norm_map": {"ACTION": "MEAN_STD"}}}]}',
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="postprocessor stats file is missing"):
        XVLAProcessor(d, broken)


def test_xvla_round5_edge_cases_uint8_slow_obs_3cam_0indexed_hot_sync_chunk_override_and_domain_sync(
    tmp_path: Path,
) -> None:
    from duort.models.hub import DeploymentWeightMap, WeightBinder

    # 1 & 2. lerobot/xvla-folding 3-camera checkpoint (image, image2, image3):
    # - 0-indexed {"image0", "image1", "image2"} does not collide with declared "image2"
    # - 4D stacked obs["images"] works cleanly
    # - uint8 obs["slow_obs"] preserves uint8 (so SlowStage scales by 1/255) and rejects int64 slow_obs
    d_3cam = _tiny_xvla_dict(
        action_mode="auto",
        num_image_views=3,
        input_features={
            "observation.images.image": {"type": "VISUAL", "shape": [3, 64, 64]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 64, 64]},
            "observation.images.image3": {"type": "VISUAL", "shape": [3, 64, 64]},
        },
        output_features={"action": {"type": "ACTION", "shape": [14]}},
    )
    proc_3cam = XVLAProcessor(d_3cam, tmp_path)
    out_3cam = proc_3cam.preprocess_observation(
        {
            "image0": np.zeros((64, 64, 3), dtype=np.uint8),
            "image1": np.full((64, 64, 3), 128, dtype=np.uint8),
            "image2": np.full((64, 64, 3), 255, dtype=np.uint8),
            "observation.state": np.zeros((20,), dtype=np.float32),
        },
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert out_3cam.slow_obs is not None
    assert float(out_3cam.slow_obs[0].mean()) == 0.0
    assert pytest.approx(float(out_3cam.slow_obs[1].mean()), abs=1e-2) == 128.0 / 255.0
    assert pytest.approx(float(out_3cam.slow_obs[2].mean()), abs=1e-4) == 1.0

    stacked_4d = np.stack(
        [
            np.zeros((64, 64, 3), dtype=np.uint8),
            np.full((64, 64, 3), 255, dtype=np.uint8),
        ],
        axis=0,
    )
    out_4d = proc_3cam.preprocess_observation(
        {"images": stacked_4d, "observation.state": np.zeros((20,), dtype=np.float32)},
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert out_4d.slow_obs is not None
    assert float(out_4d.slow_obs[0].mean()) == 0.0
    assert pytest.approx(float(out_4d.slow_obs[1].mean()), abs=1e-4) == 1.0
    assert bool((out_4d.slow_obs[2] == -1.0).all())

    u8_raw = torch.full((3, 3, 64, 64), 255, dtype=torch.uint8)
    u8_proc = proc_3cam.preprocess_observation(
        {"slow_obs": u8_raw, "observation.state": np.zeros((20,), dtype=np.float32)},
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    assert u8_proc.slow_obs is not None and u8_proc.slow_obs.dtype == torch.uint8
    with pytest.raises(TypeError, match="uint8"):
        proc_3cam.preprocess_observation(
            {"slow_obs": torch.ones((3, 3, 64, 64), dtype=torch.int64)},
            slow_obs_shape=(3, 3, 64, 64),
        )

    # 3. Cross-layout hot weight sync on square (64x64) and rectangular (80x64) image_projection in BOTH directions
    for hf_init in (False, True):
        cfg_x = XVLAConfig.from_dict(_tiny_xvla_dict(hf_florence_layout=hf_init))
        slow_x = XVLASlowStage(cfg_x, device="cpu")
        wmap = DeploymentWeightMap()
        slow_x.bind_weights(WeightBinder(wmap, tag="slow"))
        vendored_mat = torch.arange(64 * 64, dtype=torch.bfloat16).reshape(64, 64)
        hf_linear_w = vendored_mat.transpose(0, 1).contiguous() * 2.0

        wmap.load({"model.vlm.image_projection": vendored_mat}, strict_unexpected=True, require_complete=False)
        torch.testing.assert_close(slow_x.image_projection, vendored_mat)

        wmap.load(
            {"model.vlm.multi_modal_projector.image_projection.weight": hf_linear_w},
            strict_unexpected=True,
            require_complete=False,
        )
        torch.testing.assert_close(slow_x.image_projection, hf_linear_w.transpose(0, 1))

    # 4. Overriding chunk_size < native num_actions preserves exact trained pos_emb alignment on VLM/aux tokens
    d_pos = _tiny_xvla_dict(num_actions=6)
    cfg_full = XVLAConfig.from_dict(d_pos)
    cfg_sub = XVLAConfig.from_dict(d_pos, chunk_size=3)
    assert cfg_sub.chunk_size == 3 and cfg_sub.effective_model_chunk_size == 6
    torch.manual_seed(1234)
    fast_full = XVLAFastHead(cfg_full, device="cpu").eval()
    fast_sub = XVLAFastHead(cfg_sub, device="cpu").eval()
    with torch.no_grad():
        fast_full.pos_emb.copy_(torch.randn_like(fast_full.pos_emb))
        fast_sub.load_state_dict(fast_full.state_dict())
        vl_dummy = torch.randn((1, cfg_full.channel_seq_len, cfg_full.projection_dim), dtype=torch.bfloat16)
        prop_dummy = torch.randn((1, cfg_full.proprio_dim), dtype=torch.bfloat16)
        out_full = fast_full._denoise_actions(prop_dummy, vl_dummy, None, state=None)
        out_sub = fast_sub._denoise_actions(prop_dummy, vl_dummy, None, state=None)
    assert out_sub.shape == (1, 3, cfg_full.action_dim)
    torch.testing.assert_close(out_sub, out_full[:, :3, :])

    # 5. Domain resolution ignores ancestor OS path segments, prioritizes checkpoint_dir over stale _name_or_path,
    #    validates prompt_len / len_soft_prompts bounds, and avoids global/TLS processor side channels.
    anc_ckpt = tmp_path / "calvin_user" / "libero_eval" / "X-VLA-Pt"
    anc_ckpt.mkdir(parents=True)
    unlocked_proc = XVLAProcessor(_tiny_xvla_dict(), anc_ckpt)
    assert unlocked_proc.cfg.domain_id == 0
    assert unlocked_proc.model_init_kwargs() == {}
    # Unlocked foundation processor accepts valid runtime domain_id without TLS mutation, while rejecting out-of-range
    unlocked_proc.preprocess_observation(
        {"image0": np.zeros((64, 64, 3), dtype=np.uint8), "proprio": np.zeros((20,), dtype=np.float32), "domain_id": 6},
        slow_obs_shape=(3, 3, 64, 64),
        fast_obs_shape=(20,),
    )
    with pytest.raises(ValueError, match="out of range"):
        unlocked_proc.preprocess_observation(
            {
                "image0": np.zeros((64, 64, 3), dtype=np.uint8),
                "proprio": np.zeros((20,), dtype=np.float32),
                "domain_id": 99,
            },
            slow_obs_shape=(3, 3, 64, 64),
            fast_obs_shape=(20,),
        )

    ft_ckpt = tmp_path / "calvin_user" / "my-widowx-ft"
    ft_ckpt.mkdir(parents=True)
    locked_proc = XVLAProcessor(_tiny_xvla_dict(_name_or_path="2toINF/X-VLA-Libero"), ft_ckpt)
    assert locked_proc.cfg.domain_id == 0
    with pytest.raises(ValueError, match="domain_id=3"):
        locked_proc.preprocess_observation(
            {
                "image0": np.zeros((64, 64, 3), dtype=np.uint8),
                "proprio": np.zeros((20,), dtype=np.float32),
                "domain_id": 3,
            },
            slow_obs_shape=(3, 3, 64, 64),
            fast_obs_shape=(20,),
        )

    with pytest.raises(ValueError, match="prompt_len"):
        XVLAConfig.from_dict(_tiny_xvla_dict(), prompt_len=0)
    with pytest.raises(ValueError, match="len_soft_prompts"):
        XVLAConfig.from_dict(_tiny_xvla_dict(), len_soft_prompts=-1)
