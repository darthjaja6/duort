from __future__ import annotations

import math
import pytest
import torch

import duort
import duort.models
from duort import Engine, FlowFastHead, SafetensorLoader, SlowBackbone, WeightBinder, capture_slow_calibration_sample
from duort.channel import SemanticStateView, SlowCaptureContext, TemporalChannel
from duort.models.base import DualSystemDeployment, ModelRegistry
from duort.models.gr00t.config import GR00TConfig
from duort.models.gr00t.modeling import GR00TFastHead, GR00TSlowStage
from duort.models.pi05.config import Pi05Config
from duort.models.pi05.modeling import Pi05FastHead, Pi05SlowStage
from duort.models.smolvla.config import SmolVLAConfig
from duort.models.smolvla.modeling import SmolVLAFastHead, SmolVLASlowStage
from duort.rl import (
    DeploymentWeightUpdater,
    RolloutEngine,
    build_deployment_from_state_dict,
    flow_sde_euler_step,
    flow_sde_sigmas,
    record_pooled_hidden_step,
    run_flow_sde_rollout,
)


def test_public_inference_surface_has_no_rl_leakage() -> None:
    rl_only_symbols = {
        "DeploymentWeightUpdater",
        "EngineWeightTarget",
        "RolloutEngine",
        "RolloutTrace",
        "build_deployment_from_state_dict",
        "flow_sde_euler_step",
        "flow_sde_sigmas",
        "record_pooled_hidden_step",
        "run_flow_sde_rollout",
    }
    assert rl_only_symbols.isdisjoint(set(duort.__all__))
    assert rl_only_symbols.isdisjoint(set(duort.models.__all__))

    for rl_method in (
        "rollout_batch",
        "read_pooled_hidden",
        "begin_weight_update",
        "finish_weight_update",
        "abort_weight_update",
        "update_weights",
        "as_weight_target",
    ):
        assert not hasattr(Engine, rl_method)
    assert "FlowFastHead" in duort.__all__
    assert "FlowFastHead" in duort.models.__all__


def test_flow_sde_noise_at_one_ode_and_sde_math() -> None:
    torch.manual_seed(0)
    B, H, D = 4, 10, 32
    num_steps = 5
    noise_level = 0.35
    x_t = torch.randn((B, H, D), dtype=torch.float32)
    v_t = torch.randn((B, H, D), dtype=torch.float32)
    eps = torch.randn((B, H, D), dtype=torch.float32)

    all_sigmas = flow_sde_sigmas(num_steps, noise_level).expand(B, -1)
    timesteps = torch.linspace(1.0, 1.0 / num_steps, num_steps)
    timesteps = torch.cat([timesteps, torch.tensor([0.0])])

    for step in range(num_steps):
        t_cur = timesteps[step]
        delta = timesteps[step] - timesteps[step + 1]
        denom = float(1.0 - timesteps[1]) if step == 0 else float(1.0 - t_cur)
        sig_i = noise_level * math.sqrt(float(t_cur) / denom)
        x0_pred = x_t - v_t * t_cur
        x1_pred = x_t + v_t * (1.0 - t_cur)
        x1_w = t_cur - delta - (sig_i**2) * delta / (2.0 * t_cur)
        x0_w = 1.0 - t_cur + delta
        ref_mean = x0_pred * x0_w + x1_pred * x1_w
        ref_std = math.sqrt(float(delta)) * sig_i
        ref_next = ref_mean + ref_std * eps
        ref_lp = -0.5 * (
            ((ref_next - ref_mean) / ref_std) ** 2
            + 2.0 * math.log(ref_std)
            + math.log(2.0 * math.pi)
        )

        got_next, got_lp = flow_sde_euler_step(
            x_t, v_t, step, num_steps, all_sigmas[:, step], eps, noise_at_one=True
        )
        torch.testing.assert_close(got_next, ref_next, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got_lp, ref_lp, atol=1e-5, rtol=1e-5)

        ode_next, ode_lp = flow_sde_euler_step(
            x_t,
            v_t,
            step,
            num_steps,
            torch.zeros((B,), dtype=torch.float32),
            eps,
            noise_at_one=True,
        )
        torch.testing.assert_close(ode_next, x_t - delta * v_t, atol=1e-5, rtol=1e-5)
        assert torch.count_nonzero(ode_lp) == 0


def test_flow_sde_noise_at_zero_and_run_rollout_loop() -> None:
    torch.manual_seed(1)
    B, H, D = 3, 8, 7
    num_steps = 4
    noise_level = 0.5
    x_t = torch.randn((B, H, D), dtype=torch.float32)
    v_t = torch.randn((B, H, D), dtype=torch.float32)
    eps = torch.randn((B, H, D), dtype=torch.float32)
    all_sigmas = flow_sde_sigmas(num_steps, noise_level).expand(B, -1)

    timesteps = torch.linspace(0.0, 1.0, num_steps + 1)
    ref_sigmas = noise_level * torch.sqrt(
        (1.0 - timesteps) / torch.where(timesteps == 0.0, timesteps[1], timesteps)
    )[:-1]

    for step in range(num_steps):
        t_in = timesteps[step].view(1, 1, 1).expand_as(x_t)
        delta = (timesteps[step + 1] - timesteps[step]).view(1, 1, 1).expand_as(x_t)
        x0_pred = x_t - v_t * t_in
        x1_pred = x_t + v_t * (1.0 - t_in)
        sig_i = ref_sigmas[step].view(1, 1, 1).expand_as(x_t)
        x0_w = 1.0 - (t_in + delta) - (sig_i**2) * delta / (2.0 * (1.0 - t_in))
        x1_w = t_in + delta
        ref_mean = x0_pred * x0_w + x1_pred * x1_w
        ref_std = torch.sqrt(delta) * sig_i
        ref_next = ref_mean + ref_std * eps

        got_next, got_lp = flow_sde_euler_step(
            x_t, v_t, step, num_steps, all_sigmas[:, step], eps, noise_at_one=False
        )
        torch.testing.assert_close(got_next, ref_next, atol=1e-5, rtol=1e-5)
        assert torch.isfinite(got_lp).all()

    noise = torch.randn((B, num_steps, H, D), dtype=torch.float32)
    actions, final_x, chains, lps = run_flow_sde_rollout(
        x_t,
        num_steps,
        all_sigmas,
        noise,
        lambda x, step: -0.5 * x,
        action_chunk=6,
        action_dim=4,
        noise_at_one=False,
    )
    assert actions.shape == (B, 6, 4)
    assert chains.shape == (B, num_steps + 1, H, D)
    assert lps.shape == (B, num_steps, H, D)
    torch.testing.assert_close(chains[:, -1], final_x)


def test_pi05_smolvla_gr00t_hot_weight_update_and_rollback() -> None:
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
        image_size=28,
        patch_size=14,
        num_cameras=1,
        prompt_len=8,
        chunk_size=6,
        action_dim=4,
        max_action_dim=16,
        num_inference_steps=3,
    )
    slow = Pi05SlowStage(cfg, device="cpu")
    fast = Pi05FastHead(cfg, device="cpu")
    dep = DualSystemDeployment(
        channel=slow.channel,
        slow_replicas=[[slow]],
        fast_shards=[fast],
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
        slow_obs_shape=slow.obs_shape,
        fast_obs_shape=fast.obs_shape,
        fast_obs_is_noise=True,
        ignore_weight_keys=("paligemma_with_expert.gemma_expert.lm_head.weight",),
    )
    updater = DeploymentWeightUpdater(dep)

    orig_slow_w = slow.layers[0].attn.q_proj.weight.clone()
    orig_fast_qkv_ptr = fast.layers[0].qkv_proj.weight.data_ptr()

    # 1. Partial Action-Expert-only transactional update preserves pointer addresses & leaves Slow untouched
    target = updater.as_weight_target(
        key_map=lambda k: k[len("model.") :] if k.startswith("model.") else k
    )
    updater.begin_weight_update()
    target.load_state_dict(
        {
            "model.action_out_proj.weight": torch.full(
                (16, 256), 0.25, dtype=torch.bfloat16
            ),
            "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight": torch.full(
                (256, 256), 0.5, dtype=torch.bfloat16
            ),
            "model.paligemma_with_expert.gemma_expert.lm_head.weight": torch.zeros(
                (16, 256)
            ),
        }
    )
    updated = updater.finish_weight_update()
    assert updated == 2
    assert updater.weight_version == 1
    assert fast.layers[0].qkv_proj.weight.data_ptr() == orig_fast_qkv_ptr
    torch.testing.assert_close(slow.layers[0].attn.q_proj.weight, orig_slow_w)
    torch.testing.assert_close(
        fast.layers[0].qkv_proj.weight[:256],
        torch.full((256, 256), 0.5, dtype=torch.bfloat16),
    )

    # 2. Aborted transaction rolls back staged weights cleanly
    updater.begin_weight_update()
    updater.update_weights(
        {"action_out_proj.weight": torch.full((16, 256), -3.0, dtype=torch.bfloat16)}
    )
    updater.abort_weight_update()
    torch.testing.assert_close(
        fast.action_out_proj.weight, torch.full((16, 256), 0.25, dtype=torch.bfloat16)
    )

    # 3. Unknown weight key or mid-dict shape error raises strictly without mutating any tensor
    ver_before = (updater.weight_version, updater.slow_weight_version)
    with pytest.raises(RuntimeError, match="not loaded"):
        updater.update_weights({"non_existent_layer.weight": torch.ones((4, 4))})
    with pytest.raises(ValueError, match="Shape mismatch"):
        updater.update_weights(
            {
                "action_out_proj.weight": torch.full((16, 256), 99.0, dtype=torch.bfloat16),
                "time_mlp_in.weight": torch.ones((3, 3), dtype=torch.bfloat16),
            }
        )
    torch.testing.assert_close(
        fast.action_out_proj.weight, torch.full((16, 256), 0.25, dtype=torch.bfloat16)
    )
    assert (updater.weight_version, updater.slow_weight_version) == ver_before

    # 4. Verify pooled Slow hidden recording with variable seq_lens, duplicate stream_ids,
    #    padded negative page_table rows, and torch.use_deterministic_algorithms(True)
    slow.ensure_stream_capacity(2)
    pooled_buf = torch.zeros((2, 4), dtype=torch.float32)
    ctx = SlowCaptureContext(
        k_pool=None,
        v_pool=None,
        page_timestamps=None,
        page_table=torch.tensor([[0, 1], [2, 3], [0, 1], [-1, -1]], dtype=torch.int32),
        start_page_idx=None,
        t_obs_ns=None,
        spatial_rope=False,
        relative_time_rope=False,
        spatial_grid_w=2,
        page_size=16,
        window_frames=1,
        frame_seq_len=12,
        mode="kv",
        slice_enabled=False,
        num_kv_heads=2,
        head_dim=16,
        device=torch.device("cpu"),
        prompt_slot_ids=torch.tensor([1, 6, 1, 6], dtype=torch.int32),
        seq_lens=torch.tensor([2, 4, 2, 4], dtype=torch.int32),
    )
    fake_hid = torch.arange(4 * 6 * 4, dtype=torch.float32).view(4, 6, 4)
    fake_hid[2].fill_(999.0)
    fake_hid[3].fill_(-999.0)
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        record_pooled_hidden_step(fake_hid, ctx, pooled_buf)
    finally:
        torch.use_deterministic_algorithms(prev_det)
    torch.testing.assert_close(pooled_buf[0], fake_hid[0, :2].mean(dim=0))
    torch.testing.assert_close(pooled_buf[1], fake_hid[1, :4].mean(dim=0))

    # 4b. Verify embedding hot-update automatically re-embeds cached token slots on GPU/CPU
    vocab_sz = cfg.vocab_size
    init_emb = torch.ones((vocab_sz, cfg.vlm_width), dtype=torch.bfloat16)
    slow._embed_weight_cpu = init_emb
    slow.set_prompt([2, 3, 4], stream_id=0)
    slow.set_prompt([5, 6], stream_id=1)
    capture_slow_calibration_sample([slow], slow.channel, slow.obs_shape)

    # Fast-only update does not touch Slow version or re-embed prompts
    slow_ver_before = updater.slow_weight_version
    updater.update_weights({"action_out_proj.weight": torch.zeros((16, 256), dtype=torch.bfloat16)})
    assert updater.slow_weight_version == slow_ver_before

    new_emb = torch.full((vocab_sz, cfg.vlm_width), 2.0, dtype=torch.bfloat16)
    stale_lm_head = torch.full((vocab_sz, cfg.vlm_width), -9.0, dtype=torch.bfloat16)
    updater.update_weights(
        {
            "paligemma_with_expert.paligemma.lm_head.weight": stale_lm_head,
            "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight": new_emb,
        }
    )
    expected_scaled = torch.full(
        (cfg.prompt_len, cfg.vlm_width), 2.0 * math.sqrt(cfg.vlm_width), dtype=torch.bfloat16
    )
    _, row0_after = slow.get_stream_prompt_meta(0)
    _, row1_after = slow.get_stream_prompt_meta(1)
    torch.testing.assert_close(slow.lang_embeds[row0_after], expected_scaled)
    torch.testing.assert_close(slow.lang_embeds[row1_after], expected_scaled)

    # Verify Pi05 discretized state kwarg is preserved across refresh_prompts()
    class _DummyTok:
        def token_to_id(self, _s: str) -> int:
            return 2

        def encode(self, s: str, add_special_tokens: bool = False):
            del add_special_tokens
            return type("E", (), {"ids": [ord(c) % 64 + 1 for c in s[:6]]})()

    slow._tokenizer = _DummyTok()
    slow.set_prompt("pick", state=[0.25, -0.5], stream_id=0)
    seq_with_state, _ = slow.get_stream_prompt_meta(0)
    slow.refresh_prompts()
    seq_after_refresh, _ = slow.get_stream_prompt_meta(0)
    assert seq_after_refresh == seq_with_state

    # 5. Exercise SmolVLA and GR00T partial weight updates
    smol_cfg = SmolVLAConfig(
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
        image_size=28,
        patch_size=14,
        num_cameras=1,
        prompt_len=8,
        max_state_dim=8,
        chunk_size=6,
        action_dim=4,
        max_action_dim=16,
        num_inference_steps=3,
    )
    smol_slow = SmolVLASlowStage(smol_cfg, device="cpu")
    smol_fast = SmolVLAFastHead(smol_cfg, device="cpu")
    smol_dep = DualSystemDeployment(
        channel=smol_slow.channel,
        slow_replicas=[[smol_slow]],
        fast_shards=[smol_fast],
        action_dim=smol_cfg.action_dim,
        chunk_size=smol_cfg.chunk_size,
        slow_obs_shape=smol_slow.obs_shape,
        fast_obs_shape=smol_fast.obs_shape,
        fast_obs_is_noise=True,
    )
    smol_res = smol_dep.load_weights(
        {
            "model.action_out_proj.weight": torch.ones(
                tuple(smol_fast.action_out_proj.weight.shape), dtype=torch.bfloat16
            ),
            "model.vlm_with_expert.lm_expert.layers.1.self_attn.k_proj.weight": torch.ones(
                tuple(smol_slow.layers[1].expert_k_proj.weight.shape),
                dtype=torch.bfloat16,
            ),
        },
        strict=True,
        allow_partial=True,
    )
    assert smol_res.loaded_keys == 2 and smol_res.touched_tags == frozenset({"slow", "fast"})

    gr_cfg = GR00TConfig(
        backbone_type="eagle2",
        llm_layers=2,
        llm_width=256,
        llm_mlp_dim=512,
        llm_heads=4,
        llm_kv_heads=2,
        llm_head_dim=64,
        vision_width=256,
        vision_mlp_dim=512,
        vision_layers=1,
        vision_heads=4,
        image_size=28,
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
    )
    gr_slow = GR00TSlowStage(gr_cfg, device="cpu")
    gr_fast = GR00TFastHead(gr_cfg, device="cpu")
    gr_dep = DualSystemDeployment(
        channel=gr_slow.channel,
        slow_replicas=[[gr_slow]],
        fast_shards=[gr_fast],
        action_dim=gr_cfg.action_dim,
        chunk_size=gr_cfg.chunk_size,
        slow_obs_shape=gr_slow.obs_shape,
        fast_obs_shape=gr_fast.obs_shape,
        fast_obs_is_noise=False,
    )
    gr_res = gr_dep.load_weights(
        {
            "action_head.model.proj_out_2.weight": torch.ones(
                tuple(gr_fast.proj_out_2.weight.shape), dtype=torch.bfloat16
            ),
            "action_head.model.transformer_blocks.0.attn1.to_q.weight": torch.ones(
                tuple(gr_fast.blocks[0].to_q.weight.shape), dtype=torch.bfloat16
            ),
        },
        strict=True,
        allow_partial=True,
    )
    assert gr_res.loaded_keys == 2 and gr_res.touched_tags == frozenset({"fast"})


def test_lingbot_partial_hot_sync() -> None:
    pytest.importorskip("triton")
    from duort.models.lingbot.config import LingBotConfig
    from duort.models.lingbot.modeling import LingBotFastHead, LingBotSlowStage

    lb_cfg = LingBotConfig(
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
        use_depth_align=True,
        use_moe=True,
        num_experts=4,
        top_k=2,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        max_state_dim=8,
        chunk_size=6,
        action_dim=7,
        max_action_dim=16,
        num_inference_steps=3,
    )
    lb_slow = LingBotSlowStage(lb_cfg, device="cpu")
    lb_fast = LingBotFastHead(lb_cfg, device="cpu")
    dep = DualSystemDeployment(
        channel=lb_slow.channel,
        slow_replicas=[[lb_slow]],
        fast_shards=[lb_fast],
        action_dim=lb_cfg.action_dim,
        chunk_size=lb_cfg.chunk_size,
        slow_obs_shape=lb_slow.obs_shape,
        fast_obs_shape=lb_fast.obs_shape,
        fast_obs_is_noise=False,
    )
    updater = DeploymentWeightUpdater(dep)

    updated = updater.update_weights(
        {
            "model.action_out_proj.weight": torch.ones(
                tuple(lb_fast.action_out_proj.weight.shape), dtype=torch.float32
            ),
            "model.qwenvl_with_expert.qwen_expert.model.layers.0.self_attn.q_proj.weight": torch.ones(
                (lb_fast.layers[0].q_dim, lb_cfg.expert_width), dtype=torch.bfloat16
            ),
            "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.experts.down_proj": torch.ones(
                tuple(lb_fast.layers[0].mlp.down_weight.shape), dtype=torch.bfloat16
            ),
            "model.qwenvl_with_expert.qwenvl.model.language_model.layers.1.input_layernorm.weight": torch.ones(
                tuple(lb_slow.layers[1].attn.input_layernorm.weight.shape), dtype=torch.bfloat16
            ),
            "model.depth_align_embs": torch.zeros(
                (lb_cfg.vlm_width, lb_cfg.num_task_tokens * 2), dtype=torch.float32
            ).t(),
            "model.current_shared_task_proj.bias": torch.full((lb_cfg.vlm_width,), 0.5, dtype=torch.float32),
        },
        strict=True,
    )
    assert updated == 6
    assert updater.weight_version == 1
    assert updater.slow_weight_version == 1
    torch.testing.assert_close(
        lb_slow.task_query_embs[: lb_cfg.num_task_tokens],
        torch.full((lb_cfg.num_task_tokens, lb_cfg.vlm_width), 0.5, dtype=torch.bfloat16),
    )


def test_custom_flow_model_zero_rl_code_supports_inference_and_rl(tmp_path) -> None:
    """A new FlowFastHead + SlowBackbone model written purely for inference works automatically with duort.rl."""
    from safetensors.torch import save_file

    class _MinimalSlow(SlowBackbone):
        def __init__(self) -> None:
            super().__init__()
            self.channel = TemporalChannel(mode="hidden", hidden_dim=16, seq_len=4, page_size=16)
            self.obs_shape = (16,)
            self._init_prompt_ring(prompt_len=4, embed_dim=16, default_seq_len=4, device=torch.device("cpu"))
            self.proj = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
            self.emb = torch.ones((8, 16), dtype=torch.bfloat16)
            self.requires_grad_(False)

        def bind_weights(self, binder: WeightBinder) -> None:
            binder.sub("slow.proj", self.proj)
            binder.cpu_tensor("slow.emb", lambda w: setattr(self, "emb", w), expected_shape=(8, 16))

        def set_prompt(self, prompt, stream_id=None, busy_rows=(-1, -1)) -> None:
            ids = torch.tensor(list(prompt), dtype=torch.long)
            padded = torch.zeros((4,), dtype=torch.long)
            padded[: len(ids)] = ids[:4]
            self._write_prompt_slot(self.emb[padded], min(len(ids), 4), stream_id, busy_rows)

        def forward(self, obs: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
            slots = self._resolve_prompt_slot_ids(obs.size(0), obs.device, ctx)
            hid = self.proj(obs.unsqueeze(1).expand(-1, 4, -1)) + self.lang_embeds.index_select(0, slots)
            ctx.write_hidden_state(hid)
            return hid

    class _MinimalFlowFast(FlowFastHead):
        fast_obs_is_noise = True
        flow_step_dtype = torch.bfloat16

        def __init__(self) -> None:
            super().__init__()
            self.action_dim = 4
            self.chunk_size = 5
            self.obs_shape = (5, 8)
            self.num_flow_steps = 4
            self.vel_proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            torch.nn.init.eye_(self.vel_proj.weight)
            self.requires_grad_(False)

        def prepare_flow_velocity(self, fast_obs: torch.Tensor, state: SemanticStateView):
            del fast_obs, state
            return lambda x_t, step: self.vel_proj(x_t)

    slow = _MinimalSlow()
    fast = _MinimalFlowFast()
    slow.set_prompt([1, 2], 0, (1, 2))

    dummy_view = SemanticStateView(
        k_pool=torch.empty(0),
        v_pool=torch.zeros((1, 16, 16), dtype=torch.bfloat16),
        page_timestamps=torch.zeros((1,), dtype=torch.int64),
        splitk_partial_out=torch.empty(0),
        splitk_partial_lse=torch.empty(0),
        page_table=torch.zeros((2, 1), dtype=torch.int32),
        seq_lens=torch.full((2,), 2, dtype=torch.int32),
        t_now_ns=torch.zeros((2,), dtype=torch.int64),
        relative_time_rope=False,
        max_seq_len=4,
        mode="hidden",
    )
    noise = torch.ones((2, 5, 8), dtype=torch.bfloat16)
    pref = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    out_inf = fast(noise, dummy_view, pref)
    assert out_inf.shape == (2, 5, 4)

    dep = DualSystemDeployment(
        channel=slow.channel,
        slow_replicas=[[slow]],
        fast_shards=[fast],
        action_dim=4,
        chunk_size=5,
        slow_obs_shape=(16,),
        fast_obs_shape=(5, 8),
        fast_obs_is_noise=True,
    )
    # Verify disk SafetensorLoader streaming uses the exact same push router as hot updates
    save_file(
        {
            "slow.proj.weight": torch.eye(16, dtype=torch.bfloat16),
            "slow.emb": torch.full((8, 16), 2.0, dtype=torch.bfloat16),
            "vel_proj.weight": torch.eye(8, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    dep.load_weights(SafetensorLoader(tmp_path), strict=True, allow_partial=False)

    updater = DeploymentWeightUpdater(dep)
    updater.begin_weight_update()
    updater.as_weight_target(strict=False).load_state_dict(
        {
            "slow.emb": torch.full((8, 16), 3.0, dtype=torch.bfloat16),
            "vel_proj.weight": torch.eye(8, dtype=torch.bfloat16) * 0.5,
            "critic.value_head.weight": torch.ones((1, 16), dtype=torch.float32),
        }
    )
    updater.finish_weight_update()
    _, active_row = slow.get_stream_prompt_meta(0)
    torch.testing.assert_close(slow.lang_embeds[active_row], torch.full((4, 16), 3.0, dtype=torch.bfloat16))

    step_fn = fast.prepare_flow_velocity(noise, dummy_view)
    acts, lat, chains, lps = run_flow_sde_rollout(
        noise.float(),
        fast.num_flow_steps,
        flow_sde_sigmas(fast.num_flow_steps, 0.2).expand(2, -1),
        torch.zeros((2, fast.num_flow_steps, 5, 8), dtype=torch.float32),
        step_fn,
        action_chunk=5,
        action_dim=4,
        noise_at_one=fast.flow_noise_at_one,
        step_dtype=fast.flow_step_dtype,
    )
    assert acts.shape == (2, 5, 4) and lat.shape == (2, 5, 8)
    assert chains.shape == (2, 5, 5, 8) and lps.shape == (2, 4, 5, 8)

    # Custom builder without weights kwarg: strict=True must reject missing weights (KeyError)
    reg_name = "_test_custom_flow_strict"
    prev_entries = list(ModelRegistry._entries)
    prev_by_name = dict(ModelRegistry._by_name)
    try:

        @ModelRegistry.register(reg_name)
        def _build_custom(
            config,
            checkpoint_dir,
            *,
            slow_devices=((0,),),
            fast_devices=(0,),
            fast_precision="bf16",
            prompt=None,
        ):
            del config, checkpoint_dir, slow_devices, fast_devices, fast_precision
            s = _MinimalSlow()
            f = _MinimalFlowFast()
            if prompt is not None:
                s.set_prompt([1, 2], 0)
            return DualSystemDeployment(
                channel=s.channel,
                slow_replicas=[[s]],
                fast_shards=[f],
                action_dim=4,
                chunk_size=5,
                slow_obs_shape=(16,),
                fast_obs_shape=(5, 8),
                fast_obs_is_noise=True,
            )

        with pytest.raises(KeyError):
            build_deployment_from_state_dict(
                reg_name,
                {},
                {"slow.proj.weight": torch.eye(16, dtype=torch.bfloat16)},
                slow_devices=0,
                fast_devices=0,
                strict=True,
            )

        dep_custom = build_deployment_from_state_dict(
            reg_name,
            {},
            {
                "slow.proj.weight": torch.eye(16, dtype=torch.bfloat16),
                "slow.emb": torch.ones((8, 16), dtype=torch.bfloat16),
                "vel_proj.weight": torch.eye(8, dtype=torch.bfloat16),
            },
            slow_devices=0,
            fast_devices=0,
            prompt=[1, 2],
            strict=True,
        )
        assert isinstance(dep_custom, DualSystemDeployment)
    finally:
        ModelRegistry._entries = prev_entries
        ModelRegistry._by_name = prev_by_name

    class _MissingBaseNoiseHead(FlowFastHead):
        fast_obs_is_noise = False
        action_dim = 4
        chunk_size = 5
        obs_shape = (4,)

        def prepare_flow_velocity(self, fast_obs: torch.Tensor, state: SemanticStateView):
            del fast_obs, state
            return lambda x_t, _step: x_t

    with pytest.raises(NotImplementedError, match="base_noise"):
        _MissingBaseNoiseHead()(torch.zeros((2, 4), dtype=torch.bfloat16), dummy_view, pref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for C++ scheduler batch test")
def test_rollout_engine_batch_slow_and_pooled_hidden_no_tearing() -> None:
    cfg = Pi05Config(
        num_layers=2,
        vlm_width=256,
        vlm_mlp_dim=512,
        expert_width=256,
        expert_mlp_dim=512,
        num_heads=4,
        num_kv_heads=1,
        head_dim=64,
        vision_width=256,
        vision_mlp_dim=512,
        vision_layers=1,
        vision_heads=4,
        image_size=28,
        patch_size=14,
        num_cameras=1,
        prompt_len=8,
        chunk_size=6,
        action_dim=4,
        max_action_dim=16,
        num_inference_steps=2,
    )
    slow = Pi05SlowStage(cfg, device="cuda:0")
    fast = Pi05FastHead(cfg, device="cuda:0")
    dep = DualSystemDeployment(
        channel=slow.channel,
        slow_replicas=[[slow]],
        fast_shards=[fast],
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
        slow_obs_shape=slow.obs_shape,
        fast_obs_shape=fast.obs_shape,
        fast_obs_is_noise=True,
        step_dt_ms=20.0,
    )
    rl_engine = RolloutEngine(
        deployment=dep,
        num_streams=8,
        slow_devices=0,
        fast_devices=0,
        slow_batch_size=8,
        max_slice_ms=100.0,
        compile_fast=True,
        rtc_inpaint=False,
        record_pooled_hidden=True,
    )
    try:
        obs8 = torch.rand((8, *slow.obs_shape), dtype=torch.bfloat16, device="cuda:0")
        trace = rl_engine.rollout_batch(obs8, stream_ids=list(range(8)), wait_slow=True)
        assert trace.actions.shape == (8, 6, 4)
        pooled = rl_engine.read_pooled_hidden(list(range(8)))
        assert pooled.shape == (8, 256)
        assert pooled.dtype == torch.float32
        rl_engine.engine.scheduler.reset_telemetry()

        rl_engine.rollout_batch(obs8[:4], stream_ids=[0, 1, 2, 3], wait_slow=True)
        assert rl_engine.engine.scheduler.telemetry().slow_batches_completed == 1

        rl_engine.rollout_batch(obs8, stream_ids=list(range(8)), wait_slow=True)
        assert rl_engine.engine.scheduler.telemetry().slow_batches_completed == 2

        # Fast-only rollout step (slow_obs=None, wait_slow=False) works with record_pooled_hidden=True
        fast_only_tr = rl_engine.rollout_batch(None, stream_ids=[0, 1], wait_slow=False)
        assert fast_only_tr.actions.shape == (2, 6, 4)

        with pytest.raises(TypeError, match="sequence of per-stream prompts"):
            rl_engine.infer_batch(obs8, prompts="bare_str_rejected")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="wait_slow=False"):
            rl_engine.infer_batch(obs8, wait_slow=False)

        # Nested weight updates & transactions inside `with rl_engine.paused():` must never deadlock
        with rl_engine.paused():
            rl_engine.update_weights(
                {"action_out_proj.weight": torch.zeros_like(fast.action_out_proj.weight)},
                strict=True,
            )
            rl_engine.begin_weight_update()
            rl_engine.update_weights(
                {"action_out_proj.bias": torch.zeros_like(fast.action_out_proj.bias)}
            )
            rl_engine.finish_weight_update(strict=True)

        rl_engine.reset()
        with pytest.raises(RuntimeError, match="no published Slow state"):
            rl_engine.read_pooled_hidden([0])
    finally:
        rl_engine.stop()

    # Verify FP8 calibration idempotency (second calibration after tiny initial scales matches single-pass calibration)
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) >= (8, 9):
        from duort.models.layers import FP8Linear, calibrate_fp8_submodules

        torch.manual_seed(7)
        lin_ref = FP8Linear(64, 64, use_fp8=True, device="cuda:0")
        lin_two = FP8Linear(64, 64, use_fp8=True, device="cuda:0")
        real_w = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda:0") * 2.5
        sample_x = torch.randn((4, 16, 64), dtype=torch.bfloat16, device="cuda:0") * 3.0
        calibrate_fp8_submodules(lin_two, lambda: lin_two(sample_x * 1e-4))
        assert float(lin_two.act_scale.item()) == pytest.approx(1e-4)
        lin_ref.set_weight(real_w)
        lin_two.set_weight(real_w)
        calibrate_fp8_submodules(lin_ref, lambda: lin_ref(sample_x))
        calibrate_fp8_submodules(lin_two, lambda: lin_two(sample_x))
        torch.testing.assert_close(lin_two.act_scale, lin_ref.act_scale)
        torch.testing.assert_close(lin_two.inv_act_scale, lin_ref.inv_act_scale)

    from duort.models.lingbot.config import LingBotConfig
    from duort.rl import build_deployment_from_state_dict

    dep_n17 = build_deployment_from_state_dict(
        "gr00t_n1_7",
        {"type": "pi05", "model_type": "gr00t"},
        {},
        prompt=[1, 2],
        strict=False,
        llm_layers=2,
        llm_width=128,
        llm_mlp_dim=256,
        llm_heads=4,
        llm_kv_heads=2,
        llm_head_dim=64,
        mrope_section=(16, 8, 8),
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
        vl_sa_layers=1,
        vl_sa_heads=4,
        vl_sa_head_dim=32,
        vl_sa_mlp_dim=256,
        dit_layers=1,
        dit_heads=4,
        dit_head_dim=32,
        dit_output_dim=128,
        num_embodiments=2,
        embodiment_id=0,
        state_dim=8,
        action_dim=4,
        chunk_size=6,
        dit_action_horizon=8,
        num_inference_steps=2,
    )
    assert dep_n17.slow_replicas[0][0].cfg.backbone_type == "qwen3_vl"

    lb_prec = "fp8" if (major, minor) >= (8, 9) else "bf16"
    dep_lb = build_deployment_from_state_dict(
        "lingbot",
        {},
        {
            "qwenvl_with_expert.qwen_expert.model.layers.0.mlp.experts.down_proj": torch.ones(
                (4, 128, 64), dtype=torch.bfloat16
            )
        },
        fast_precision=lb_prec,
        strict=False,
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
        use_moe=True,
        num_experts=4,
        top_k=2,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        max_state_dim=8,
        chunk_size=6,
        action_dim=4,
        max_action_dim=16,
        num_inference_steps=2,
    )
    assert isinstance(dep_lb.slow_replicas[0][0].cfg, LingBotConfig)
    assert dep_lb.slow_replicas[0][0].cfg.use_depth_align is True
    if (major, minor) >= (8, 9):
        from duort.channel import _compile_fast_module_inplace

        _compile_fast_module_inplace(dep_lb.fast_shards[0])
        dep_lb.calibrate_fp8()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for 4-model Engine + RolloutEngine test")
def test_all_four_flow_models_cuda_inference_rtc_and_rollout() -> None:
    from duort.models.lingbot.config import LingBotConfig
    from duort.models.lingbot.modeling import LingBotFastHead, LingBotSlowStage

    dev = "cuda:0"
    pi_cfg = Pi05Config(
        num_layers=2, vlm_width=256, vlm_mlp_dim=512, expert_width=256, expert_mlp_dim=512,
        num_heads=4, num_kv_heads=1, head_dim=64, vision_width=256, vision_mlp_dim=512,
        vision_layers=1, vision_heads=4, image_size=28, patch_size=14, num_cameras=1,
        prompt_len=8, chunk_size=6, action_dim=4, max_action_dim=16, num_inference_steps=2,
    )
    sm_cfg = SmolVLAConfig(
        num_layers=2, vlm_width=256, vlm_mlp_dim=512, expert_width=256, expert_mlp_dim=512,
        num_heads=4, num_kv_heads=1, head_dim=64, vision_width=256, vision_mlp_dim=512,
        vision_layers=1, vision_heads=4, image_size=56, patch_size=14, num_cameras=1,
        prompt_len=8, max_state_dim=8, chunk_size=6, action_dim=4, max_action_dim=16,
        num_inference_steps=2,
    )
    gr_cfg = GR00TConfig(
        backbone_type="eagle2", llm_layers=2, llm_width=256, llm_mlp_dim=512,
        llm_heads=4, llm_kv_heads=2, llm_head_dim=64, vision_width=256, vision_mlp_dim=512,
        vision_layers=1, vision_heads=4, image_size=56, patch_size=14, num_cameras=1,
        prompt_len=8, vl_sa_layers=1, vl_sa_heads=4, vl_sa_head_dim=64, vl_sa_mlp_dim=512,
        dit_layers=2, dit_heads=4, dit_head_dim=64, dit_output_dim=256, num_embodiments=2,
        embodiment_id=0, state_dim=8, action_dim=4, chunk_size=6, dit_action_horizon=8,
        num_inference_steps=2,
    )
    lb_cfg = LingBotConfig(
        num_layers=2, vlm_width=128, vlm_mlp_dim=256, expert_width=128, expert_mlp_dim=256,
        num_heads=4, num_kv_heads=2, head_dim=64, mrope_section=(16, 8, 8),
        action_heads=4, action_kv_heads=2, action_head_dim=64, vision_width=128,
        vision_mlp_dim=256, vision_layers=2, vision_heads=4, image_size=32, patch_size=16,
        num_vision_pos_embeds=16, deepstack_visual_indexes=(0,), num_cameras=1,
        prompt_len=8, use_depth_align=False, use_moe=True, num_experts=4, top_k=2,
        moe_intermediate_size=64, shared_intermediate_size=64, max_state_dim=8,
        chunk_size=6, action_dim=4, max_action_dim=16, num_inference_steps=2,
    )
    specs = [
        ("pi05", lambda: (Pi05SlowStage(pi_cfg, device=dev), Pi05FastHead(pi_cfg, device=dev))),
        ("smolvla", lambda: (SmolVLASlowStage(sm_cfg, device=dev), SmolVLAFastHead(sm_cfg, device=dev))),
        ("gr00t", lambda: (GR00TSlowStage(gr_cfg, device=dev), GR00TFastHead(gr_cfg, device=dev))),
        ("lingbot", lambda: (LingBotSlowStage(lb_cfg, device=dev), LingBotFastHead(lb_cfg, device=dev))),
    ]

    for name, factory in specs:
        slow, fast = factory()
        dep = DualSystemDeployment(
            channel=slow.channel,
            slow_replicas=[[slow]],
            fast_shards=[fast],
            action_dim=fast.action_dim,
            chunk_size=fast.chunk_size,
            slow_obs_shape=slow.obs_shape,
            fast_obs_shape=fast.obs_shape,
            fast_obs_is_noise=bool(fast.fast_obs_is_noise),
            rtc_conditioning_supported=True,
            step_dt_ms=20.0,
            max_q_len=fast.max_q_len,
            max_q_heads=fast.max_q_heads,
        )
        s_obs = torch.rand((2, *slow.obs_shape), dtype=torch.bfloat16, device=dev)
        f_obs = (
            None
            if fast.fast_obs_is_noise
            else torch.randn((2, *fast.obs_shape), dtype=torch.bfloat16, device=dev)
        )
        # Verify both pure inference Engine (with RTC inpainting enabled!) and RolloutEngine
        with Engine(
            deployment=dep,
            num_streams=2,
            slow_devices=0,
            fast_devices=0,
            compile_fast=False,
            rtc_inpaint=True,
        ) as eng:
            out = eng.infer_batch(s_obs, f_obs, wait_slow=True, cpu=False)
            assert out.shape == (2, 6, 4), f"{name} pure Engine failed: {out.shape}"

        slow2, fast2 = factory()
        dep2 = DualSystemDeployment(
            channel=slow2.channel,
            slow_replicas=[[slow2]],
            fast_shards=[fast2],
            action_dim=fast2.action_dim,
            chunk_size=fast2.chunk_size,
            slow_obs_shape=slow2.obs_shape,
            fast_obs_shape=fast2.obs_shape,
            fast_obs_is_noise=bool(fast2.fast_obs_is_noise),
            rtc_conditioning_supported=True,
            step_dt_ms=20.0,
            max_q_len=fast2.max_q_len,
            max_q_heads=fast2.max_q_heads,
        )
        rl_eng = RolloutEngine(
            deployment=dep2,
            num_streams=2,
            slow_devices=0,
            fast_devices=0,
            compile_fast=False,
            rtc_inpaint=False,
            record_pooled_hidden=True,
        )
        try:
            # Cold-start async push_slow + future-skewed t_obs_ns must settle cleanly in read_pooled_hidden
            now_ns = rl_eng.engine.scheduler.now_ns()
            rl_eng.engine.push_slow(s_obs[0], stream_id=0, t_obs_ns=now_ns)
            rl_eng.engine.push_slow(s_obs[1], stream_id=1, t_obs_ns=now_ns + 1_000_000_000)
            pooled_cold = rl_eng.read_pooled_hidden([0, 1])
            assert pooled_cold.shape[0] == 2 and torch.isfinite(pooled_cold).all()

            tr = rl_eng.rollout_batch(s_obs, f_obs, wait_slow=True)
            assert tr.actions.shape == (2, 6, 4), f"{name} RolloutEngine failed: {tr.actions.shape}"
            pooled = rl_eng.read_pooled_hidden([0, 1])
            assert pooled.shape[0] == 2 and torch.isfinite(pooled).all()
        finally:
            rl_eng.stop()


def test_smolvla_image_special_tokens_and_pi05_lerobot_state_dim() -> None:
    smol_no_special = SmolVLAConfig.from_dict({"add_image_special_tokens": False, "num_steps": 5})
    assert smol_no_special.add_image_special_tokens is False
    assert smol_no_special.camera_prefix_tokens == smol_no_special.tokens_per_camera

    smol_with_special = SmolVLAConfig.from_dict({"add_image_special_tokens": True, "num_steps": 5})
    assert smol_with_special.add_image_special_tokens is True
    assert smol_with_special.camera_prefix_tokens == smol_with_special.tokens_per_camera + 3

    slow_no = SmolVLASlowStage(
        SmolVLAConfig(
            num_layers=1,
            vlm_width=128,
            vlm_mlp_dim=256,
            num_heads=2,
            num_kv_heads=1,
            head_dim=64,
            vision_width=64,
            vision_mlp_dim=128,
            vision_layers=1,
            vision_heads=2,
            image_size=32,
            patch_size=16,
            scale_factor=2,
            num_cameras=2,
            prompt_len=8,
            max_state_dim=6,
            add_image_special_tokens=False,
        ),
        device="cpu",
    )
    slow_yes = SmolVLASlowStage(
        SmolVLAConfig(
            num_layers=1,
            vlm_width=128,
            vlm_mlp_dim=256,
            num_heads=2,
            num_kv_heads=1,
            head_dim=64,
            vision_width=64,
            vision_mlp_dim=128,
            vision_layers=1,
            vision_heads=2,
            image_size=32,
            patch_size=16,
            scale_factor=2,
            num_cameras=2,
            prompt_len=8,
            max_state_dim=6,
            add_image_special_tokens=True,
        ),
        device="cpu",
    )
    dummy_obs = torch.zeros((1, 2, 3, 32, 32), dtype=torch.bfloat16)
    assert slow_no.encode_prefix(dummy_obs).shape == (1, 2 * 1 + 8 + 1, 128)
    assert slow_yes.encode_prefix(dummy_obs).shape == (1, 2 * 4 + 8 + 1, 128)

    pi_lr = Pi05Config.from_dict(
        {
            "max_state_dim": 32,
            "input_features": {"observation.state": {"type": "STATE", "shape": [8]}},
        }
    )
    assert pi_lr.max_state_dim == 8
    pi_openpi = Pi05Config.from_dict({"max_state_dim": 32})
    assert pi_openpi.max_state_dim == 32
