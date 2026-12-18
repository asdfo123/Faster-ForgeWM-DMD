# Measurement & Verification Methodology

This document records the frozen judge specification, trajectory calibration, and official A-B-A verification evidence for **Faster-ForgeWM-DMD** (`89fed4c986accb8150bbe237bc4784b7f9ca0676`).

---

## 1. Frozen Task & Environment Specification

- **Task**: ForgeWM Stage-3 4-Step DMD Distillation (`configs/stage3_dmd.yaml`, `ScoreDistillationTrainer`, `distribution_loss=dmd`, `dfake_gen_update_ratio=5`, `denoising_step_list=[1000, 750, 500, 250]`, `guidance_scale=3.0`, `local_attn_size=6`, `num_training_frames=22`, `batch_size=1`/GPU across `world_size=4`).
- **Models**:
  - Trainable `generator` (`CausalWanModel`, 30 layers, `ActionModule` on blocks `0..14`), initialized from public `ForgeWM/ForgeWM` `stage2/model.pt` (`sha256: bd6ea32c0bd8...`), FSDP + BF16 compute + FP32 master/AdamW (`lr=2e-6`, `betas=(0.0, 0.999)`).
  - Trainable `fake_score` critic (`WanModel`, bidirectional, 30 layers, `ActionModule` on blocks `0..14`), initialized from public `ForgeWM/ForgeWM` `stage0/model.pt` (`sha256: c6c825504a1e...`), FSDP + BF16 compute + FP32 master/AdamW (`lr_critic=4e-7`, `betas=(0.0, 0.999)`).
  - Frozen `real_score` teacher (`WanModel`, bidirectional, initialized from `stage0/model.pt`), frozen Wan2.1 3D VAE and CLIP visual encoder (`Matrix-Game-2.0`).
- **Upstream reference commit**: `a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8` (`asdfo123/ForgeWM`)
- **Judged candidate commit**: `89fed4c986accb8150bbe237bc4784b7f9ca0676`
- **Hardware**: 4 × NVIDIA H20 (Hopper SM90, 96 GB HBM3, NV18 all-to-all NVLink); PyTorch `2.9.1`, CUDA `12.9`, Triton `3.4.0`, FlashAttention-3 (`flash_attn_interface`).
- **Frozen judge manifest**: [`judge.sha256`](../judge.sha256) (24 files across `numerics/` and `bench/`).
- **`evaluator_sha256`**: `72d1a62febb755d8ba531434220ef59e95a3617c8fbe8666c3d112bf4ac3e2b9` (matches [`task/formulation.json`](../task/formulation.json) and [`results/final_official/check.json`](../results/final_official/check.json)).
- **`source_digest`**: `534d1a9a6e4931152b8d9d38a50c2d7d284d385160cace46845b207b0e0341a5` (reproduced directly from git tree `89fed4c986accb8150bbe237bc4784b7f9ca0676`).

---

## 2. Four-Gate Frozen Judge

1. **Gate 0 (Structure)**: Verifies AST equality of `train.py` and `trainer/distillation.py:Trainer.train()` outer loop, plus byte identity of `configs/stage3_dmd.yaml` and `configs/default.yaml`.
2. **Gate 1 (Timing & Rollout Work Parity)**: Hooks `critic_optimizer.step()` (executes once at the end of every Stage-3 DMD iteration) over `warmup = 5` (1 full 5:1 cycle) followed by `2 × 10` timed iterations (`4` full 5:1 DMD cycles = 4 generator+critic + 16 critic-only steps). Also wraps `SelfForcingTrainingPipeline.generate_and_sync_list` to verify the exact `exit_flags` stochastic rollout stream digest (`f76c7d2b454993a83ae1c44e`) matches the reference identically across all 25 steps.
3. **Gate 2 (2-Step Deterministic Invariants & Tensor Comparison)**: Runs 2 deterministic steps (`step 0`: generator+critic, `step 1`: critic-only) via `numerics.record` (`sketch_dim=4096`), comparing exact invariants (step counter, batch SHA-256 digests, `generator_loss` & `critic_loss` call counts, `exit_flags`, RNG fingerprints, optimizer step counts, tensor shapes/dtypes, finiteness, cross-rank pattern) and all `35,834` tensors across `generator` and `fake_score`.
4. **Gate 3 (20-Step Paired 3-Sigma Statistical Trajectory, `N1`)**: Runs a 20-step (4 full 5:1 DMD cycles) paired deterministic trajectory on frozen seed `1001` against 6-seed frozen reference `bench/traj/frozen.json` (`seeds = [1001..1006]`, `sigma_k = 3.0`) across 9 endpoints covering both generator and critic.

---

## 3. Trajectory Leave-One-Out Calibration (`task/traj_loo.json`)

| Arm | Type | LOO Judgments (`k = 3.0`) | Worst Endpoint (Frozen) | Range Across 7 Folds | Verdict |
|---|---|---|---:|---:|---|
| `traj_var_fused_adam` (`AdamW(fused=True)`) | Legitimate variant | **`0 / 7` rejected** | `generator_grad_norm`: `0.41σ` | `0.38σ – 0.53σ` | **PASS** |
| `traj_ctrl_lr110` (`lr × 1.10`, `lr_critic × 1.10`) | Negative control | **`0 / 7` passed** | `critic_param_disp_step0`: `4.92σ` | `4.40σ – 7.14σ` | **REJECTED (expected)** |
| `traj_ctrl_no_cfg` (`real_guidance_scale = 0.0`) | Negative control | **`0 / 7` passed** | `gen_param_disp_step0`: `41.05σ` | `37.31σ – 63.22σ` | **REJECTED (expected)** |

---

## 4. Official A-B-A Timing Results (`results/final_official/check.json`)

| Arm | Window 0 (10 iters) | Window 1 (10 iters) | Window Ratio | `s/iter` | Startup to 1st Iter | Peak Alloc / Res | `exit_flags_digest` |
|---|---:|---:|---:|---:|---:|---:|---|
| `ref_a` (upstream `a922c6b`) | `172.395 s` | `162.650 s` | `1.0599` | `16.7522 s` | `188.2 s` | `59.53 / 68.92 GiB` | `f76c7d2b454993a83ae1c44e` |
| **`cand` (`89fed4c` + switches)** | **`83.642 s`** | **`78.407 s`** | **`1.0668`** | **`8.1025 s`** | **`180.0 s`** | **`69.74 / 93.73 GiB`** | **`f76c7d2b454993a83ae1c44e`** |
| `ref_b` (upstream `a922c6b`) | `171.899 s` | `161.739 s` | `1.0628` | `16.6819 s` | `185.3 s` | `59.53 / 69.07 GiB` | `f76c7d2b454993a83ae1c44e` |

- **Reference mean**: `16.7171 s/iter` (`ref_spread = 0.42%`, well within `5.0%` `pair_band`; frozen 3-run baseline in [`task/timing_ref.json`](../task/timing_ref.json) was `16.7060 s/iter`, spread `0.83%`).
- **Official A-B-A speedup**: **`2.063197×`** (`2.06×`, bar `1.02×`). Note that `~1.16×` of this H20 gain (`13.2727 → 11.4793 s/iter` in Round 4) comes from fixing upstream's narrow Hopper device-name check (`wan/modules/attention.py:13`) to enable SM90 FA3 on H20 plus direct `flash_attn_func` dispatch.
- **Gate 2 (2-step tensor comparison)**: With all switches enabled, Gate 2 reported `status = INCORRECT` (`checked = 35,834`, `bitwise_identical = 18,130`, `violations = 17,704` over threshold, `errors = 0`, `exact_failures = 0`, `dtype_changes = 0`, `precision_mode_changes = 0`), so correctness is adjudicated by Gate 3 (**Tier N1**). With all `FORGEWM_DMD_OPT_*` switches unset (`results/default_off_check.json`), Gate 2 passed as **`Tier N0`** (`35,834 / 35,834` bitwise identical).
- **EMA scope**: `configs/stage3_dmd.yaml` sets `ema_start_step: 200`, so EMA updates were not exercised during the 20-step Gate 3 trajectory, 25-step timing run, or 25-step E2E run.

---

## 5. Official Gate 3 Trajectory Endpoints (`results/final_official/trajectory/traj_report.json`)

All 9 endpoints on seed `1001` (`verdict = equivalent`, bound `±3.0σ`):

| Endpoint | Window (steps) | Diff (`cand − ref`) | Frozen `σ` | Standardized (`z`) | Status |
|---|---|---:|---:|---:|---|
| `gen_param_disp_step0` | `[0, 1]` | `-3.854e-4` | `1.822e-3` | `-0.212σ` | `within` |
| `critic_param_disp_step0` | `[0, 1]` | `-1.134e-5` | `3.054e-4` | `-0.037σ` | `within` |
| `generator_loss` | `[10, 20]` | `+3.552e-4` | `6.779e-2` | `+0.005σ` | `within` |
| `generator_grad_norm` | `[10, 20]` | `-2.556e-1` | `8.293e-1` | `-0.308σ` | `within` |
| `dmdtrain_gradient_norm` | `[10, 20]` | `-4.211e-4` | `3.084e-2` | `-0.014σ` | `within` |
| `critic_loss` | `[10, 20]` | `+9.034e-4` | `7.801e-3` | `+0.116σ` | `within` |
| `critic_grad_norm` | `[10, 20]` | `-1.720e-1` | `1.545e-1` | `-1.113σ` | `within` |
| `gen_param_disp_l2` | `[15, 20]` | `+7.738e-4` | `3.429e-2` | `+0.023σ` | `within` |
| `critic_param_disp_l2` | `[15, 20]` | `+7.441e-4` | `4.571e-3` | `+0.163σ` | `within` |
