### Upstream repository

https://github.com/asdfo123/ForgeWM @ a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8

### Domain

Video Generation

### Other domain

_No response_

### Workload

ForgeWM Stage-3 4-step DMD distillation (CausalWanModel + bidirectional real/fake score WanModels + 15-block ActionModule, FSDP, 5:1 cadence, 81-frame 352×640)

### Optimized repository

https://github.com/asdfo123/Faster-ForgeWM-DMD

### Judged commit

89fed4c986accb8150bbe237bc4784b7f9ca0676

### Speedup

16.7171 → 8.1025 s/iter (2.06×, exact 2.0632×), steady-state iteration time on 4 × NVIDIA H20 (official A-B-A `check --final`: `ref_a = 16.7522 s`, `cand = 8.1025 s`, `ref_b = 16.6819 s`, `ref_spread = 0.42%`, exact `exit_flags` stochastic rollout stream match across all 25 warmup + timed steps).

- `evaluator_sha256`: `72d1a62febb755d8ba531434220ef59e95a3617c8fbe8666c3d112bf4ac3e2b9`
- `source_digest`: `534d1a9a6e4931152b8d9d38a50c2d7d284d385160cace46845b207b0e0341a5`

### Hardware

4 × NVIDIA H20 (Hopper SM90, 96 GB HBM3, NV18 NVLink) for both the official frozen 4-gate A-B-A judge and the 25-step end-to-end validation. PyTorch 2.9.1, CUDA 12.9, Triton 3.4.0, FlashAttention-3 (`flash_attn_interface`).

### End-to-end validation

- **Frozen 4-gate judge (`results/final_official/check.json`)**: **PASS (Tier N1)**. Gate 0 AST/config integrity PASS (`48/48` frozen inputs matched); Gate 2 `35,834` tensors checked across `generator` and `fake_score` (`0` errors, `0` exact failures, `0` dtype changes); Gate 3 (20-step paired deterministic trajectory = 4 full 5:1 DMD cycles on seed `1001`, `k = 3.0` vs 6-seed frozen reference `bench/traj/frozen.json`) `verdict = equivalent` with all 9 endpoints within `0.005σ–1.113σ` (`generator_loss = +0.005σ`, `dmdtrain_gradient_norm = -0.014σ`, `gen_param_disp_l2 = +0.023σ`, `critic_param_disp_step0 = -0.037σ`, `critic_loss = +0.116σ`, `critic_param_disp_l2 = +0.163σ`, `gen_param_disp_step0 = -0.212σ`, `generator_grad_norm = -0.308σ`, `critic_grad_norm = -1.113σ`).
- **Trajectory calibration (`task/traj_loo.json`)**: 6-seed leave-one-out (`k = 3.0`) passed with `0/7` rejections on legitimate `AdamW(fused=True)` variant (`0.38σ–0.53σ`) and `0/14` passes across two negative controls (`+10%` LR `4.40σ–7.14σ`, disabled `real_score` CFG `37.31σ–63.22σ`).
- **Default-off parity (`results/default_off_check.json`)**: All `FORGEWM_DMD_OPT_*` unset passes as **Tier N0** (`35,834 / 35,834` bitwise identical).
- **4 × H20 25-step E2E training (`results/e2e_4xh20/summary.json`, `docs/e2e_validation.md`)**: Steady-state step time `17.9657 → 8.7406 s/iter` (**2.06×**, exact `2.0554×`), total 25-step wall-clock including full FSDP checkpoint save `638.92 → 419.71 s` (**1.52×**). Curve parity: `generator_loss` Pearson `r = 0.999058` (`mean |Δ| = 0.01246`), `dmdtrain_gradient_norm` `r = 0.998863`, `critic_loss` `r = 0.994867` (`mean |Δ| = 0.002672`), `critic_grad_norm` `r = 0.989125`. Step-25 checkpoint strictly reloads (`strict=True`) into unmodified upstream `CausalWanModel` (`1,114 / 1,114` tensors matched, `0` non-finite values, `rel L2 = 0.000133` / `0.0133%`, global update cosine `0.5907`).

### Agent and model

Antigravity + Gemini (ResearchBoost-Agent 9-round frozen-judge campaign, completely isolated from upstream Stage-1 case)

### How to reproduce

```bash
# 1. Verify frozen judge manifest (CPU only)
sha256sum -c judge.sha256

# 2. Export Matrix-Game-2.0 weights, public Stage-0/Stage-2 checkpoints, and Action LMDB path
export FORGE_ASSETS=/path/to/models
export FORGE_STAGE0_CKPT=/path/to/ckpts/stage0/model.pt
export FORGE_STAGE2_CKPT=/path/to/ckpts/stage2/model.pt
export FORGE_DATA=/path/to/action_lmdb

# 3. Baseline training (all FORGEWM_DMD_OPT_* unset)
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage3_dmd.yaml \
  --logdir outputs/ref --no_visualize --disable-wandb

# 4. Optimized training (switches from configs/faster_forgewm_dmd_switches.json)
eval "$(python3 -c 'import json; d=json.load(open("configs/faster_forgewm_dmd_switches.json"))["environment"]; print("\n".join(f"export {k}={v}" for k,v in d.items()))')"
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage3_dmd.yaml \
  --logdir outputs/opt --no_visualize --disable-wandb

# 5. Frozen 4-GPU judge check
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 bench/bench.py check \
  --tree . --out runs/repro_check --config configs/faster_forgewm_dmd_switches.json
```

### Checklist

- [x] I ran the optimization with ResearchBoost-Agent (the Quick start or a task in this repository).
- [x] The judge was frozen before optimization started, and its hash did not change.
- [x] The optimized repository is public and reproduces the numbers above.
- [x] I agree to have this result listed in the README, linking to my repository.

### ResearchBoost-Bench

- [x] Consider this case for ResearchBoost-Bench.
