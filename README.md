# Faster-ForgeWM-DMD

Accelerated **ForgeWM Stage-3 4-Step DMD Distillation** (`configs/stage3_dmd.yaml`: `CausalWanModel` generator + bidirectional `WanModel` `real_score` & `fake_score` with 15-block `ActionModule`, FSDP, 5:1 critic/generator cadence, 4-step Self-Forcing KV-cache rollout on 81-frame 352×640 video latents), optimized with [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) against a frozen 4-gate judge.

- **Upstream baseline**: [`asdfo123/ForgeWM`](https://github.com/asdfo123/ForgeWM) @ [`a922c6b`](https://github.com/asdfo123/ForgeWM/commit/a922c6b42d2e1dcfdc367a27a07c0148cb8ed6d8) (`configs/stage3_dmd.yaml`)
- **Judged candidate commit**: `89fed4c986accb8150bbe237bc4784b7f9ca0676`
- **Official A-B-A speedup (4× NVIDIA H20, 96 GB)**: **`2.06×`** (`16.7171 → 8.1025 s/iter`, exact **`2.0632×`**, `ref_a = 16.7522 s`, `ref_b = 16.6819 s`, spread `0.42%`, exact `exit_flags` stream match)
- **4× NVIDIA H20 E2E validation (25 steps = 5 full DMD cycles + checkpoint save/reload)**: **`2.06×`** steady-state step time (`17.9657 → 8.7406 s/iter`, exact `2.0554×`), **`1.52×`** total wall-clock incl. full FSDP save (`638.92 → 419.71 s`), `generator_loss` Pearson `r = 0.999058`, `dmdtrain_gradient_norm` `r = 0.998863`, `critic_loss` `r = 0.994867`, `1,114/1,114` tensors strictly reloaded (`rel L2 = 0.000133` / `0.0133%`)
- **Correctness**: **PASS (`Tier N1`)** on all 4 frozen gates — Gate 0 AST/config intact, Gate 2 `0` exact failures / `0` dtype changes across `35,834` recorded tensors (`generator` + `fake_score`), Gate 3 20-step paired deterministic trajectory (4 full 5:1 DMD cycles) `verdict = equivalent` with all 9 endpoints within `0.01σ–1.11σ` vs `±3.0σ` bound. With all `FORGEWM_DMD_OPT_*` switches unset, the candidate is **100% bitwise identical (`Tier N0`, `35,834/35,834`)** to upstream.

---

## Verified Summary

| Metric | Upstream (`a922c6b`) | Faster-ForgeWM-DMD (`89fed4c`) | Delta / Ratio |
|---|---:|---:|---:|
| Steady-state step time (4× H20, official A-B-A) | `16.7171 s/iter` | **`8.1025 s/iter`** | **`2.0632×`** (`-51.5%`) |
| Peak GPU memory alloc / reserved (4× H20) | `59.53 / 69.07 GiB` | `69.74 / 93.73 GiB` | Fits 96 GB H20 |
| Steady-state step time (4× H20 E2E, 25 steps) | `17.9657 s/iter` | **`8.7406 s/iter`** | **`2.0554×`** (`-51.3%`) |
| Total 25-step wall-clock incl. FSDP save (4× H20) | `638.92 s` | **`419.71 s`** | **`1.5223×`** (`-34.3%`) |
| Frozen Gate 3 trajectory (20 steps, 9 endpoints) | Reference (`±3.0σ`) | **`0.005σ – 1.113σ`** | **PASS (`N1`, `equivalent`)** |
| Default-off parity (`FORGEWM_DMD_OPT_*` unset) | Reference | **`35,834 / 35,834`** | **PASS (`N0`, bitwise)** |

**Frozen judge & audit records**:
- `evaluator_sha256`: `72d1a62febb755d8ba531434220ef59e95a3617c8fbe8666c3d112bf4ac3e2b9` ([`judge.sha256`](judge.sha256), [`task/formulation.json`](task/formulation.json))
- `source_digest`: `534d1a9a6e4931152b8d9d38a50c2d7d284d385160cace46845b207b0e0341a5` (judged commit `89fed4c986accb8150bbe237bc4784b7f9ca0676`)
- Official final A-B-A check: [`results/final_official/check.json`](results/final_official/check.json) & [`results/final_official/trajectory/traj_report.json`](results/final_official/trajectory/traj_report.json)
- Detailed measurement & calibration report: [`docs/measurement.md`](docs/measurement.md)
- 4× H20 E2E validation report: [`docs/e2e_validation.md`](docs/e2e_validation.md)
- Full 9-round engineering log: [`WORK_LOG.md`](WORK_LOG.md)

---

## Optimization Progression (9 Rounds)

All screening timings below compare against the frozen 3-run reference baseline (`16.7060 s/iter`, `task/timing_ref.json`); the official final A-B-A check (`results/final_official/check.json`) brackets candidate timing between two live reference runs (`ref_a = 16.7522 s`, `ref_b = 16.6819 s`, mean `16.7171 s/iter`, spread `0.42%`).

| Round | Commit | Key Optimization | `s/iter` | Speedup | Peak Alloc / Res (GiB) | Status |
|---|---|---|---:|---:|---:|---|
| Baseline | `a922c6b` | Frozen upstream reference (`task/timing_ref.json`) | `16.7060` | `1.000×` | `59.54 / 69.07` | Ref (`N0`) |
| Round 1 | `00e1b83` | Exact causal steady-state VAE zero-padding cache + CLIP GPU cache | `15.2148` | `1.098×` | `59.80 / 69.27` | Full Check PASS (`N0`) |
| Round 2 | `25b8653` | Sub-block + partial gradient checkpointing on `fake_score` | `14.1247` | `1.183×` | `76.73 / 93.73` | Full Check PASS (`N0`) |
| Round 3 | `bee4dec` | FSDP multi-forward hold + frozen `real_score` BF16 + host KV indices + CrossAttn cache fix | `13.2727` | `1.259×` | `68.44 / 89.25` | Full Check PASS (`N0`) |
| Round 4 | `f2c8fff` | SM90 FlashAttention-3 enabled on H20 + direct `flash_attn_func` fast path | `11.4793` | `1.455×` | `68.44 / 89.24` | Full Check PASS (`N1`, max `0.33σ`) |
| Round 5 | `43f499c` | Dense keyboard attention + deterministic Triton `tiny_seq_attn` for mouse (`24.3×` faster on 3×6) | `10.1364` | `1.648×` | `68.44 / 92.90` | Full Check PASS (`N1`, max `0.48σ`) |
| Round 6 | `86203a2` | Fused deterministic Triton QK-norm+RoPE, ActionModule ops, RMSNorm, AdaLN, gated residual | `8.4113` | `1.986×` | `57.01 / 79.94` | Full Check PASS (`N1`, max `0.72σ`) |
| Round 7 | `0091fa9` | ZeRO-2 `SHARD_GRAD_OP` for trainables + `forward_prefetch` + fused `AdamW` + DataLoader `pin_memory` | `8.3368` | `2.004×` | `69.73 / 89.18` | Screened (`time` ok) |
| Round 8 | `e5b721f` | Exact cone-of-influence `channels_last_3d` Triton `WanVAE` encode/decode + Action `addmm` residual | `8.1301` | `2.055×` | `69.74 / 93.72` | Full Check PASS (`N1`, max `0.56σ`) |
| Round 9 | `89fed4c` | Zero-copy strided AdaLN/gate views + direct-to-`kv_cache` K/V writes under `no_grad` | `8.0943` | `2.064×` | `69.74 / 93.71` | Full Check PASS (`N1`, max `0.93σ`) |
| **Final A-B-A** | **`89fed4c`** | **All switches (`configs/faster_forgewm_dmd_switches.json`), live A-B-A vs `16.7171 s/iter`** | **`8.1025`** | **`2.063×`** | **`69.74 / 93.73`** | **Official 4-Gate PASS (`N1`)** |

Post-R08 Nsight Systems profiling (`kernel_util.py`) confirmed **94.0% GPU busy** (`0.0%` tail, `1.8%` short), NCCL AllGathers reduced by **-93.4%** (`3,083 → 202`), and all top 13 kernels compute-bound in SM90 FA3 and SM90 cuBLAS WGMMA GEMMs at `1.00` SM coverage.

---

## Optimization Switches

All optimizations are strictly opt-in via environment variables (listed in [`configs/faster_forgewm_dmd_switches.json`](configs/faster_forgewm_dmd_switches.json)). Leaving all variables unset reverts bit-for-bit to upstream behavior (`Tier N0`, verified in [`results/default_off_check.json`](results/default_off_check.json)).

| Environment Variable | Value | Role |
|---|---:|---|
| `FORGEWM_DMD_OPT_VAE_FAST` | `1` | Exact causal steady-state zero-padded VAE encode prefix cache + CLIP device cache (`wan/modules/vae.py`) |
| `FORGEWM_DMD_OPT_VAE_CONE` | `1` | Exact cone-of-influence `channels_last_3d` Triton `WanVAE` encode/decode (`wan/modules/vae.py`) |
| `FORGEWM_DMD_OPT_GRAD_CKPT` / `FAKE_FULL_SAVE_BLOCKS` | `1` / `14` | Sub-block + partial gradient checkpointing on `fake_score` (`wan/modules/model.py`) |
| `FORGEWM_DMD_OPT_REAL_BF16` | `1` | Frozen `real_score` BF16 pre-cast eliminating 41.5k per-step fp32→bf16 casts |
| `FORGEWM_DMD_OPT_FSDP_HOLD` | `1` | Keep FSDP flat params unsharded across 24-pass Self-Forcing rollouts & CFG (`utils/fsdp_hold.py`) |
| `FORGEWM_DMD_OPT_SHARD_GRAD_OP` | `1` | ZeRO-2 (`SHARD_GRAD_OP`) sharding for trainable `generator` and `fake_score` |
| `FORGEWM_DMD_OPT_FSDP_PREFETCH` | `1` | Enable FSDP `forward_prefetch=True` |
| `FORGEWM_DMD_OPT_NO_SYNC` | `1` | Host KV cache indices eliminating ~15,660 GPU `.item()` syncs + upstream FSDP `crossattn_cache` persistence fix |
| `FORGEWM_DMD_OPT_FA3_H20` | `1` | Enable SM90 FlashAttention-3 on NVIDIA H20 + direct `flash_attn_func` fast path (`wan/modules/attention.py`) |
| `FORGEWM_DMD_OPT_ACTION_ATTN` | `1` | Dense keyboard attention reshape + deterministic Triton `tiny_seq_attn` for mouse (`wan/modules/action_attn_triton.py`) |
| `FORGEWM_DMD_OPT_FUSED_OPS` | `1` | Fused deterministic Triton FP32 3D/1D RoPE, QK-RMSNorm, ActionModule ops, AdaLN, and gated residual (`wan/modules/fused_ops_triton.py`) |
| `FORGEWM_DMD_OPT_ADDMM_RES` | `1` | `torch.addmm` residual fusion in `ActionModule` |
| `FORGEWM_DMD_OPT_ZERO_COPY` | `1` | Zero-copy strided AdaLN/gate views + direct-to-`kv_cache` K/V writes under `no_grad` |
| `FORGEWM_DMD_OPT_FUSED_OPTIM` | `1` | PyTorch fused `AdamW(fused=True)` + DataLoader `pin_memory` / `persistent_workers` |
| `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | Reduces CUDA allocator fragmentation |

---

## How to Reproduce

### 1. Prerequisites & Assets

Follow upstream [ForgeWM](https://github.com/asdfo123/ForgeWM) to install dependencies (PyTorch 2.9+, CUDA 12.x, Triton 3.4+, FlashAttention-3 SM90 `flash_attn_interface` on Hopper GPUs) and download the public `Matrix-Game-2.0` base weights, `ForgeWM/ForgeWM` (`stage0/model.pt`, `stage2/model.pt`), and `ForgeWM/ForgeWM-data` 360p Action LMDB dataset:

```bash
export FORGE_ASSETS=/path/to/models                  # contains Matrix-Game-2.0/
export FORGE_STAGE0_CKPT=/path/to/ckpts/stage0/model.pt
export FORGE_STAGE2_CKPT=/path/to/ckpts/stage2/model.pt
export FORGE_DATA=/path/to/action_lmdb               # contains shard00..shard09/
```

### 2. Run Optimized Stage-3 DMD Training Directly

```bash
# Baseline (all FORGEWM_DMD_OPT_* unset)
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage3_dmd.yaml \
  --logdir outputs/ref --no_visualize --disable-wandb

# Optimized (export switches from configs/faster_forgewm_dmd_switches.json)
eval "$(python3 -c 'import json; d=json.load(open("configs/faster_forgewm_dmd_switches.json"))["environment"]; print("\n".join(f"export {k}={v}" for k,v in d.items()))')"
torchrun --nproc-per-node=4 train.py \
  --config_path configs/stage3_dmd.yaml \
  --logdir outputs/opt --no_visualize --disable-wandb
```

### 3. Run the Frozen 4-Gate Judge

```bash
# Verify frozen judge manifest integrity (CPU only)
sha256sum -c judge.sha256

# Run timing-only or full check on the judged commit (4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 bench/bench.py check \
  --tree . --out runs/repro_check --config configs/faster_forgewm_dmd_switches.json
```

### 4. Automated Case Verification (CPU Only)

Verify all committed evidence with ResearchBoost-Agent's `scripts/verify_case.py`:

```bash
python3 scripts/verify_case.py \
  --repo https://github.com/asdfo123/Faster-ForgeWM-DMD \
  --commit 89fed4c986accb8150bbe237bc4784b7f9ca0676 \
  --issue-body ISSUE_BODY.md
```

---

## Repository Layout

- `wan/modules/`, `trainer/`, `utils/`, `pipeline/`, `model/`: Optimized ForgeWM Stage-3 DMD source tree (judged commit `89fed4c986accb8150bbe237bc4784b7f9ca0676` is preserved verbatim in git history as parent of the documentation/evidence commit).
- `configs/faster_forgewm_dmd_switches.json`: Exact switch configuration used for the official `check --final` and 4× H20 E2E runs.
- `judge.sha256`, `numerics/`, `bench/`, `task/`: Frozen 4-gate judge, manifest (24 files), formulation hashes, timing reference, and leave-one-out calibration report.
- `results/final_official/`: Official A-B-A `check.json`, Gate 3 trajectory recordings, and `traj_report.json`.
- `results/calibration/`: Legitimate variant (`traj_var_fused_adam`) and negative control (`traj_ctrl_lr110`, `traj_ctrl_no_cfg`) trajectory recordings.
- `results/default_off_check.json`: Default-off `Tier N0` bitwise verification record.
- `results/e2e_4xh20/summary.json`: 4× H20 25-step end-to-end validation metrics.
- `docs/measurement.md`, `docs/e2e_validation.md`, `WORK_LOG.md`, `ISSUE_BODY.md`: Full audit documentation and RBA case submission body.
