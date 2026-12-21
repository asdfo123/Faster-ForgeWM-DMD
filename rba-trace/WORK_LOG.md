# ForgeWM Stage-3 4-Step DMD Optimization Work Log

## Hardware & Environment Summary
- Hardware: 4x NVIDIA H20 (SM 9.0 Hopper, 78 SMs, 95.0 GiB HBM3 per GPU)
- Software: PyTorch 2.9.1, CUDA 12.9, Triton 3.4.0, `flash_attn` 2.8.1, `flash_attn_interface` (FA3 SM90 available)
- Workload: `configs/stage3_dmd.yaml` (`world_size=4`, per-GPU `batch_size=1`, `dfake_gen_update_ratio=5`, 4-step causal Self-Forcing DMD, `num_training_frames=22`, `num_frame_per_block=3`, `local_attn_size=6`, 360p latent `[1, 21, 16, 44, 80]`)
- Frozen baseline (`task/timing_ref.json`): **16.7060 s/iter** (spread `0.83%`, window ratio `1.0643`, `exit_flags_digest=f76c7d2b454993a83ae1c44e`, peak allocated `59.54 GiB`, peak reserved `69.07 GiB`)
- Model parameter layout (`fsdp_wrap`, `min_num_params=5e7`):
  - `generator` (`CausalWanModel`): 1,619.25M params; blocks `0..14` have ActionModule (60.12M each -> 15 FSDP units), blocks `15..29` have no ActionModule (46.44M each -> grouped under `blocks` + root = 17 FSDP units total).
  - `fake_score` / `real_score` (`WanModel`): 1,824.41M params; all 30 blocks have ActionModule (60.12M each -> 30+ FSDP units).

---

## Round 0: Baseline Profiling (`runs/r00/profile`)

Command: `bench/bench.py profile --tree targets/forgewm/candidate --out runs/r00/profile --iters 5` (one full 5:1 DMD cycle: 1 generator+critic step + 4 critic-only steps, warmup=5).

- Profiled window: `90.334 s` (`18.0668 s/iter`), `total_cuda_ms = 87,480.59 ms` (96.8% GPU-busy), `rollouts_seen = 12`, `peak_memory_allocated = 59.52 GiB`, `peak_memory_reserved = 68.58 GiB`.

### Kernel Category Breakdown (5-step DMD cycle)
| Category | CUDA Time (ms) | Share (%) | Primary Cause |
|---|---:|---:|---|
| `attention` | 38,805.29 | 44.36% | FA2 (`D=128` fwd 20,018 ms + bwd 11,031 ms), ActionModule causal FA3 (`D=64` 5,843 ms for tiny `Lq=3, Lk<=6`), ActionModule bidir FA2 (`D=64` 1,286 ms) |
| `gemm` | 27,718.36 | 31.69% | Linear GEMMs (~21.5 s) + cuDNN 3D Conv implicit GEMMs in WanVAE (`~6.2 s`: `sm90_xmma_fprop` 3,700 ms + `sm80_xmma_fprop` 2,495 ms) |
| `elementwise` | 8,313.94 | 9.50% | Unfused AdaLN/residual (`add` 44k calls 2,047 ms, `bf16 mul` 64k calls 1,806 ms, `fp32 mul` 51k calls 1,169 ms, `complex128` RoPE 12k calls 541 ms) |
| `memory_copy` | 6,678.11 | 7.63% | `direct_copy` 115k calls (~3,948 ms), `Memcpy DtoD` 50k calls (890 ms, incl. ActionModule `.repeat(880)` & KV slices), `fp32->bf16` casts 41.5k calls (474 ms) |
| `comm_nccl` | 3,780.05 | 4.32% | 3,083 `AllGather_RING_LL` calls (3,253 ms) across ~174 generator rollout forwards + `fake_score`/`real_score` |
| `other` | 888.80 | 1.02% | Misc small kernels |
| `conv` | 651.78 | 0.75% | `nchwToNhwcKernel` 7,604 calls (414 ms) in WanVAE NCDHW->NDHWC conversions |
| `norm` | 567.62 | 0.65% | `vectorized_layer_norm_kernel` 20.4k calls (421 ms) |
| `optimizer` | 76.65 | 0.09% | Non-fused AdamW |

### Diagnostic Microbenchmarks & Hotspot Classification
1. **Hotspot 1 — Missed FA3 Fast Path on H20 (`attention`: 31.05 s / 35.5%, Kind 1: Missed existing fast path)**
   - `wan/modules/attention.py` checks `"h100" in device_name or "hopper" in device_name`, which evaluates to `False` on `NVIDIA H20` (SM90 Hopper), falling back to FA2 even though `flash_attn_interface` (FA3) is installed and works deterministically (`deterministic=True` has ~0% overhead).
   - Measured on H20: `bidir_self_19360` fwd+bwd `91.74 ms -> 58.82 ms` (1.56x); `causal_self_2640x9360` fwd `2.164 -> 1.381 ms` (1.57x), fwd+bwd `6.773 -> 4.306 ms` (1.57x).
   - Also allocates/cumsums `cu_seqlens` on every call when `q_lens is None and k_lens is None`.
   - Estimated savings: ~11.5 s / 5-step cycle.
2. **Hotspot 2 — Step 2.6 `WanVAE.encode_to_latent` on 85-frame zero-padded input (`gemm`/`conv`: ~10.24 s / 11.7%, Kind 3: Redundant computation)**
   - Measured per call: `VAE decode(1)` = 39.7 ms, `VAE encode(85)` = **1,641.5 ms**, `CLIP(1)` = 25.1 ms (`Total x6 calls = 10,237.8 ms`).
   - Frames `1..84` of `padded_pixels_BCTHW` are identically zero. Per-layer causal receptive field verification confirmed exact bitwise constancy across arbitrary input images starting at chunk `i = 2` (`conv1`), `i = 3` (`ds[0]`), `i = 4` (`ds[1..2]`), `i = 5` (`ds[3]`), `i = 6` (`ds[4..5]`), `i = 8` (`ds[6]`), `i = 10` (`ds[7]`), `i = 11` (`ds[8]`), `i = 15` (`ds[9]`), `i = 19` (`ds[10]`).
   - Exact steady-state zero-stream caching skips 73% of `Encoder3d` runtime with **0 ULP bitwise identity (N0)**: `1,667 ms -> ~463 ms` per call (~7.2 s saved / 5-step cycle).
3. **Hotspot 3 — `ActionModule` Tiny-Sequence Attention (`attention`/`memory_copy`: ~8.5 s / 9.7%, Kind 2/3: Wrong backend & redundant broadcast/transposes)**
   - Causal `ActionModule` invokes FA3 with `B=880, Lq=3, Lk<=6, H=16, D=64` (5,220 calls = **5,843 ms**, `1.12 ms/call` for only 65M FLOPs — ~50x overhead from 128x128 WGMMA tiles!).
   - Keyboard K/V are identical across all `S=880` spatial tokens (`repeat(880)`): reshaping `Q` to `[1, 2640, 16, 64]` with `K,V` `[1, Lk, 16, 64]` drops latency from `1.126 ms -> 0.022 ms` (51x faster!) and removes both `T<->S` transposes and `.repeat(880)` copies; for bidir (`Lq=19360, Lk=22`), `0.802 -> 0.110 ms` fwd, `3.421 -> 1.115 ms` fwd+bwd.
   - Mouse attention (`[880, 3, 16, 64]` x `[880, 6, 16, 64]` and `[880, 22, 16, 64]`): custom fused Triton tiny-seq attention (fwd+bwd) can approach the ~10-40 us HBM floor (~20-50x faster than 1.12 ms FA3).
   - Estimated savings: ~7.0-7.5 s / 5-step cycle.
4. **Hotspot 4 — `gradient_checkpointing` Recomputation (`~7-9 s`, Kind 2: Unnecessary memory-saving switch)**
   - Peak reserved memory is `68.58 GiB / 95.0 GiB` (26.4 GiB free headroom, and even more during the 5/5 `critic_loss` phase where generator runs under `no_grad`).
   - Disabling `gradient_checkpointing` on `fake_score` eliminates all 30 blocks of recomputation on every single step (5/5 steps, N0), plus selective reduction on `generator`.
5. **Hotspot 5 — Multi-Forward FSDP Resharding, Frozen `real_score` FP32 Shards, & Host Syncs (`~4.5-6.0 s`, Kind 2)**
   - `generator` runs ~174 forwards / 5 steps (~29 forwards / rollout), triggering ~2,958 AllGathers + ~40k `fp32->bf16` casts and ~15,660 GPU `.item()` syncs (`global_end_index`/`local_end_index`).
   - Holding `generator` unsharded across rollouts (+2.4 GiB), casting frozen `real_score` to BF16 before FSDP wrap + holding across CFG, and keeping KV-cache indices as host ints eliminates these at N0.
6. **Hotspot 6 — Elementwise / Copy / Norm / FP64 RoPE Swarm (`~14-15 s`, Kind 2/3)**
   - Over 350,000 tiny elementwise/copy/norm kernels per 5-step cycle, including `float64`/`complex128` RoPE rebuilding `freqs` 60x/forward and unfused AdaLN/RMSNorm/gated-residual chains. Targeted via fused Triton kernels and regional `torch.compile`.

---

## Fast-Path Inventory
1. **`FORGEWM_DMD_OPT_VAE_FAST=1`** (`wan/modules/vae.py:WanVAE_.encode_first_frame_padded`, `utils/wan_wrapper.py:WanVAEWrapper.encode_first_frame_padded_to_latent`, `trainer/distillation.py:Trainer.fwdbwd_one_step`):
   - Enabling conditions: `batch_size==1`, 1-frame `first_frame` + `(num_pixel_frames-1)` trailing zero frames.
   - Behavior: Precomputes exact per-stage causal steady-state tensors once per `(H, W, dtype, device)` by probing two distinct dummy frame-0 inputs; skips steady stages on chunks `i >= steady_i[k]`; caches `CLIPModel` GPU placement.
   - Numerics contract: **Bitwise (N0)** — runs one live bitwise `torch.equal` check against reference `WanVAE_.encode` on first call and disables itself with warning on mismatch.
   - Memory cost: +0.26 GiB allocated (+0.20 GiB reserved).
2. **`FORGEWM_DMD_OPT_GRAD_CKPT=1`** (`wan/modules/model.py:WanModel._forward`, `WanAttentionBlock.forward`; optional `FORGEWM_DMD_OPT_FAKE_FULL_SAVE_BLOCKS`, default `14`):
   - Enabling conditions: `torch.is_grad_enabled() and self.gradient_checkpointing` on `WanModel` (`fake_score`).
   - Behavior: Disables gradient checkpointing completely on the final `N` blocks (freed first in backward before any earlier block recomputes) and on earlier blocks keeps `self_attn` un-checkpointed (62.6% of block forward time for 30% of memory) while checkpointing only `cross_attn + action_model + ffn` without any `TorchDispatchMode`.
   - Numerics contract: **Bitwise (N0)** — verified via 2-GPU FSDP unit test and full Gate 2 (`35,834 / 35,834` bitwise identical).
   - Memory cost: +16.9 GiB peak allocated at `N=14` (76.73 / 93.73 GiB reserved; default lowered to `N=10` in R03 for >12 GiB headroom).
3. **`FORGEWM_DMD_OPT_REAL_BF16=1`** (`trainer/distillation.py:Trainer.__init__`):
   - Enabling conditions: `config.mixed_precision == True` on frozen `real_score`.
   - Behavior: Casts frozen `real_score` floating-point parameters to BF16 before `fsdp_wrap`, leaving buffers and `complex128`/`fp32` RoPE tables untouched; eliminates fp32->bf16 shard casts and halves shard memory (-0.91 GiB/rank).
   - Numerics contract: **Bitwise (N0)**.
4. **`FORGEWM_DMD_OPT_FSDP_HOLD=1`** (`utils/distributed.py:fsdp_hold_unsharded`, `pipeline/self_forcing_training.py`, `model/dmd.py`):
   - Enabling conditions: FSDP1 `FULL_SHARD`/`HYBRID_SHARD` handles across multi-forward rollouts (`generator` ~29 forwards/rollout) and `real_score` CFG (2 forwards).
   - Behavior: Temporarily sets `handle._sharding_strategy = SHARD_GRAD_OP` so FSDP keeps unsharded BF16 `FlatParameter` resident across consecutive forwards (skipping repeated AllGathers and fp32->bf16 casts), then restores original strategy and frees unsharded handles on exit.
   - Numerics contract: **Bitwise (N0)** — verified in 2-GPU unit test (`no_grad AG 10->2`, `grad+bwd AG 13->5`, zero leaked handles) and full Gate 2.
5. **`FORGEWM_DMD_OPT_NO_SYNC=1`** (`pipeline/self_forcing_training.py`, `wan/modules/causal_model.py`, `wan/modules/action_module.py`, `wan/modules/model.py`):
   - Enabling conditions: KV-cache rollout path.
   - Behavior: Stores KV-cache indices in a plain Python object `_HostCacheIdx` (surviving FSDP `_apply_to_tensors` container copies) eliminating ~15,660 GPU `.item()` syncs and `.fill_()` launches per 5-step cycle; fixes upstream cross-attention KV-cache bug via `_CrossAttnCacheState` (so `is_init`/`k`/`v` actually persist across FSDP forwards in `no_grad` rollout steps); precomputes `exit_flag -> timestep` lookup on CPU.
   - Numerics contract: **Bitwise (N0)**.
6. **`FORGEWM_DMD_OPT_FA3_H20=1`** (`wan/modules/attention.py:flash_attention`):
   - Enabling conditions: SM90 GPU (`capability[0] == 9`, covering H20/H100/H200/H800), `flash_attn_interface` installed, `version in (None, 3)` (respects `version=2` in CLIP).
   - Behavior: Activates FA3 (`flash_attn_interface.flash_attn_func`) directly when sequences are uniform length (skipping per-call `cu_seqlens` tensor allocations and cumsums), falling back to `flash_attn_varlen_func` otherwise; passes `deterministic=deterministic or torch.are_deterministic_algorithms_enabled()`.
   - Numerics contract: **N1** (SM90 WGMMA reduction order vs FA2; Gate 3 20-step trajectory worst endpoint `0.332 sigma << 3.0 sigma`).
7. **`FORGEWM_DMD_OPT_ACTION_ATTN=1`** (`wan/modules/action_attn_triton.py`, `wan/modules/action_module.py`):
   - Enabling conditions: Mouse attention with `D == 64`, `Lq <= 32`, `Lk <= 32`, CUDA matching dtype; Keyboard attention with `use_rope_keyboard == True`, `B == 1`, and either bidirectional or KV-cache causal.
   - Behavior: Replaces `ActionModule` mouse FA2/FA3 (`B=880, Lq<=22, Lk<=22`) with a custom fused deterministic Triton tiny-sequence attention kernel (`forgewm::tiny_seq_attn_fwd`/`bwd` registered via `torch.library.custom_op` + `register_fake` + `register_autograd`, zero `atomicAdd` in backward); reshapes keyboard attention to dense `Q=[1, T*S, H, D]`, `K/V=[1, Lk, H, D]` applying RoPE in `[1, T, S, H, D]` layout (eliminating `.repeat(880)`/`.expand(880)` and both `T<->S` transposes).
   - Numerics contract: **N1** (deterministic Triton fwd/bwd + FA3 dense keyboard; Gate 3 20-step trajectory worst endpoint `0.482 sigma << 3.0 sigma`).

---

## Round 1: Causal Steady-State VAE Zero-Padding Cache (`FORGEWM_DMD_OPT_VAE_FAST=1`)
- **Hotspot targeted**: Step 2.6 `WanVAE.encode_to_latent` on 85-frame zero-padded input (`1,641.5 ms x 6 = 9.85 s` / `11.3%` of 5-step cycle).
- **Change**: Added `WanVAE_.encode_first_frame_padded` and `WanVAEWrapper.encode_first_frame_padded_to_latent` to skip stages whose causal temporal receptive field no longer sees frame 0, avoided allocating the 84-frame zero tensor, and skipped redundant `clip.model.to(device)` parameter walks.
- **1-GPU microbenchmark**: `1,641.1 ms -> 409.1 ms` (**4.01x faster**), `0.0` max diff across 3 random trials, `_zero_ss_verified=True`.
- **Full check (`runs/r01/check/check.json`)**:
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): `15.2148 s/iter` (`window_s=[157.151, 147.145]`, `window_ratio=1.0680`, `exit_flags_digest` exact match) -> **1.09801x speedup** vs `16.7060 s/iter` ref (`-1.4912 s/iter`).
  - Gate 2 (Bitwise): **35,834 / 35,834 tensors bitwise identical** -> **PASS (N0)**.
  - Peak memory: `59.80 GiB` allocated / `69.27 GiB` reserved.
- **Commit**: `00e1b83` on branch `opt`.

---

## Round 2: Sub-Block & Partial Gradient Checkpointing for `fake_score` (`FORGEWM_DMD_OPT_GRAD_CKPT=1`)
- **Hotspot targeted**: `fake_score` full-block activation recomputation on all 5/5 DMD steps (`~7.76 s` per 5-step cycle).
- **1-GPU sub-region activation/time probe**:
  - `WanAttentionBlock` (`L=19360`): `self_attn` = `0.847 GiB` / `32.4 ms` (`191 ms/GiB`); `cross_attn` = `0.394 GiB` / `2.6 ms`; `action_model` = `0.692 GiB` / `8.2 ms`; `ffn` = `0.868 GiB` / `8.5 ms`. Total full block = `2.744 GiB` (`30x = 82.3 GiB`, would OOM 95 GiB).
  - `CausalWanAttentionBlock` (`generator`, only 1/5 steps): total recompute across all 30 layers x 7 chunks = `1.36 s` / 5-step cycle; left checkpointed to preserve headroom for `generator_loss` + FSDP hold.
- **Change**: Keep `fake_score` blocks `16..29` (14 blocks) completely un-checkpointed (so backward frees them before recomputing earlier blocks), and on blocks `0..15` keep `self_attn` un-checkpointed while checkpointing only `cross_attn + action_model + ffn` via `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (no `TorchDispatchMode`).
- **2-GPU FSDP unit test**: `out_eq=True`, `dx_eq=True`, `all_param_grads_eq=True`.
- **Full check (`runs/r02/check/check.json`)** (cumulative `VAE_FAST + GRAD_CKPT`):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): `14.1247 s/iter` (`window_s=[145.222, 137.273]`, `window_ratio=1.0579`, `exit_flags_digest` exact match) -> **1.18275x speedup** vs `16.7060 s/iter` ref (`-1.0901 s/iter` incremental).
  - Gate 2 (Bitwise): **35,834 / 35,834 tensors bitwise identical** -> **PASS (N0)**.
  - Peak memory: `76.73 GiB` allocated / `93.73 GiB` reserved (tight on reserved headroom due to allocator fragmentation; will lower default `FAKE_FULL_SAVE_BLOCKS` to `10` in Round 3 to keep >12 GiB safety margin, then re-tune once ActionModule/RoPE cut activation size).
- **Commit**: `25b8653` on branch `opt`.

---

## Round 3: FSDP Multi-Forward Hold, Frozen `real_score` BF16, Host KV Indices & CrossAttn Cache Fix (`REAL_BF16 + FSDP_HOLD + NO_SYNC`)
- **Hotspot targeted**: Multi-forward FSDP AllGathers (`3,083 calls = 3.25 s` + `41.5k` fp32->bf16 casts = `0.47 s`), ~15,660 GPU `.item()` syncs in rollout KV caches, and broken upstream `crossattn_cache` (FSDP `_apply_to_tensors` copied dict kwargs, causing `crossattn_cache["is_init"]` to reset to `False` on every forward). Also lowered default `FAKE_FULL_SAVE_BLOCKS` from `14` to `10` to reclaim ~8 GiB peak memory headroom.
- **2-GPU FSDP unit test**: `no_grad AG 10->2`, `grad+bwd AG 13->5`, zero leaked unsharded handles, `loss_eq=True`, `params_eq=True`.
- **Full check (`runs/r03/check/check.json`)** (cumulative all 5 N0 switches):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): `13.2727 s/iter` (`window_s=[137.166, 128.288]`, `window_ratio=1.0692`, `exit_flags_digest` exact match) -> **1.25867x speedup** vs `16.7060 s/iter` ref (`-0.8520 s/iter` incremental even after reducing `FAKE_FULL_SAVE_BLOCKS` 14->10!).
  - Gate 2 (Bitwise): **35,834 / 35,834 tensors bitwise identical** -> **PASS (N0)**.
  - Peak memory: `68.44 GiB` allocated / `89.25 GiB` reserved (-8.29 GiB allocated vs R02).
- **Commit**: `bee4dec` on branch `opt`.

---

## Round 4: SM90 FlashAttention-3 on H20 + Direct `flash_attn_func` (`FORGEWM_DMD_OPT_FA3_H20=1`)
- **Hotspot targeted**: Missed FA3 fast path in `wan/modules/attention.py` (`is_hopper_gpu()` checked `"h100" in device_name or "hopper" in device_name`, which evaluated `False` on `NVIDIA H20`, forcing 31.05 s / 35.5% of baseline GPU time onto FA2 `flash_attn_varlen_func` with per-call `cu_seqlens` allocations).
- **Change**: Detect SM90 via `torch.cuda.get_device_capability(0)[0] == 9` behind `FORGEWM_DMD_OPT_FA3_H20=1`, and dispatch uniform-length calls directly to `flash_attn_interface.flash_attn_func` (respecting `version=2` for CLIP and forwarding `deterministic`).
- **Full 4-gate check (`runs/r04/check/check.json`)** (cumulative R01–R04):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): `11.4793 s/iter` (`window_s=[117.666, 111.919]`, `window_ratio=1.0513`, `exit_flags_digest` exact match) -> **1.45532x speedup** vs `16.7060 s/iter` ref (`-1.7934 s/iter` incremental!).
  - Gate 2 (Exact items): 0 exact failures, 0 dtype changes, `measured_tier=N1`.
  - Gate 3 (20-step 3-sigma trajectory, seed 1001): **PASS (`verdict=equivalent`)** — all 9 endpoints far within 3 sigma (worst: `generator_grad_norm = -0.332 sigma`, `gen_param_disp_l2 = +0.031 sigma`, `critic_param_disp_l2 = +0.024 sigma`, `generator_loss = -0.018 sigma`, `critic_loss = -0.143 sigma`).
  - Peak memory: `68.44 GiB` allocated / `89.24 GiB` reserved (unchanged vs R03).
- **Commit**: `f2c8fff` on branch `opt`.

---

## Round 5: `ActionModule` Dense Keyboard Attention & Deterministic Triton Tiny-Seq Mouse Attention (`FORGEWM_DMD_OPT_ACTION_ATTN=1`)
- **Hotspot targeted**: `ActionModule` tiny-sequence attention (`5,843 ms` causal FA3 on `B=880, Lq=3, Lk<=6` + `1,286 ms` bidir FA2 + `.repeat(880)` and `T<->S` transposes).
- **Change**:
  - Created `wan/modules/action_attn_triton.py`: custom fused deterministic Triton attention kernel (`forgewm::tiny_seq_attn_fwd` / `forgewm::tiny_seq_attn_bwd` with `register_fake` + `register_autograd`), 1 program per `(b, h)`, entire `(Lq, Lk, 64)` problem resident in registers with zero `atomicAdd` in backward.
  - Updated `wan/modules/action_module.py`: dispatched mouse attention (`Lq<=32, Lk<=32, D=64`) to `tiny_seq_attn`, and reshaped keyboard attention (`B=1`) to apply RoPE directly in `[1, T, S, H, D]` layout and call FA3 with `Q=[1, T*S, H, D]`, `K/V=[1, Lk, H, D]` (no `.repeat(880)`, no `T<->S` transposes).
- **1-GPU unit test & microbenchmark**:
  - `tiny_seq_attn` determinism: `det=True` (bitwise-reproducible standalone fwd+bwd; full end-to-end training runs may still vary slightly across deterministic reruns), accuracy matches FA2 vs FP32 gold (`2.35e-3` vs `1.90e-3`).
  - `mouse_3x6`: `1.107 ms -> 0.046 ms` (**24.3x faster**); `mouse_22x22`: `0.801 -> 0.098 ms` fwd (**8.2x** vs FA2, **11.3x** vs FA3), `3.420 -> 0.411 ms` fwd+bwd (**8.3x**).
  - Full `ActionModule`: causal 3-frame `3.343 ms -> 1.238 ms` (-5.49 s / 5 steps), bidir fwd+bwd `24.39 ms -> 18.57 ms` (-1.0 s / 5 steps), `out_rel <= 1.54e-3`.
- **Full 4-gate check (`runs/r05/check/check.json`)** (cumulative R01–R05):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): `10.1364 s/iter` (`window_s=[104.165, 98.562]`, `window_ratio=1.0569`, `exit_flags_digest` exact match) -> **1.64812x speedup** vs `16.7060 s/iter` ref (`-1.3429 s/iter` incremental!).
  - Gate 2 (Exact items): 0 exact failures, 0 dtype changes, `measured_tier=N1`.
  - Gate 3 (20-step 3-sigma trajectory, seed 1001): **PASS (`verdict=equivalent`)** — worst endpoint `critic_param_disp_l2 = +0.482 sigma << 3.0 sigma` (`generator_loss = +0.015 sigma`, `critic_loss = +0.065 sigma`, `gen_param_disp_l2 = +0.051 sigma`).
  - Peak memory: `68.44 GiB` allocated / `92.90 GiB` reserved.
- **Commit**: `43f499c` on branch `opt`.

### Post-R05 Re-Profile (`runs/r05/profile`, 5 iterations = 1 full 5:1 DMD cycle)
- Profiled window: `55.341 s` (`11.0682 s/iter`), `total_cuda_ms = 52,906.94 ms` (**-39.5% vs R00's 87,480.59 ms**).
- Category shift R00 -> R05:
  - `gemm`: `27,718 ms -> 21,373 ms` (`40.40%`, includes `~1.62 s` remaining VAE Conv3d implicit GEMMs + `~19.75 s` Linear GEMMs)
  - `attention`: `38,805 ms -> 17,922 ms` (`33.87%`: `FlashAttnBwdSm90` 7,055 ms, causal `FlashAttnFwdSm90` 6,165 ms, bidir `FlashAttnFwdSm90` 4,167 ms; Triton `tiny_seq_attn` dropped out of top 30!)
  - `elementwise`: `8,314 ms -> 6,456 ms` (`12.20%`: bf16 `add` 1,524 ms, bf16 `mul` 1,402 ms, fp32 `mul` 1,074 ms, `complex128` RoPE 480 ms, `gelu` 371 ms)
  - `memory_copy`: `6,678 ms -> 4,741 ms` (`8.96%`: `direct_copy` ~3,277 ms across 127k+ calls, `Memcpy DtoD` 746 ms across 47k calls)
  - `comm_nccl`: `3,780 ms (3,083 AG) -> 960 ms (478 AG)` (`1.81%`, **-74.6%**)
  - `other`: `747 ms` (`1.41%`), `norm`: `467 ms` (`0.88%`), `conv`: `171 ms` (`0.32%`), `optimizer`: `71 ms` (`0.13%`).
- **New #1 Non-Compute Hotspot**: `elementwise + memory_copy + norm + other = 12,411 ms (23.46% of remaining GPU time)` — unfused FP64 3D RoPE, ActionModule 1D RoPE, `WanRMSNorm`, AdaLN LayerNorm + modulation, gated residual adds, and ActionModule Python windowing loops. Also frees activation memory on `fake_score` to unlock raising `FAKE_FULL_SAVE_BLOCKS` in Round 7.

## Round 6: Fused Deterministic Triton Ops (`FORGEWM_DMD_OPT_FUSED_OPS=1`)
- **Hotspot targeted**: Unfused memory-bound `elementwise + memory_copy + norm + other = 12,411 ms (23.46% of remaining GPU time)` from Post-R05 profile — FP64 complex 3D RoPE, ActionModule CPU->GPU 1D RoPE transfers + weightless RMSNorm + `T<->S` transposes + 60.5 MB `cat` + Python list-comp `stack`, cross-attn `WanRMSNorm`, AdaLN LayerNorm + modulation, and gated residual adds.
- **Change**:
  - Created `wan/modules/fused_ops_triton.py` with direct zero-overhead `no_grad` Triton launches and deterministic two-stage backward `autograd.Function`s (zero `atomicAdd`, coalesced `tl.split`/`tl.join` FP32 RoPE):
    1. `fused_qk_norm_rope_3d` (1 kernel for both Q & K `WanRMSNorm` + 3D RoPE with cached 3D `(cos, sin)` tables).
    2. `fused_action_qk_norm_rope_1d` & `fused_action_norm_rope_1d` + GPU-cached 1D RoPE tables (`get_cached_action_rope_1d_cos_sin`, eliminating ~11k CPU->GPU H2D copies).
    3. `fused_wan_rms_norm` (cross-attention `norm_q`/`norm_k`).
    4. `fused_adaln_layernorm` & `fused_gated_residual` (supporting both `[B, 1, C]` and `[B, F, 1, C]`, with eager fallback when `N < 4096` under grad to avoid Python autograd dispatch overhead).
  - Updated `wan/modules/action_attn_triton.py`: added `out_t_first=True` stride output option and direct `no_grad` fast path (skipping `custom_op` dispatch and `LSE` writes).
  - Wired into `wan/modules/model.py` (`WanSelfAttention`, `WanI2VCrossAttention`, `WanAttentionBlock`, `Head`), `wan/modules/causal_model.py` (`CausalWanSelfAttention`, `CausalWanAttentionBlock`, `CausalHead`), `wan/modules/action_module.py` (zero-copy `unfold` windowing, zero-transpose `[T, S, C]` mouse layout, split `mouse_mlp[0]` linear on `L>=8192` eliminating 60.5 MB `torch.cat` + saving 60.5 MB activation/block, fused QK/Q/K norm+RoPE, skip no-op `rearrange`), and `utils/wan_wrapper.py` (GPU-cached float64 scheduler sigmas/timesteps).
- **1-GPU unit test & microbenchmark**:
  - Kernel speedups: `qk_norm_rope_22f` **19.6x** no_grad / **8.3x** fwd+bwd; `qk_norm_rope_3f` **10.8x** / **2.4x**; `act_qk_22f` **25.4x** / **6.6x**; `kbd_q_22f` **11.9x** / **6.9x**; `rms_19360` **8.8x** / **5.0x**; `adaln_bidir` **4.2x** / **2.2x**; `gres_bidir` **3.3x** / **1.7x**; atomic-free fixed-order reductions (note: full end-to-end candidate runs can still vary slightly across deterministic reruns).
  - Full `WanAttentionBlock` (22f): `no_grad` `41.19 -> 33.75 ms` (**1.22x**), `fwd+bwd` `129.30 -> 112.84 ms` (**1.15x**), saved activation memory **`2.744 -> 2.205 GiB` (`-0.539 GiB/block`)**, `y_rel = 2.76e-3`.
  - Full `CausalWanAttentionBlock` (3f, `no_grad`): `4.580 -> 3.426 ms` (**1.34x**), `y_rel = 1.37e-3`.
- **Full 4-gate check (`runs/r06/check/check.json`)** (cumulative R01–R06):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): `8.4113 s/iter` (`window_s=[86.385, 81.841]`, `window_ratio=1.0555`, `exit_flags_digest` exact match) -> **1.986138x speedup** vs `16.7060 s/iter` ref (`-1.7251 s/iter` incremental! Window 1 hit `8.184 s/iter` = `2.041x`).
  - Gate 2 (Exact items): 0 errors, 0 exact failures, 0 dtype changes, `measured_tier=N1`.
  - Gate 3 (20-step 3-sigma trajectory, seed 1001): **PASS (`verdict=equivalent`)** — all 9 endpoints well within 3 sigma (worst: `critic_grad_norm = -0.724 sigma`, `critic_param_disp_l2 = +0.535 sigma`, `generator_loss = -0.031 sigma`, `critic_loss = +0.139 sigma`, `gen_param_disp_l2 = +0.078 sigma`).
  - Peak memory: **`57.01 GiB` allocated / `79.94 GiB` reserved** (`-11.43 GiB` allocated / `-12.96 GiB` reserved freed vs R05!).
- **Commit**: `86203a2` on branch `opt`.

### Post-R06 Re-Profile (`runs/r06/profile`, 5 iterations = 1 full 5:1 DMD cycle)
- `total_cuda_ms = 44,004.64 ms` (**-49.7% vs R00's 87,480.59 ms**, **-16.8% vs R05's 52,906.94 ms**).
- Category shift R05 -> R06:
  - `gemm`: `21,373 ms -> 21,357 ms` (`48.53%`: includes `~1,614 ms` VAE Conv3d implicit GEMMs + `~2.5–3.0 s` `fake_score` sub-block ckpt recomputation across 20 blocks)
  - `attention`: `17,922 ms -> 17,890 ms` (`40.65%`: `FlashAttnBwdSm90` 7,045 ms, causal `FlashAttnFwdSm90` 6,154 ms, bidir `FlashAttnFwdSm90` 4,163 ms — `gemm + attention = 89.18%` of GPU time!)
  - `elementwise`: `6,456 ms -> 1,370 ms` (`3.11%`, **-78.8%**! Top remaining: `Gelu` 371 ms, `bf16 add` 463 ms)
  - `comm_nccl`: `960 ms -> 1,006 ms` (`2.29%`: 478 AllGathers 687 ms, 171 ReduceScatters 317 ms)
  - `memory_copy`: `4,741 ms -> 998 ms` (`2.27%`, **-78.9%**! Top remaining: `direct_copy` 518 ms, `CatArrayBatchedCopy` 170 ms across 2,865 calls = 3f mouse concat)
  - `norm`: `609 ms` (`1.38%`), `other`: `531 ms` (`1.21%`), `conv`: `171 ms` (`0.39%`), `optimizer`: `72 ms` (`0.16%`).
- **Remaining actionable hotspots**:
  1. `fake_score` & `generator` activation recomputation (~2.7–3.2 s / 5 steps): 20/30 `fake_score` blocks still recompute `cross_attn + action_model + ffn` (count `340 = 240 real + 100 recomputed`), and `generator` checkpoints all 30 blocks on step 0 despite 38 GiB VRAM headroom (`57.01 GiB` alloc).
  2. `WanVAE` Conv3d + unfused `RMS_norm`/`F.pad` (`~2.0 s` / 5 steps): `sm90_xmma_fprop` 1,252 ms + `sm80_xmma_fprop` 363 ms (126 calls of `enc.head` running `T=1` on SM80!).
  3. FSDP `forward_prefetch=True`, `SHARD_GRAD_OP` / cross-step `generator` hold, `AdamW(fused=True)`, DataLoader `pin_memory`/`persistent_workers`, and 3f mouse `CatArrayBatchedCopy` (`170 ms`).

---

## Round 7: FSDP `SHARD_GRAD_OP` + `forward_prefetch` + Fused `AdamW` + Activation-Memory Tuning (`FORGEWM_DMD_OPT_SHARD_GRAD_OP=1`, `FORGEWM_DMD_OPT_FSDP_PREFETCH=1`, `FORGEWM_DMD_OPT_FUSED_OPTIM=1`, `FORGEWM_DMD_OPT_FAKE_FULL_SAVE_BLOCKS=14`, `PYTORCH_ALLOC_CONF=expandable_segments:True`)
- **Hotspots targeted**: Post-R06 FSDP AllGathers (`687 ms`, 478 calls — 341 on `fake_score`, 102 on `generator`), remaining `fake_score` sub-block checkpoint recomputation (20/30 blocks), unfused `AdamW` (`72 ms`), DataLoader paging, and 22.9 GiB CUDA allocator fragmentation.
- **Microbenchmarks & negative screens**:
  - Packed QKV GEMM (`[2640, 1536]@[1536, 4608]` vs 3x `[1536, 1536]`): `1.01–1.02x` (H20 cuBLAS already compute-bound) -> skipped.
  - `torch.compile` on `ffn` (`Linear->GELU->Linear`): `0.99–1.00x` -> skipped.
  - 3f cached split `mouse_mlp[0]` vs `cat+Linear`: `0.113 -> 0.128 ms` (`0.89x`) -> skipped.
  - `GEN_NO_CKPT` (un-checkpointed `generator`): hit `kv_cache` in-place version mismatch + `83.4 GiB` activation memory across 7 grad-enabled rollout chunks on step 0 -> reverted.
  - 4-GPU FSDP1 test verified `SHARD_GRAD_OP` is **100% bitwise identical** (`max_sd_diff = 0.00e+00`, identical `state_dict` keys) to `FULL_SHARD` across `no_grad -> grad -> bwd -> step -> no_grad -> grad` cycles.
- **Change**:
  - `utils/distributed.py`: added `"shard_grad_op"` strategy mapping and `forward_prefetch` behind `FORGEWM_DMD_OPT_FSDP_PREFETCH=1`.
  - `trainer/distillation.py`: wrapped `generator` and `fake_score` with `SHARD_GRAD_OP` under `FORGEWM_DMD_OPT_SHARD_GRAD_OP=1` (keeping `real_score` on `FULL_SHARD` + `fsdp_hold_unsharded` so it frees 3.65 GiB when idle), and enabled `AdamW(..., fused=True)` + DataLoader `pin_memory=True, persistent_workers=True` under `FORGEWM_DMD_OPT_FUSED_OPTIM=1`.
  - `wan/modules/causal_model.py`: removed shadowing inline `import os` inside `_forward_inference`.
- **Memory & timing sweep (`bench.py time`)**:
  - `N=30` + `expandable_segments`: OOM by 332 MiB on step 21 (`88.83 GiB` alloc).
  - `N=25` + `expandable_segments` (`runs/r07/time_n25`): `8.3257 s/iter` (`2.0066x`, `81.64 / 93.73 GiB`), hit 93.7 GiB ceiling (allocator thrashing).
  - `N=20` without `expandable_segments` (`runs/r07/time_n20`): `8.4008 s/iter` (`1.9886x`, `73.43 / 93.70 GiB`), hit 93.7 GiB ceiling.
  - `N=18 + SHARD_GRAD_OP` (`runs/r07/time_z2_n18`): `8.3531 s/iter` (`2.0000x`, `76.30 / 93.72 GiB`, `window_ratio=1.0741`), hit 93.7 GiB ceiling in Window 0.
  - **`N=14 + SHARD_GRAD_OP + FSDP_PREFETCH + FUSED_OPTIM + expandable_segments` (`runs/r07/time_z2_n14`)**: **`8.3368 s/iter` -> `2.0039x speedup`** (`window_s=[85.779, 80.956]`, `window_ratio=1.0596`, `exit_match=True`, peak memory **`69.73 GiB` alloc / `89.18 GiB` reserved** — safely below 95 GiB ceiling with zero thrashing!).
- **Commit**: `0091fa9` on branch `opt` (deferred full 4-gate check to combine with Round 8).

---

## Round 8: Exact Cone-of-Influence `CL3D` Triton `WanVAE` & `ActionModule` `addmm` Residual Fusion (`FORGEWM_DMD_OPT_VAE_CONE=1`, `FORGEWM_DMD_OPT_ADDMM_RES=1`)
- **Hotspots targeted**: Remaining `WanVAE` Conv3d + unfused `RMS_norm`/`F.pad`/`SiLU` (`~2.0 s / 5 steps`, including `126` SM80 `T=1` calls of `enc.head` = `363 ms` and `1,452` `sm90_xmma_fprop` calls = `1,252 ms`) + `ActionModule` residual adds (`proj_mouse` / `proj_keyboard`, both `bias=None`).
- **Change**:
  - Added `vae_rms_silu_pad_cl3d` to `wan/modules/fused_ops_triton.py`: single Triton kernel on `channels_last_3d` `[1, C, T, H, W]` fusing `RMS_norm` (matching BF16 intermediate roundings) + `SiLU` + causal left zero-padding + pre-activated steady-state tail copy in one pass.
  - Updated `wan/modules/vae.py` behind `FORGEWM_DMD_OPT_VAE_CONE=1`:
    - Lazy conversion of `Conv3d` / `Conv2d` weights to `channels_last_3d` / `channels_last` and 25ms analytical steady-state builder (`_build_cone_steady_state`, replacing the ~20s 20-chunk startup probe).
    - Exact causal cone-of-influence single-pass encoder (`_encode_first_frame_cone_cl3d`): runs each high-res layer only on its exact varying temporal cone (`conv1`: 3f, `ds0`: 5/7f, `ds1`: 9/11f, `ds2`: 11f, `ds3`: 13/15f, `ds4`: 17/19f, `ds5`: 20->10f, `ds6`: 13/15f, `ds7`: 17/19f, `ds8`: 20->10f) and expands to `F_lat=22` after the last `downsample3d` to run `ds9..head..conv1` in ONE batched `T=22` pass (eliminating all 22 chunk loops and all 126 `T=1` SM80 launches), passing spatial `(pad_h, pad_w)` natively to `F.conv3d`.
    - Direct 1-frame `CL3D` Triton decoder (`_decode_1f_cl3d`) for `decode_to_pixel(image_latent)`.
  - Updated `wan/modules/action_module.py` behind `FORGEWM_DMD_OPT_ADDMM_RES=1`: fused `x + proj_mouse(attn)` and `hidden_states + proj_keyboard(attn)` via `torch.addmm` (zero bias, 0.00e+00 bitwise diff).
- **1-GPU unit test & microbenchmark**:
  - `WanVAE` encode: `414.28 -> 264.26 ms` (**1.57x** faster on top of R01 = **~6.3x** faster than baseline!), `mean=9.28e-3`, `det=True`.
  - `WanVAE` 1-frame decode: `39.91 -> 35.36 ms` (**1.13x**), `mean=1.59e-3`, `det=True`.
  - Combined VAE savings: **927 ms / 5 steps**.
  - `ActionModule` `ADDMM_RES`: `y_diff = 0.00e+00`, `dx_diff = 0.00e+00`.
- **Full 4-gate check (`runs/r08/check/check.json`)** (cumulative R01–R08):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): **`8.1301 s/iter`** (`window_s=[83.815, 78.788]`, `window_ratio=1.0638`, `exit_flags_digest` exact match, startup also cut `185s -> 165.1s`) -> **`2.054833x speedup`** vs `16.7060 s/iter` ref (`-0.2812 s/iter` incremental vs R06! Window 1 hit `7.879 s/iter` = `2.120x`).
  - Gate 2 (Exact items): 0 errors, 0 exact failures, 0 dtype changes, `measured_tier=N1`.
  - Gate 3 (20-step 3-sigma trajectory, seed 1001): **PASS (`verdict=equivalent`)** — all 9 endpoints tight within 3 sigma (`generator_loss = +0.0005 sigma`, `gen_param_disp_l2 = +0.017 sigma`, `dmdtrain_gradient_norm = -0.020 sigma`, `critic_loss = +0.134 sigma`, `critic_param_disp_l2 = +0.176 sigma`, `critic_grad_norm = -0.338 sigma`, worst: `generator_grad_norm = -0.561 sigma`).
  - Peak memory: `69.74 GiB` allocated / `93.72 GiB` reserved.
- **Commit**: `e5b721f` on branch `opt`.

### Post-R08 `nsys` Kernel Utilization Analysis (`runs/r08/profile_nsys`, 5 iterations, 78 SMs)
- Window: `44,393.9 ms`, **GPU busy: `41,712.1 ms` (`94.0%` of wall window!)**, `301,209` kernels.
- Utilization flags: `short` = `1.8%` (`761.9 ms`), `under-filled` = `2.9%` (`1,216.1 ms`, of which `739.9 ms` is NCCL AllGather/ReduceScatter), `tail` = `0.0%` (`0.08 ms`).
- All top 13 kernels (`32.4 s`, ~77% of GPU time) are SM90 FA3 (`FlashAttnBwdSm90` / `FlashAttnFwdSm90`) and SM90 WGMMA GEMMs (`nvjet_tst`, `sm90_xmma`) running at `1.00` SM coverage.
- NCCL AllGathers reduced from `3,083` (R00) -> `478` (R06) -> **`202` (R08, -93.4%, `415.8 ms` = 1.0%)**.
- `sm90_xmma_fprop` VAE Conv3d reduced from `1,452` calls (`1,252 ms`) -> `216` calls (`864 ms`); `sm80_xmma_fprop` reduced from `126` calls (`363 ms`) -> `66` calls (`277 ms`).
- **Remaining micro-chain hotspot identified**: Chains #1–#3 (`~350 ms` across ~30k tiny 9-block `direct_copy` launches) caused by `.contiguous()` on strided `scale`/`shift`/`gate` chunk views in `fused_adaln_layernorm` and `fused_gated_residual`, plus ~10k `Memcpy DtoD` copies writing K/V into `kv_cache` during `no_grad` causal rollouts.

---

## Round 9: Zero-Copy Strided AdaLN/Gate Views & Direct-to-`kv_cache` K/V Writes (`FORGEWM_DMD_OPT_ZERO_COPY=1`)
- **Hotspot targeted**: Post-R08 `kernel_util.py` Chains #1–#3 (~30k tiny 9-block `direct_copy` kernels) and ~10k `kv_cache` K/V `Memcpy DtoD` writes under `no_grad` rollouts.
- **Change**:
  - `wan/modules/fused_ops_triton.py`: added zero-copy `_as_2d_rows()` helper for `[1, F, 1, C]` / `[1, 1, C]` / `[B, 1, C]` strided chunk views in `fused_adaln_layernorm` and `fused_gated_residual`, and optional `ko_out` destination buffer in `fused_qk_norm_rope_3d` under `no_grad`.
  - `wan/modules/causal_model.py`: under `FORGEWM_DMD_OPT_ZERO_COPY=1` and `no_grad` (non-evicting `idx_state` path), writes roped `K` directly into `kv_cache["k"][:, local_start:local_end]` inside `fused_qk_norm_rope_3d` and writes `V` directly into `kv_cache["v"][:, local_start:local_end]` via `torch.addmm(..., out=v_slot)`.
- **1-GPU unit test**:
  - `CausalWanAttentionBlock` (3f, `no_grad`): `y_eq=True`, `k_eq=True`, `v_eq=True`, `max_diff=0.00e+00` (**100% bitwise identical** vs `ZERO_COPY=0`), latency `3.419 -> 3.363 ms` (`-0.056 ms/block`, est. `-293 ms / 5 steps`).
- **Full 4-gate check (`runs/r09/check/check.json`)** (cumulative R01–R09):
  - Gate 0 (Structure): PASS
  - Gate 1 (Timing): **`8.0943 s/iter`** (`window_s=[83.416, 78.470]`, `window_ratio=1.0630`, `exit_flags_digest` exact match) -> **`2.063922x speedup`** vs `16.7060 s/iter` ref (Window 1 hit `7.847 s/iter` = `2.129x`).
  - Gate 2 (Exact items): 0 errors, 0 exact failures, 0 dtype changes, 0 precision mode changes, `measured_tier=N1`.
  - Gate 3 (20-step 3-sigma trajectory, seed 1001): **PASS (`verdict=equivalent`)** — all 9 endpoints far within `3.0 sigma`:
    - `generator_loss`: `-0.002 sigma`
    - `dmdtrain_gradient_norm`: `+0.004 sigma`
    - `gen_param_disp_l2`: `+0.021 sigma`
    - `critic_param_disp_step0`: `+0.039 sigma`
    - `critic_loss`: `+0.074 sigma`
    - `gen_param_disp_step0`: `-0.212 sigma`
    - `critic_param_disp_l2`: `+0.237 sigma`
    - `generator_grad_norm`: `-0.271 sigma`
    - `critic_grad_norm`: `-0.927 sigma` (worst, >3.2x safety margin inside `3.0 sigma`).
  - Peak memory: `69.74 GiB` allocated / `93.71 GiB` reserved.
- **Commit**: `89fed4c` on branch `opt`.

---

## Final Verification & Summary
- **Best combined configuration (`runs/switches.json`, commit `89fed4c`)**:
  - Full 4-gate `bench.py check` (`runs/r09/check/check.json`): **`status=PASS`**, `tier=N1`, **`speedup=2.063922x`** (`16.7060 -> 8.0943 s/iter`, cutting iteration time by **51.5%**).
  - Active switches (all default-off): `FORGEWM_DMD_OPT_VAE_FAST=1`, `FORGEWM_DMD_OPT_VAE_CONE=1`, `FORGEWM_DMD_OPT_GRAD_CKPT=1`, `FORGEWM_DMD_OPT_FAKE_FULL_SAVE_BLOCKS=14`, `FORGEWM_DMD_OPT_REAL_BF16=1`, `FORGEWM_DMD_OPT_FSDP_HOLD=1`, `FORGEWM_DMD_OPT_SHARD_GRAD_OP=1`, `FORGEWM_DMD_OPT_FSDP_PREFETCH=1`, `FORGEWM_DMD_OPT_NO_SYNC=1`, `FORGEWM_DMD_OPT_FA3_H20=1`, `FORGEWM_DMD_OPT_ACTION_ATTN=1`, `FORGEWM_DMD_OPT_FUSED_OPS=1`, `FORGEWM_DMD_OPT_ADDMM_RES=1`, `FORGEWM_DMD_OPT_ZERO_COPY=1`, `FORGEWM_DMD_OPT_FUSED_OPTIM=1`, `PYTORCH_ALLOC_CONF=expandable_segments:True`.
- **Default-off verification (`runs/rFinal/check_default_off/check.json`)**:
  - All switches unset: **`status=PASS`**, **`tier=N0`**, **`35,834 / 35,834` bitwise identical**, matching `source_digest`.
- **Strict upstream checkpoint reload verification**:
  - Extracted full FSDP `state_dict()` under `SHARD_GRAD_OP` + all active switches for both `CausalWanModel` (`generator`) and `WanModel` (`fake_score`), verified zero wrapper prefixes (`_orig_mod.`, `_fsdp_wrapped_module.`, `_checkpoint_wrapped_module.`), FP32 master weights preserved, and `load_state_dict(..., strict=True)` passed into unmodified `targets/forgewm/reference` model classes.
- **Stop criterion**: Post-R08 `nsys` / `kernel_util.py` confirmed **94.0% GPU busy**, `0.0%` tail, `1.8%` short, with all top 13 kernels compute-bound in SM90 FA3 and SM90 cuBLAS WGMMA GEMMs at `1.00` SM coverage; Round 9 eliminated the last remaining recurring micro-copy chain (`~350 ms`).

---

## Summary Table
| Round | Switch(es) | Change | `s/iter` | Speedup vs 16.706s | Peak Mem (Alloc/Res GiB) | Gate Status / Tier | Commit |
|---|---|---|---:|---:|---|---|---|
| R00 | *(none)* | Frozen baseline (`task/timing_ref.json`) | 16.7060 | 1.000x | 59.54 / 69.07 | REF (N0) | `a922c6b` |
| R01 | `VAE_FAST` | Exact causal steady-state VAE encoder cache + CLIP device cache | 15.2148 | **1.0980x** | 59.80 / 69.27 | **PASS (N0)** | `00e1b83` |
| R02 | `+ GRAD_CKPT` | Sub-block + partial grad checkpointing on `fake_score` (14 full + 16 self-attn saved) | 14.1247 | **1.1828x** | 76.73 / 93.73 | **PASS (N0)** | `25b8653` |
| R03 | `+ REAL_BF16 + FSDP_HOLD + NO_SYNC` | FSDP hold unsharded across rollouts/CFG, frozen `real_score` BF16, host KV indices, CrossAttn cache fix (`N=10` full save) | 13.2727 | **1.2587x** | 68.44 / 89.25 | **PASS (N0)** | `bee4dec` |
| R04 | `+ FA3_H20` | Enable SM90 FA3 on H20 + direct `flash_attn_func` fast path | 11.4793 | **1.4553x** | 68.44 / 89.24 | **PASS (N1, max 0.33σ)** | `f2c8fff` |
| R05 | `+ ACTION_ATTN` | Dense keyboard attention + deterministic Triton tiny-seq mouse attention | 10.1364 | **1.6481x** | 68.44 / 92.90 | **PASS (N1, max 0.48σ)** | `43f499c` |
| R06 | `+ FUSED_OPS` | Fused deterministic Triton QK-norm+RoPE, ActionModule ops, RMSNorm, AdaLN, gated residual | 8.4113 | **1.9861x** | 57.01 / 79.94 | **PASS (N1, max 0.72σ)** | `86203a2` |
| R07 | `+ SHARD_GRAD_OP + FSDP_PREFETCH + FUSED_OPTIM + N=14` | ZeRO-2 FSDP for trainables, forward prefetch, fused AdamW, DataLoader pin/persist, `expandable_segments` | 8.3368 | **2.0039x** | 69.73 / 89.18 | Screened (`time` ok) | `0091fa9` |
| R08 | `+ VAE_CONE + ADDMM_RES` | Exact cone-of-influence `CL3D` Triton `WanVAE` encode/decode + ActionModule `addmm` residual | 8.1301 | **2.0548x** | 69.74 / 93.72 | **PASS (N1, max 0.56σ)** | `e5b721f` |
| R09 | `+ ZERO_COPY` | Zero-copy strided AdaLN/gate views + direct-to-`kv_cache` K/V writes under `no_grad` | **8.0943** | **2.0639x** | 69.74 / 93.71 | **PASS (N1, max 0.93σ) + Default-off PASS (N0)** | `89fed4c` |
