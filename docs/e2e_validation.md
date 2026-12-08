# End-to-End 4× H20 Validation

Beyond the frozen 4-gate judge, we ran a paired **25-step (5 full 5:1 DMD cycles) end-to-end training validation** on **4× NVIDIA H20** (`world_size=4`, `total_batch_size=4`, `seed=42`, `save_interval=25`) comparing the unmodified upstream reference (`a922c6b`) against **Faster-ForgeWM-DMD** (`89fed4c` with [`configs/faster_forgewm_dmd_switches.json`](../configs/faster_forgewm_dmd_switches.json)), including full FSDP checkpoint serialization at step 25, strict checkpoint reload into an unmodified upstream `CausalWanModel`, and tensor-by-tensor parameter parity.

Machine-readable summary: [`results/e2e_4xh20/summary.json`](../results/e2e_4xh20/summary.json).

---

## 1. Summary Metrics (4× H20, 25 Steps = 5 Full DMD Cycles)

| Metric | Upstream Reference (`a922c6b`) | Faster-ForgeWM-DMD (`89fed4c`) | Parity / Speedup |
|---|---:|---:|---:|
| World size / steps | `4 GPUs / 25 steps` | `4 GPUs / 25 steps` | Matched seed & batches |
| Steady-state step time (steps 5–24, 4 cycles) | `17.9657 s/iter` | **`8.7406 s/iter`** | **`2.0554×`** (`-51.3%`) |
| Total wall-clock incl. startup + step-25 FSDP save | `638.92 s` | **`419.71 s`** | **`1.5223×`** (`-34.3%`) |
| `generator_loss` (5 gen updates) | `0.0862 → 0.6992` | `0.0868 → 0.6745` | Pearson **`r = 0.999058`**, `mean \|Δ\| = 0.01246` |
| `dmdtrain_gradient_norm` (5 gen updates) | `0.3138 → 0.7349` | `0.3149 → 0.7455` | Pearson **`r = 0.998863`**, `mean \|Δ\| = 0.00858` |
| `generator_grad_norm` (5 gen updates) | `0.4026 → 0.3465` | `0.3811 → 0.4004` | Pearson **`r = 0.961368`**, `mean \|Δ\| = 0.05570` |
| `critic_loss` (25 critic updates) | `0.0516 → 0.0247` | `0.0470 → 0.0246` | Pearson **`r = 0.994867`**, `mean \|Δ\| = 0.002672` |
| `critic_grad_norm` (25 critic updates) | `0.6053 → 0.7720` | `0.5161 → 0.7091` | Pearson **`r = 0.989125`**, `mean \|Δ\| = 0.06144` |

---

## 2. Step-25 Checkpoint Reload & Parameter Parity

The step-25 `generator` FSDP full state dict (`checkpoint_model_000025/model.pt`) produced by **Faster-ForgeWM-DMD** (under `SHARD_GRAD_OP` and all active switches) was reloaded with `strict=True` into an unmodified upstream `CausalWanModel` (`a922c6b`) and compared tensor-by-tensor against the reference step-25 checkpoint:

| Check | Result |
|---|---|
| Upstream `CausalWanModel.load_state_dict(..., strict=True)` | **PASS** (`0` missing, `0` unexpected) |
| Matched parameter tensors | **`1,114 / 1,114`** |
| Non-finite (`NaN`/`Inf`) tensors | **`0`** |
| Relative L2 parameter difference (`\|\|θ_opt − θ_ref\|\|_2 / \|\|θ_ref\|\|_2`) | **`0.000133`** (`0.0133%`) |
| Global update cosine similarity (`cos(θ_opt − θ_init, θ_ref − θ_init)`) | **`0.590743`** |
