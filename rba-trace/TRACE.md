# `forgewm-stage3-dmd` — ResearchBoost-Agent Optimization Trace

*Exported with `goal/export_case_trace.sh` (`schema: rba-trace@1`). Host paths, private IPs, and API tokens/credentials have been automatically stripped.*

## Run Summary

| Field | Value |
|---|---|
| **Task** | `forgewm-stage3-dmd` |
| **Agent engine(s)** | `agy` |
| **Model(s)** | `gemini-4-neon-xhigh` |
| **Final check verdict** | `PASS` (`final=True`, tier `N1`, speedup **2.0632×**) |
| **Frozen `evaluator_sha256`** | `72d1a62febb755d8ba531434220ef59e95a3617c8fbe8666c3d112bf4ac3e2b9` |
| **Candidate `source_digest`** | `534d1a9a6e4931152b8d9d38a50c2d7d284d385160cace46845b207b0e0341a5` |
| **Session files exported** | `1` (`291.9 KiB` gzipped from `1234.3 KiB`) |
| **LLM requests** | `544` |
| **Tokens (input / cached / output)** | `2,460,453` / `65,220,113` / `474,125` |
| **Tool calls** | `310` |
| **Session wall span** | `270.52 min` |

## Included Artifacts

- `work_log`: [`WORK_LOG.md`](WORK_LOG.md)
- `final_check`: [`../results/final_official/check.json`](../results/final_official/check.json) *(kept at canonical path so `verify_case.py` resolves Gate 3 trajectories)*
- `final_pointer`: [`FINAL.json`](FINAL.json)
- `sessions`: [`sessions/01-agy.sanitized.jsonl.gz`](sessions/01-agy.sanitized.jsonl.gz)
- `judge_manifest`: [`../judge.sha256`](../judge.sha256) *(kept at repo root so `verify_case.py` matches all frozen judge files)*

## Tool Call Breakdown

| Tool | Calls |
|---|---:|
| `read_file` | 122 |
| `run_command` | 89 |
| `edit_file` | 60 |
| `write_file` | 27 |
| `update_steps` | 8 |
| `manage_task` | 4 |

## Round Timeline (`WORK_LOG.md`: 14 entries, 5 failed/reverted)

| # | Section | Outcome | Max Speedup Mentioned |
|---:|---|---|---:|
| 1 | Hardware & Environment Summary | `note` | 4.00× |
| 2 | Round 0: Baseline Profiling (`runs/r00/profile`) | `baseline` | 60.00× |
| 3 | Fast-Path Inventory | `failed_or_reverted` | — |
| 4 | Round 1: Causal Steady-State VAE Zero-Padding Cache (`FORGEWM_DMD_OPT_VAE_FAST=1`) | `pass` | 4.01× |
| 5 | Round 2: Sub-Block & Partial Gradient Checkpointing for `fake_score` (`FORGEWM_DMD_OPT_GRAD_CKPT=1`) | `failed_or_reverted` | 30.00× |
| 6 | Round 3: FSDP Multi-Forward Hold, Frozen `real_score` BF16, Host KV Indices & CrossAttn Cache Fix (`REAL_BF16 + FSDP_HOLD + NO_SYNC`) | `failed_or_reverted` | 1.26× |
| 7 | Round 4: SM90 FlashAttention-3 on H20 + Direct `flash_attn_func` (`FORGEWM_DMD_OPT_FA3_H20=1`) | `pass` | 1.46× |
| 8 | Round 5: `ActionModule` Dense Keyboard Attention & Deterministic Triton Tiny-Seq Mouse Attention (`FORGEWM_DMD_OPT_ACTION_ATTN=1`) | `pass` | 24.30× |
| 9 | Round 6: Fused Deterministic Triton Ops (`FORGEWM_DMD_OPT_FUSED_OPS=1`) | `failed_or_reverted` | 25.40× |
| 10 | Round 7: FSDP `SHARD_GRAD_OP` + `forward_prefetch` + Fused `AdamW` + Activation-Memory Tuning (`FORGEWM_DMD_OPT_SHARD_GRAD_OP=1`, `FORGEWM_DMD_OPT_FSDP_PREFETCH=1`, `FORGEWM_DMD_OPT_FUSED_OPTIM=1`, `FORGEWM_DMD_OPT_FAKE_FULL_SAVE_BLOCKS=14`, `PYTORCH_ALLOC_CONF=expandable_segments:True`) | `failed_or_reverted` | 3.00× |
| 11 | Round 8: Exact Cone-of-Influence `CL3D` Triton `WanVAE` & `ActionModule` `addmm` Residual Fusion (`FORGEWM_DMD_OPT_VAE_CONE=1`, `FORGEWM_DMD_OPT_ADDMM_RES=1`) | `pass` | 6.30× |
| 12 | Round 9: Zero-Copy Strided AdaLN/Gate Views & Direct-to-`kv_cache` K/V Writes (`FORGEWM_DMD_OPT_ZERO_COPY=1`) | `pass` | 3.20× |
| 13 | Final Verification & Summary | `note` | 2.06× |
| 14 | Summary Table | `note` | 2.06× |

## Sanitization Audit

- **Redactions applied**: `{"host:cluster_fqdn": 3, "org:keyword": 8, "org:share_id": 4, "org:username": 4, "path:assets_root": 69, "path:exact": 223, "path:runner_cfg": 2, "path:session_dir": 122, "path:session_id": 179, "path:workspace": 314, "runner:cmd": 1, "runner:env": 7, "runner:host_label": 36, "runner:script": 122}`
- **Residual secret self-check**: `0 hits` (`PASS`)
