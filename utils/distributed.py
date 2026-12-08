from contextlib import contextmanager
from datetime import timedelta
from functools import partial
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy
from torch.distributed.fsdp import _flat_param as _fsdp_flat_param
from torch.distributed.fsdp import _runtime_utils as _fsdp_runtime_utils

_HOLDABLE_STRATEGIES = (
    _fsdp_flat_param.HandleShardingStrategy.FULL_SHARD,
    _fsdp_flat_param.HandleShardingStrategy.HYBRID_SHARD,
)
_FSDP_HOLD_COUNTERS = {"enters": 0, "handles_held": 0}


@contextmanager
def fsdp_hold_unsharded(module: torch.nn.Module, reshard_on_exit: bool = True):
    """Hold FSDP1 handles unsharded across multiple consecutive forwards of `module`.

    Temporarily switches FULL_SHARD/HYBRID_SHARD handles to SHARD_GRAD_OP so that
    `_post_forward_reshard` keeps the unsharded low-precision FlatParameter resident
    (making subsequent forwards skip both fp32->bf16 cast and NCCL AllGather).
    On exit, restores original strategies and frees unsharded buffers.
    """
    saved = []
    for m in module.modules():
        if isinstance(m, FSDP):
            handle = getattr(m, "_handle", None)
            if handle is not None and handle._sharding_strategy in _HOLDABLE_STRATEGIES:
                saved.append((m, handle, handle._sharding_strategy))
                handle._sharding_strategy = _fsdp_flat_param.HandleShardingStrategy.SHARD_GRAD_OP
    _FSDP_HOLD_COUNTERS["enters"] += 1
    _FSDP_HOLD_COUNTERS["handles_held"] += len(saved)
    try:
        yield
    finally:
        grad_enabled = torch.is_grad_enabled()
        for m, handle, orig_strategy in saved:
            handle._sharding_strategy = orig_strategy
            if reshard_on_exit and not handle.needs_unshard():
                # Match standard FULL_SHARD post-forward invariant: free all non-root
                # handles (and root too when no backward will follow this forward).
                if (not grad_enabled) or (not getattr(m, "_is_root", False)):
                    _fsdp_runtime_utils._reshard(m, handle, True)


def fsdp_state_dict(model):
    fsdp_fullstate_save_policy = FullStateDictConfig(
        offload_to_cpu=True, rank0_only=True
    )
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, fsdp_fullstate_save_policy
    ):
        checkpoint = model.state_dict()

    return checkpoint


def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(5e7), transformer_module=None, cpu_offload=False):
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    sharding_strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    module = FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        forward_prefetch=(os.environ.get("FORGEWM_DMD_OPT_FSDP_PREFETCH", "0") == "1"),
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False  # Load ckpt on rank 0 and sync to other ranks
    )
    return module


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=init_method, timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)


class EMA_FSDP:
    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self._init_shadow(fsdp_module)

    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        for n, p in fsdp_module.module.named_parameters():
            self.shadow[n] = p.detach().clone().float().cpu()

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        for n, p in fsdp_module.module.named_parameters():
            self.shadow[n].mul_(d).add_(p.detach().float().cpu(), alpha=1. - d)

    # Optional helpers ---------------------------------------------------
    def state_dict(self):
        return self.shadow            # picklable

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}

    def copy_to(self, fsdp_module):
        for n, p in fsdp_module.module.named_parameters():
            if n in self.shadow:
                p.data.copy_(self.shadow[n].to(dtype=p.dtype, device=p.device))

    @torch.no_grad()
    def full_state_dict(self, fsdp_module):
        live_state = {}
        for n, p in fsdp_module.module.named_parameters():
            live_state[n] = p.detach().clone()
        for n, p in fsdp_module.module.named_parameters():
            if n in self.shadow:
                p.data.copy_(self.shadow[n].to(dtype=p.dtype, device=p.device))

        checkpoint = fsdp_state_dict(fsdp_module)
        shadow_checkpoint = {}
        for n in self.shadow:
            # FSDP adds `_fsdp_wrapped_module.` prefix to every sub-FSDP
            # unit's params.  With size-based auto-wrap on a large model,
            # transformer blocks become sub-FSDP units, so shadow keys look
            # like `model.blocks.29._fsdp_wrapped_module.modulation` while
            # `fsdp_state_dict(...)` returns already-unwrapped keys like
            # `model.blocks.29.modulation`.  The old logic only stripped
            # the OUTER wrapper, dropping 1380/1399 params on MG2 5B/1.8B.
            # Strip ALL occurrences to make key-matching robust.
            k = n.replace("_fsdp_wrapped_module.", "")
            # Use a stable output key that drops the FSDP-internal marker so
            # downstream consumers (run_action_inference_v2.py) can load
            # with strict=False against the bare model.
            out_key = k
            if out_key.startswith("module."):
                out_key = out_key[len("module."):]
            if k in checkpoint:
                shadow_checkpoint[out_key] = checkpoint[k]
        for n, p in fsdp_module.module.named_parameters():
            if n in live_state:
                p.data.copy_(live_state[n].to(dtype=p.dtype, device=p.device))

        return shadow_checkpoint
