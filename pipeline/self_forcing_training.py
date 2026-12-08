from contextlib import nullcontext
import os
from utils.distributed import fsdp_hold_unsharded
from utils.wan_wrapper import WanDiffusionWrapper
from utils.scheduler import SchedulerInterface
from typing import List, Optional
import torch
import torch.distributed as dist


class _HostCacheIdx:
    """Plain Python object (not dict/list/tuple/dataclass) so FSDP _apply_to_tensors
    preserves object identity and in-place mutations survive across FSDP forwards."""
    __slots__ = ("global_end", "local_end")

    def __init__(self, global_end: int = 0, local_end: int = 0):
        self.global_end = global_end
        self.local_end = local_end


class _CrossAttnCacheState:
    """Plain Python state holder for cross-attention K/V cache across FSDP forwards."""
    __slots__ = ("is_init", "k", "v")

    def __init__(self):
        self.is_init = False
        self.k = None
        self.v = None


def _slice_cond_for_block(conditional_dict: dict, current_start_frame: int,
                          num_frames_in_block: int,
                          vae_time_compression_ratio: int = 4) -> dict:
    """Return a shallow copy of conditional_dict with cond_concat /
    mouse_condition / keyboard_condition sliced for the current block.

    MG2's CausalWanModel concatenates cond_concat to x along the channel
    dim, so cond_concat must have the SAME F dim as the noisy video
    being fed in (= num_frames_in_block during autoregressive rollout).

    visual_context stays as-is (it's the first-frame CLIP embedding,
    not per-frame).

    mouse/keyboard are sampled at pixel-frame rate; slice up to the
    pixel frame corresponding to the end of the current block.
    """
    if "cond_concat" not in conditional_dict:
        return conditional_dict
    current = dict(conditional_dict)
    current["cond_concat"] = conditional_dict["cond_concat"][
        :, current_start_frame:current_start_frame + num_frames_in_block]
    # Slice mouse/keyboard up to the corresponding pixel frame boundary.
    raw_end = 1 + vae_time_compression_ratio * (
        current_start_frame + num_frames_in_block - 1)
    for k in ("mouse_condition", "keyboard_condition", "mouse_cond", "keyboard_cond"):
        if k in conditional_dict and conditional_dict[k] is not None:
            current[k] = conditional_dict[k][:, :raw_end]
    return current


class SelfForcingTrainingPipeline:
    def __init__(self,
                 denoising_step_list: List[int],
                 scheduler: SchedulerInterface,
                 generator: WanDiffusionWrapper,
                 num_frame_per_block=3,
                 independent_first_frame: bool = False,
                 same_step_across_blocks: bool = False,
                 last_step_only: bool = False,
                 num_max_frames: int = 21,
                 context_noise: int = 0,
                 frame_seq_length: Optional[int] = None,
                 vae_time_compression_ratio: int = 4,
                 use_action: bool = False,
                 denoising_step_list_first_chunk: Optional[List[int]] = None,
                 **kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]  # remove the zero timestep for inference

        # ─── First-Frame Enhancement (FFE) ───────────────────────────────
        # The 1-/2-step students spend the full 4-step schedule on chunk 0
        # and the cheap main schedule on every later chunk.  Chunk 0 anchors
        # the whole rollout (it is the only block conditioned purely on the
        # reference frame), so paying for it once buys a large quality gain
        # at negligible amortized cost.  None => one schedule throughout,
        # which is what the 4-step student uses.
        #
        # NOTE (train/inference asymmetry, kept deliberately): the main
        # `denoising_step_list` reaching this pipeline has already been
        # remapped onto the shifted flow-matching grid when
        # `warp_denoising_step: true`, whereas the first-chunk list is
        # consumed here as the raw integers from the config.  At inference
        # (see pipeline/causal_inference.py) BOTH lists are warped.  The
        # released 1-/2-step checkpoints were trained under exactly this
        # asymmetry, so we reproduce it rather than silently "fix" it: block 0
        # is masked out of the DMD gradient
        # (`gradient_mask[:, :num_frame_per_block] = False`) and the DMD
        # timestep window below is derived from the interior schedule, so the
        # first-chunk timesteps only shape the rollout that later blocks
        # condition on.  Changing this would invalidate the published numbers.
        self.denoising_step_list_first_chunk = denoising_step_list_first_chunk
        if self.denoising_step_list_first_chunk is not None:
            if self.denoising_step_list_first_chunk[-1] == 0:
                self.denoising_step_list_first_chunk = self.denoising_step_list_first_chunk[:-1]

        # Wan specific hyperparameters.
        # num_transformer_blocks: MG2 base has num_layers=30.
        self.num_transformer_blocks = 30
        # frame_seq_length is (latent_H / patch_H) * (latent_W / patch_W)
        # with patch_size=(1,2,2):
        #   - 480p (60x104 latent) -> 30 * 52 = 1560
        #   - 360p (44x80  latent) -> 22 * 40 =  880  ← MG2 native
        # Prefer to pass this explicitly from config; otherwise fall back
        # to the legacy 1560 default for back-compat with T2V Wan-1.3B configs.
        self.frame_seq_length = frame_seq_length if frame_seq_length is not None else 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.i2v = False
        self.vae_time_compression_ratio = vae_time_compression_ratio

        self.kv_cache1 = None
        self.kv_cache2 = None
        self.kv_cache_mouse = None
        self.kv_cache_keyboard = None
        self.use_action = use_action
        # When the generator is MG2 (action-conditioned), the cross-attention
        # context is CLIP visual_context of length 257, not legacy T5 text
        # embeddings of length 512.
        self._use_mg2_ctx = use_action
        self.independent_first_frame = independent_first_frame
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        # IMPORTANT: train-time KV cache is sized to the FULL rollout
        # (num_max_frames frames), regardless of local_attn_size.  This
        # mirrors SF original (Self-Forcing/pipeline/self_forcing_training.py:39).
        #
        # Why: the sliding window during training is enforced by the
        # _prepare_blockwise_causal_attn_mask FUNCTION (causal_model.py:535-540),
        # NOT by physically truncating the KV cache.  Training cache stays
        # full-size so the eviction-shift code path in causal_model.py L228
        # never triggers — that path mutates kv_cache["k"]/["v"] in-place,
        # which breaks gradient_checkpointing's recompute (the recomputed
        # forward sees a different cache state than the original forward,
        # producing a CheckpointError "saved metadata != recomputed metadata").
        #
        # Inference (pipeline/causal_inference.py:339) sizes the cache to
        # `local_attn_size * frame_seq_length` and DOES trigger eviction —
        # because at inference the cache is single-pass and has no
        # backward to recompute.  Training and inference behaviors differ;
        # the mask function is what aligns them semantically.
        self.num_max_frames = num_max_frames
        self.kv_cache_size = num_max_frames * self.frame_seq_length

        # Precompute exit_flag -> (denoised_timestep_from, denoised_timestep_to) on host
        # so inference_with_trajectory avoids per-rollout GPU argmin().item() syncs.
        self._exit_ts_table = None
        if os.environ.get("FORGEWM_DMD_OPT_NO_SYNC", "0") == "1" and len(self.denoising_step_list) > 0:
            ts_sched = self.scheduler.timesteps.detach().cpu()
            ds_list = self.denoising_step_list.detach().cpu() if isinstance(self.denoising_step_list, torch.Tensor) else torch.tensor(self.denoising_step_list)
            tbl = []
            n_ds = len(ds_list)
            for ef in range(n_ds):
                ts_from = 1000 - int(torch.argmin((ts_sched - ds_list[ef]).abs(), dim=0).item())
                if ef == n_ds - 1:
                    ts_to = 0
                else:
                    ts_to = 1000 - int(torch.argmin((ts_sched - ds_list[ef + 1]).abs(), dim=0).item())
                tbl.append((ts_from, ts_to))
            self._exit_ts_table = tbl

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            # Generate random indices
            indices = torch.randint(
                low=0,
                high=num_denoising_steps,
                size=(num_blocks,),
                device=device
            )
            # In our training, self.last_step_only is False
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        dist.broadcast(indices, src=0)  # Broadcast the random indices to all ranks
        return indices.tolist()

    def inference_with_trajectory(
            self,
            noise: torch.Tensor,
            clean_image_or_video: torch.Tensor = None, # same shape as noise
            initial_latent: Optional[torch.Tensor] = None,
            return_sim_step: bool = False,
            **conditional_dict
    ) -> torch.Tensor:
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Step 1: Initialize KV cache to all zeros
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        if self.use_action:
            self._initialize_kv_cache_mouse_and_keyboard(
                batch_size=batch_size, dtype=noise.dtype, device=noise.device
            )


        # Step 2 & 3: Cache context feature + Temporal denoising loop
        _hold_ctx = (
            fsdp_hold_unsharded(self.generator, reshard_on_exit=True)
            if os.environ.get("FORGEWM_DMD_OPT_FSDP_HOLD", "0") == "1"
            else nullcontext()
        )
        with _hold_ctx:
            current_start_frame = 0
            if initial_latent is not None: # Never met
                timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
                initial_latent = initial_latent.to(dtype=noise.dtype)
                output[:, :1] = initial_latent
                def _inner_model(m):
                    while hasattr(m, "_fsdp_wrapped_module"):
                        m = m._fsdp_wrapped_module
                    if hasattr(m, "_checkpoint_wrapped_module"):
                        m = m._checkpoint_wrapped_module
                    return m
                _inner = _inner_model(self.generator.model)
                _orig_nfpb = getattr(_inner, "num_frame_per_block", 1)
                if _orig_nfpb != 1:
                    _inner.num_frame_per_block = 1
                try:
                    with torch.no_grad():
                        self.generator(
                            noisy_image_or_video=initial_latent,
                            conditional_dict=_slice_cond_for_block(
                                conditional_dict, current_start_frame, 1,
                                self.vae_time_compression_ratio),
                            timestep=timestep * 0,
                            kv_cache=self.kv_cache1,
                            crossattn_cache=self.crossattn_cache,
                            kv_cache_mouse=self.kv_cache_mouse,
                            kv_cache_keyboard=self.kv_cache_keyboard,
                            current_start=current_start_frame * self.frame_seq_length
                        )
                finally:
                    if _orig_nfpb != 1:
                        _inner.num_frame_per_block = _orig_nfpb
                current_start_frame += 1

            # Step 3: Temporal denoising loop
            all_num_frames = [self.num_frame_per_block] * num_blocks
            if self.independent_first_frame and initial_latent is None:
                all_num_frames = [1] + all_num_frames
            num_denoising_steps = len(self.denoising_step_list)
            has_first = self.denoising_step_list_first_chunk is not None
            exit_flags = self.generate_and_sync_list(len(all_num_frames), num_denoising_steps, device=noise.device)
            if has_first:
                exit_flag_first = self.generate_and_sync_list(
                    1, len(self.denoising_step_list_first_chunk), device=noise.device)[0]
            else:
                exit_flag_first = None
            start_gradient_frame_index = num_output_frames - 21

            for block_index, current_num_frames in enumerate(all_num_frames):
                block_cond = _slice_cond_for_block(
                    conditional_dict, current_start_frame, current_num_frames,
                    self.vae_time_compression_ratio,
                )

                if True:
                    noisy_input = noise[
                        :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

                    if has_first and block_index == 0:
                        current_denoising_list = self.denoising_step_list_first_chunk
                        current_exit_flag_index = exit_flag_first
                    else:
                        current_denoising_list = self.denoising_step_list
                        current_exit_flag_index = (
                            exit_flags[0] if self.same_step_across_blocks else exit_flags[block_index])

                    # Step 3.1: Spatial denoising loop
                    for index, current_timestep in enumerate(current_denoising_list):
                        exit_flag = (index == current_exit_flag_index)
                        timestep = torch.ones(
                            [batch_size, current_num_frames],
                            device=noise.device,
                            dtype=torch.int64) * current_timestep

                        if not exit_flag:
                            with torch.no_grad():
                                _, denoised_pred = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=block_cond,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    kv_cache_mouse=self.kv_cache_mouse,
                                    kv_cache_keyboard=self.kv_cache_keyboard,
                                    current_start=current_start_frame * self.frame_seq_length
                                )
                                next_timestep = current_denoising_list[index + 1]
                                noisy_input = self.scheduler.add_noise(
                                    denoised_pred.flatten(0, 1),
                                    torch.randn_like(denoised_pred.flatten(0, 1)),
                                    next_timestep * torch.ones(
                                        [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                                ).unflatten(0, denoised_pred.shape[:2])
                        else:
                            if current_start_frame < start_gradient_frame_index:
                                with torch.no_grad():
                                    _, denoised_pred = self.generator(
                                        noisy_image_or_video=noisy_input,
                                        conditional_dict=block_cond,
                                        timestep=timestep,
                                        kv_cache=self.kv_cache1,
                                        crossattn_cache=self.crossattn_cache,
                                        kv_cache_mouse=self.kv_cache_mouse,
                                        kv_cache_keyboard=self.kv_cache_keyboard,
                                        current_start=current_start_frame * self.frame_seq_length
                                    )
                            else: # enable grad
                                _, denoised_pred = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=block_cond,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    kv_cache_mouse=self.kv_cache_mouse,
                                    kv_cache_keyboard=self.kv_cache_keyboard,
                                    current_start=current_start_frame * self.frame_seq_length
                                )
                            break

                # Step 3.2: record the model's output
                output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

                # Step 3.3: rerun with timestep zero to update the cache
                context_timestep = torch.ones_like(timestep) * self.context_noise
                denoised_pred = self.scheduler.add_noise(
                    denoised_pred.flatten(0, 1),
                    torch.randn_like(denoised_pred.flatten(0, 1)),
                    context_timestep * torch.ones(
                        [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                ).unflatten(0, denoised_pred.shape[:2])
                with torch.no_grad():
                    self.generator(
                        noisy_image_or_video=denoised_pred,
                        conditional_dict=block_cond,
                        timestep=context_timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        kv_cache_mouse=self.kv_cache_mouse,
                        kv_cache_keyboard=self.kv_cache_keyboard,
                        current_start=current_start_frame * self.frame_seq_length
                    )

                # Step 3.4: update the start and end frame indices
                current_start_frame += current_num_frames

        # Step 3.5: Return the denoised timestep
        if not self.same_step_across_blocks: # Useless, never met
            denoised_timestep_from, denoised_timestep_to = None, None
        elif self._exit_ts_table is not None:
            denoised_timestep_from, denoised_timestep_to = self._exit_ts_table[exit_flags[0]]
        elif exit_flags[0] == len(self.denoising_step_list) - 1:
            # corner case when \tau is the smallest non-zero timestep
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0] + 1].cuda()).abs(), dim=0).item()
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()

        if return_sim_step: # False
            return output, denoised_timestep_from, denoised_timestep_to, exit_flags[0] + 1

        return output, denoised_timestep_from, denoised_timestep_to

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        MG2 base: num_heads=12, head_dim=128.
        """
        no_sync = os.environ.get("FORGEWM_DMD_OPT_NO_SYNC", "0") == "1"
        kv_cache1 = []

        for _ in range(self.num_transformer_blocks):
            entry = {
                "k": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
            }
            if no_sync:
                entry["idx_state"] = _HostCacheIdx(0, 0)
            else:
                entry["global_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
                entry["local_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
            kv_cache1.append(entry)

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_kv_cache_mouse_and_keyboard(self, batch_size, dtype, device):
        no_sync = os.environ.get("FORGEWM_DMD_OPT_NO_SYNC", "0") == "1"
        kv_cache_mouse = []
        kv_cache_keyboard = []
        kv_cache_size = self.num_max_frames
        for _ in range(self.num_transformer_blocks):
            e_kbd = {
                "k": torch.zeros([batch_size, kv_cache_size, 16, 64], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 16, 64], dtype=dtype, device=device),
            }
            e_mouse = {
                "k": torch.zeros([batch_size * self.frame_seq_length, kv_cache_size, 16, 64], dtype=dtype, device=device),
                "v": torch.zeros([batch_size * self.frame_seq_length, kv_cache_size, 16, 64], dtype=dtype, device=device),
            }
            if no_sync:
                e_kbd["idx_state"] = _HostCacheIdx(0, 0)
                e_mouse["idx_state"] = _HostCacheIdx(0, 0)
            else:
                e_kbd["global_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
                e_kbd["local_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
                e_mouse["global_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
                e_mouse["local_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
            kv_cache_keyboard.append(e_kbd)
            kv_cache_mouse.append(e_mouse)
        self.kv_cache_mouse = kv_cache_mouse
        self.kv_cache_keyboard = kv_cache_keyboard

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        no_sync = os.environ.get("FORGEWM_DMD_OPT_NO_SYNC", "0") == "1"
        ctx_len = 257 if getattr(self, "_use_mg2_ctx", True) else 512
        crossattn_cache = []
        for _ in range(self.num_transformer_blocks):
            if no_sync:
                crossattn_cache.append({"state": _CrossAttnCacheState()})
            else:
                crossattn_cache.append({
                    "k": torch.zeros([batch_size, ctx_len, 12, 128], dtype=dtype, device=device),
                    "v": torch.zeros([batch_size, ctx_len, 12, 128], dtype=dtype, device=device),
                    "is_init": False
                })
        self.crossattn_cache = crossattn_cache
