"""numerics adapter for ForgeWM Stage-3 4-Step DMD Distillation (trainer/distillation.py).

build() constructs the candidate/reference tree's own ScoreDistillationTrainer from the frozen config,
exactly as train.py main() does (with config.seed overridden to the case's non-zero seed so that
multi-seed trajectories sample distinct rollout exit_flags, noise, and timestep streams).

step() runs ONE real iteration of ScoreDistillationTrainer.train() without patching upstream code:
- Sets config.total_train_steps = trainer.step + 1 (with no_save=True) so train() completes the full
  iteration (generator+critic when step % dfake_gen_update_ratio == 0, else critic-only) and exits
  cleanly at the top of the next loop without touching gradients or extra batches;
- Feed wraps trainer.dataloader to allow the exact expected number of batches (2 on gen+critic steps,
  1 on critic-only steps) and records exact batch SHA-256 digests;
- Instance-level wrappers around model.generator_loss, model.critic_loss, model.generator.clip_grad_norm_,
  model.fake_score.clip_grad_norm_, and SelfForcingTrainingPipeline.generate_and_sync_list capture exact
  losses, grad norms, DMD gradient norms, rollout exit_flags, and conditioning statistics.
"""
import multiprocessing
try:
    multiprocessing.set_start_method('fork', force=True)
except RuntimeError:
    pass

import gc
import hashlib
import importlib
import json
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

from numerics.adapter import Adapter, Objects

WRAPPER_PREFIXES = ('_fsdp_wrapped_module.', '_checkpoint_wrapped_module.', '_orig_mod.')
FLASH_FUNCS = (
    'flash_attn_varlen_func', 'flash_attn_func',
    'flash_attn_qkvpacked_func', 'flash_attn_kvpacked_func',
    'flash_attn_varlen_qkvpacked_func', 'flash_attn_varlen_kvpacked_func',
)
GEN_ONLY_KEYS = ('generator_loss', 'generator_grad_norm', 'dmdtrain_gradient_norm')


def _tensor_digest(t):
    if isinstance(t, torch.Tensor):
        b = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(b).hexdigest()[:16]
    return hashlib.sha256(repr(t).encode()).hexdigest()[:16]


def _batch_digest(batch):
    h = hashlib.sha256()
    if 'prompts' in batch:
        h.update(json.dumps(list(batch['prompts']), ensure_ascii=False).encode())
    for k in ('clean_latent', 'mouse_condition', 'keyboard_condition'):
        if k in batch:
            h.update(k.encode() + b':' + _tensor_digest(batch[k]).encode() + b'\n')
    return h.hexdigest()[:24]


class Feed:
    """Stands in for trainer.dataloader: passes through the trainer's deterministic loader,
    allows at most `allow` batches per step, and records exact content digests."""

    def __init__(self, it):
        self.it = it
        self.allow = 0
        self.digests = []
        self.shapes = {}

    def __iter__(self):
        return self

    def __next__(self):
        if self.allow <= 0:
            raise RuntimeError('dataloader requested more batches than expected in one training step')
        self.allow -= 1
        batch = next(self.it)
        self.digests.append(_batch_digest(batch))
        self.shapes = {
            k: list(batch[k].shape)
            for k in ('clean_latent', 'mouse_condition', 'keyboard_condition')
            if k in batch and isinstance(batch[k], torch.Tensor)
        }
        return batch


def force_deterministic_flash_attn():
    for name in ('flash_attn', 'flash_attn.flash_attn_interface', 'flash_attn_interface'):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        for fn in FLASH_FUNCS:
            f = getattr(mod, fn, None)
            if f is None or getattr(f, '_bench_deterministic', False):
                continue

            def wrapped(*args, _f=f, **kwargs):
                kwargs['deterministic'] = True
                return _f(*args, **kwargs)
            wrapped._bench_deterministic = True
            setattr(mod, fn, wrapped)


def isolate_third_party_random():
    """Keep Triton / Inductor cache-filename randomness out of Python's global random stream."""
    sys_rng = random.SystemRandom()
    for mod_name in ('triton.runtime.cache', 'torch._inductor.codecache'):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, 'random'):
            mod.random = sys_rng


_orig_init_process_group = dist.init_process_group


def _init_once(*args, **kwargs):
    if dist.is_initialized():
        return None
    return _orig_init_process_group(*args, **kwargs)


class ForgeWMDMDAdapter(Adapter):
    name = 'forgewm_stage3_dmd'

    def __init__(self, repo, config):
        self.repo = Path(repo).resolve()
        self.config_path = str(Path(config).resolve())
        self.trainer = None
        self.feed = None
        self._last = {}
        self._last_gen = {}

    def build(self, seed, golden=False):
        if golden:
            raise SystemExit('ForgeWM Stage-3 DMD trains under FSDP bf16 mixed precision; no fp64 golden record')
        self._release()
        os.chdir(self.repo)
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        isolate_third_party_random()
        if torch.are_deterministic_algorithms_enabled():
            force_deterministic_flash_attn()
        dist.init_process_group = _init_once

        from omegaconf import OmegaConf
        from trainer import ScoreDistillationTrainer

        config = OmegaConf.load(self.config_path)
        default_config = OmegaConf.load('configs/default.yaml')
        config = OmegaConf.merge(default_config, config)
        config.no_save = True
        config.no_visualize = True
        config.config_name = os.path.basename(self.config_path).split('.')[0]
        config.logdir = ''
        config.wandb_save_dir = ''
        config.disable_wandb = True
        # Ensure non-zero seed matches the case seed (upstream seed==0 draws a random seed!)
        config.seed = int(seed) if int(seed) != 0 else 42
        assert config.trainer == 'score_distillation', config.trainer

        self.trainer = ScoreDistillationTrainer(config)
        self.feed = Feed(self.trainer.dataloader)
        self.trainer.dataloader = self.feed
        self._gen_params = [p for p in self.trainer.model.generator.parameters() if p.requires_grad]
        self._critic_params = [p for p in self.trainer.model.fake_score.parameters() if p.requires_grad]
        with torch.no_grad():
            self._gen_init = [p.detach().float().clone() for p in self._gen_params]
            self._critic_init = [p.detach().float().clone() for p in self._critic_params]
        self._last_gen = {}

    def _release(self):
        if self.trainer is not None:
            self._gen_params = None
            self._critic_params = None
            self._gen_init = None
            self._critic_init = None
            self.trainer = None
            self.feed = None
            self._last_gen = {}
            gc.collect()
            torch.cuda.empty_cache()

    def objects(self):
        m = self.trainer.model
        return Objects(
            models={'generator': m.generator, 'fake_score': m.fake_score},
            optimizers={'generator': self.trainer.generator_optimizer, 'critic': self.trainer.critic_optimizer},
            sync={'generator': 'local', 'fake_score': 'local'},
            count_forwards=False,
        )

    def phases(self):
        return ['train']

    def set_phase(self, phase, step):
        pass

    def batch(self, step, rank):
        return None

    def step(self, step, batch):
        t = self.trainer
        ratio = int(t.config.dfake_gen_update_ratio)
        expect_gen = (int(t.step) % ratio == 0)
        expected_batches = 2 if expect_gen else 1

        self.feed.allow = expected_batches
        self.feed.digests = []
        self.feed.shapes = {}

        captured = {
            'gen_loss_calls': 0,
            'critic_loss_calls': 0,
            'exit_flags': [],
            'scalars': {},
            'shapes': {},
        }

        orig_gen_loss = t.model.generator_loss
        orig_critic_loss = t.model.critic_loss
        orig_gen_clip = t.model.generator.clip_grad_norm_
        orig_critic_clip = t.model.fake_score.clip_grad_norm_

        from pipeline.self_forcing_training import SelfForcingTrainingPipeline
        orig_gen_sync = SelfForcingTrainingPipeline.generate_and_sync_list

        def obs_gen_sync(pipe_self, *args, **kwargs):
            flags = orig_gen_sync(pipe_self, *args, **kwargs)
            captured['exit_flags'].append([int(x) for x in flags])
            return flags

        def _capture_cond(prefix, cond):
            if not isinstance(cond, dict):
                return
            if 'cond_concat' in cond and isinstance(cond['cond_concat'], torch.Tensor):
                cc = cond['cond_concat'].detach().float()
                captured['shapes'][f'{prefix}_cond_concat'] = list(cc.shape)
                captured['scalars'][f'{prefix}_cond_concat_mean'] = cc.mean()
                captured['scalars'][f'{prefix}_cond_concat_std'] = cc.std()
            if 'visual_context' in cond and isinstance(cond['visual_context'], torch.Tensor):
                vc = cond['visual_context'].detach().float()
                captured['shapes'][f'{prefix}_visual_context'] = list(vc.shape)
                captured['scalars'][f'{prefix}_visual_context_mean'] = vc.mean()
                captured['scalars'][f'{prefix}_visual_context_std'] = vc.std()

        def obs_gen_loss(*args, **kwargs):
            captured['gen_loss_calls'] += 1
            cond = kwargs.get('conditional_dict') or (args[1] if len(args) > 1 else {})
            _capture_cond('gen', cond)
            loss, log_dict = orig_gen_loss(*args, **kwargs)
            captured['scalars']['generator_loss'] = loss.detach().float().reshape(())
            if isinstance(log_dict, dict) and 'dmdtrain_gradient_norm' in log_dict:
                v = log_dict['dmdtrain_gradient_norm']
                captured['scalars']['dmdtrain_gradient_norm'] = (
                    v.detach().float().reshape(()) if isinstance(v, torch.Tensor)
                    else torch.tensor(float(v), dtype=torch.float32)
                )
            return loss, log_dict

        def obs_critic_loss(*args, **kwargs):
            captured['critic_loss_calls'] += 1
            cond = kwargs.get('conditional_dict') or (args[1] if len(args) > 1 else {})
            _capture_cond('critic', cond)
            loss, log_dict = orig_critic_loss(*args, **kwargs)
            captured['scalars']['critic_loss'] = loss.detach().float().reshape(())
            return loss, log_dict

        def obs_gen_clip(*args, **kwargs):
            gn = orig_gen_clip(*args, **kwargs)
            captured['scalars']['generator_grad_norm'] = (
                gn.detach().float().reshape(()) if isinstance(gn, torch.Tensor)
                else torch.tensor(float(gn), dtype=torch.float32)
            )
            return gn

        def obs_critic_clip(*args, **kwargs):
            gn = orig_critic_clip(*args, **kwargs)
            captured['scalars']['critic_grad_norm'] = (
                gn.detach().float().reshape(()) if isinstance(gn, torch.Tensor)
                else torch.tensor(float(gn), dtype=torch.float32)
            )
            return gn

        t.model.generator_loss = obs_gen_loss
        t.model.critic_loss = obs_critic_loss
        t.model.generator.clip_grad_norm_ = obs_gen_clip
        t.model.fake_score.clip_grad_norm_ = obs_critic_clip
        SelfForcingTrainingPipeline.generate_and_sync_list = obs_gen_sync

        prev_total = getattr(t.config, 'total_train_steps', None)
        t.config.total_train_steps = int(t.step) + 1
        try:
            t.train()
        finally:
            t.config.total_train_steps = prev_total
            t.model.generator_loss = orig_gen_loss
            t.model.critic_loss = orig_critic_loss
            t.model.generator.clip_grad_norm_ = orig_gen_clip
            t.model.fake_score.clip_grad_norm_ = orig_critic_clip
            SelfForcingTrainingPipeline.generate_and_sync_list = orig_gen_sync

        if self.feed.allow != 0:
            raise RuntimeError(f'step consumed {expected_batches - self.feed.allow} batches, expected {expected_batches}')
        if captured['gen_loss_calls'] != (1 if expect_gen else 0):
            raise RuntimeError(f'generator_loss called {captured["gen_loss_calls"]} times, expected {1 if expect_gen else 0}')
        if captured['critic_loss_calls'] != 1:
            raise RuntimeError(f'critic_loss called {captured["critic_loss_calls"]} times, expected 1')

        # Repeat-forward latest generator scalars on critic-only steps so trajectory windows average evenly.
        if expect_gen:
            for k in GEN_ONLY_KEYS:
                if k in captured['scalars']:
                    self._last_gen[k] = captured['scalars'][k].detach().clone()
        for k, v in self._last_gen.items():
            captured['scalars'][f'last_gen/{k}'] = v.detach().clone()

        # Global FSDP-sharded parameter L2 displacements from step 0 for both generator and critic.
        with torch.no_grad():
            g_sq = torch.zeros((), device=t.device, dtype=torch.float64)
            for p, p0 in zip(self._gen_params, self._gen_init):
                g_sq += (p.detach().float() - p0).double().pow(2).sum()
            c_sq = torch.zeros((), device=t.device, dtype=torch.float64)
            for p, p0 in zip(self._critic_params, self._critic_init):
                c_sq += (p.detach().float() - p0).double().pow(2).sum()
            if dist.is_initialized():
                dist.all_reduce(g_sq, op=dist.ReduceOp.SUM)
                dist.all_reduce(c_sq, op=dist.ReduceOp.SUM)
            captured['scalars']['gen_param_disp_l2'] = g_sq.sqrt().float().reshape(())
            captured['scalars']['critic_param_disp_l2'] = c_sq.sqrt().float().reshape(())

        self._last = {
            'batch_digest': ','.join(self.feed.digests),
            'batch_shapes': json.dumps(self.feed.shapes, sort_keys=True),
            'cond_shapes': json.dumps(captured['shapes'], sort_keys=True),
            'gen_loss_calls': captured['gen_loss_calls'],
            'critic_loss_calls': captured['critic_loss_calls'],
            'exit_flags': json.dumps(captured['exit_flags']),
        }
        return captured['scalars']

    def invariants(self):
        t = self.trainer
        return {
            'trainer.step': int(t.step),
            'max_grad_norm_generator': float(t.max_grad_norm_generator),
            'max_grad_norm_critic': float(t.max_grad_norm_critic),
            'dfake_gen_update_ratio': int(t.config.dfake_gen_update_ratio),
            'gen_loss_calls': self._last.get('gen_loss_calls'),
            'critic_loss_calls': self._last.get('critic_loss_calls'),
            'exit_flags': self._last.get('exit_flags', '[]'),
            'batch_digest': self._last.get('batch_digest', ''),
            'batch_shapes': self._last.get('batch_shapes', ''),
            'cond_shapes': self._last.get('cond_shapes', ''),
        }

    def canonical(self, kind, name, tensor):
        for p in WRAPPER_PREFIXES:
            name = name.replace(p, '')
        return {name: tensor}

    def save_state(self, path):
        raise NotImplementedError('cases start cleanly from the frozen Stage-2/Stage-0 checkpoints')

    def load_state(self, path):
        raise NotImplementedError('cases start cleanly from the frozen Stage-2/Stage-0 checkpoints')
