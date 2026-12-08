"""Run ForgeWM Stage-3 DMD train.py unmodified and time steady-state training iterations.

Hooks ONLY the critic optimizer step (which runs exactly once at the end of every Stage-3 DMD
iteration, whether generator+critic or critic-only), plus wraps SelfForcingTrainingPipeline.generate_and_sync_list
to record the exact rollout exit_flags digest across warmup and timed windows so timing runs verify
identical stochastic rollout work between reference and candidate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time

import torch
import torch.distributed as dist


class StopTiming(BaseException):
    """Unwinds runpy once the last timed window completes."""


def kill_descendants():
    me = os.getpid()
    kids = []
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            st = (d / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(st[1]) == me:
                kids.append(int(d.name))
        except OSError:
            continue
    for pid in kids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _compile_count():
    try:
        from torch._dynamo.utils import counters
        return int(counters.get('frames', {}).get('ok', 0))
    except Exception:
        return 0


def _categorize_kernel(name):
    lo = name.lower()
    if any(k in lo for k in ('nccl', 'allgather', 'reducescatter', 'allreduce', 'broadcast')):
        return 'comm_nccl'
    if any(k in lo for k in ('flash', 'fmha', 'sdpa', 'attention', 'attn')):
        return 'attention'
    if any(k in lo for k in ('gemm', 'cutlass', 'cublas', 'nvjet', 'sgemm', 'hgemm', 'bf16', 'matmul')):
        return 'gemm'
    if any(k in lo for k in ('conv', 'cudnn', 'implicit_convolve', 'wgrad', 'dgrad')):
        return 'conv'
    if 'triton' in lo:
        return 'triton'
    if any(k in lo for k in ('norm', 'rms', 'layernorm', 'groupnorm')):
        return 'norm'
    if any(k in lo for k in ('adam', 'fused_adam', 'multi_tensor', 'foreach')):
        return 'optimizer'
    if any(k in lo for k in ('copy', 'cat', 'memcpy', 'memset', 'transpose', 'permute', 'slice')):
        return 'memory_copy'
    if any(k in lo for k in ('elementwise', 'vectorized', 'silu', 'gelu', 'mul', 'add', 'sub', 'div', 'cast')):
        return 'elementwise'
    return 'other'


class StepTimer:
    def __init__(self, warmup, window, repeats, profile=None, profile_out=None):
        self.warmup, self.window, self.repeats = warmup, window, repeats
        self.profile = profile
        self.profile_out = profile_out
        self.it = -1
        self.t0 = time.perf_counter()
        self.first_iter_s = None
        self.edges = {}
        self.last = warmup + window * repeats - 1
        self.nvtx_open = False
        self.prof_ctx = None
        self.prof_summary = None
        self.exit_flags_log = []

    def _close_nvtx(self):
        if self.nvtx_open:
            torch.cuda.nvtx.range_pop()
            self.nvtx_open = False

    def _open_nvtx(self):
        if self.profile == 'nsys' and self.it + 1 >= self.warmup and self.it + 1 <= self.last:
            torch.cuda.nvtx.range_push(f'iter_{self.it + 1}')
            self.nvtx_open = True

    def __call__(self, *_):
        self.it += 1
        self._close_nvtx()
        if self.it == 0:
            torch.cuda.synchronize()
            self.first_iter_s = time.perf_counter() - self.t0
        if self.it == self.warmup - 1 or (self.it >= self.warmup and (self.it - self.warmup + 1) % self.window == 0):
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()
            now, wall = time.perf_counter(), time.time()
            compiles = _compile_count()
            edge = 0 if self.it == self.warmup - 1 else (self.it - self.warmup + 1) // self.window
            self.edges[edge] = (now, wall, compiles)
            if self.profile == 'nsys':
                if edge == 0:
                    torch.cuda.cudart().cudaProfilerStart()
                else:
                    torch.cuda.cudart().cudaProfilerStop()
                    raise StopTiming()
            elif self.profile == 'torch':
                if edge == 0:
                    self.prof_ctx = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False,
                    )
                    self.prof_ctx.__enter__()
                else:
                    if self.prof_ctx is not None:
                        self.prof_ctx.__exit__(None, None, None)
                        self._save_torch_profile()
                    raise StopTiming()
            if self.it == self.last:
                raise StopTiming()
        self._open_nvtx()

    def _save_torch_profile(self):
        cat_us, total_us, top = {}, 0.0, []
        for e in self.prof_ctx.key_averages():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            cu = getattr(e, 'self_device_time_total', 0.0) or getattr(e, 'self_cuda_time_total', 0.0)
            if cu > 0:
                total_us += cu
                c = _categorize_kernel(e.key)
                cat_us[c] = cat_us.get(c, 0.0) + cu
                top.append({
                    'cuda_ms': round(cu / 1000.0, 2),
                    'count': int(e.count),
                    'category': c,
                    'kernel': e.key[:160],
                })
        top.sort(key=lambda x: -x['cuda_ms'])
        self.prof_summary = {
            'total_cuda_ms': round(total_us / 1000.0, 2),
            'categories_ms': {k: round(v / 1000.0, 2) for k, v in sorted(cat_us.items(), key=lambda x: -x[1])},
            'categories_pct': {k: round(v / max(total_us, 1.0) * 100.0, 2)
                               for k, v in sorted(cat_us.items(), key=lambda x: -x[1])},
            'top30_kernels': top[:30],
        }
        if self.profile_out:
            Path(self.profile_out).write_text(json.dumps(self.prof_summary, indent=2) + '\n')

    def exit_flags_digest(self):
        h = hashlib.sha256(json.dumps(self.exit_flags_log).encode())
        return h.hexdigest()[:24]

    def report(self):
        windows = []
        for k in range(self.repeats):
            if k not in self.edges or k + 1 not in self.edges:
                continue
            a, b = self.edges[k], self.edges[k + 1]
            windows.append({
                'k': k,
                'iterations': self.window,
                'seconds': b[0] - a[0],
                'wall_start': a[1],
                'wall_end': b[1],
                'compiles_in_window': b[2] - a[2],
            })
        return windows


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: timing.py [options] -- <train.py arguments>')
    split = sys.argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='output prefix; writes <prefix>.r<rank>.json')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--entry', default='train.py')
    parser.add_argument('--profile', choices=('torch', 'nsys'), default=None)
    parser.add_argument('--profile-iters', type=int, default=5)
    parser.add_argument('--profile-out', default=None)
    args = parser.parse_args(sys.argv[1:split])
    train_argv = sys.argv[split + 1:]

    window = args.profile_iters if args.profile else args.window
    repeats = 1 if args.profile else args.repeats
    timer = StepTimer(args.warmup, window, repeats, profile=args.profile, profile_out=args.profile_out)

    entry = Path(args.entry).resolve()
    sys.path.insert(0, str(entry.parent))

    # Hook critic_optimizer.step() only (runs once at the end of every Stage-3 DMD iteration)
    # and observe SelfForcingTrainingPipeline.generate_and_sync_list for exit_flags work parity.
    from trainer.distillation import Trainer as _DMDTrainer
    from pipeline.self_forcing_training import SelfForcingTrainingPipeline as _SFPipe

    _orig_init = _DMDTrainer.__init__
    _orig_sync = _SFPipe.generate_and_sync_list
    _hook_handles = []

    def _wrapped_init(self_trainer, *a, **kw):
        _orig_init(self_trainer, *a, **kw)
        _hook_handles.append(self_trainer.critic_optimizer.register_step_post_hook(timer))

    def _wrapped_sync(self_pipe, *a, **kw):
        flags = _orig_sync(self_pipe, *a, **kw)
        timer.exit_flags_log.append([int(x) for x in flags])
        return flags

    _DMDTrainer.__init__ = _wrapped_init
    _SFPipe.generate_and_sync_list = _wrapped_sync

    sys.argv = [str(entry), *train_argv]
    rank = int(os.environ.get('RANK', '0'))
    status, error = 'incomplete', None
    try:
        runpy.run_path(str(entry), run_name='__main__')
    except StopTiming:
        status = 'ok'
    except BaseException as exc:
        status, error = 'error', f'{type(exc).__name__}: {exc}'
    finally:
        for h in _hook_handles:
            h.remove()
        _DMDTrainer.__init__ = _orig_init
        _SFPipe.generate_and_sync_list = _orig_sync

    result = {
        'status': status,
        'error': error,
        'rank': rank,
        'world_size': int(os.environ.get('WORLD_SIZE', '1')),
        'warmup': args.warmup,
        'window': window,
        'repeats': repeats,
        'profile': args.profile,
        'iterations_seen': timer.it + 1,
        'rollouts_seen': len(timer.exit_flags_log),
        'exit_flags_digest': timer.exit_flags_digest(),
        'startup_to_first_iteration_s': timer.first_iter_s,
        'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_memory_reserved_bytes': torch.cuda.max_memory_reserved(),
        'windows': timer.report() if status == 'ok' else [],
        'train_argv': train_argv,
        'math_flags_at_end': {
            'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn.allow_tf32': torch.backends.cudnn.allow_tf32,
        },
    }
    Path(f'{args.out}.r{rank}.json').write_text(json.dumps(result, indent=1) + '\n')
    sys.stdout.flush()
    sys.stderr.flush()
    kill_descendants()
    os._exit(0 if status == 'ok' else 1)


if __name__ == '__main__':
    main()
