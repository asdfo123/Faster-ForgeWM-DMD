"""ForgeWM Stage-3 4-Step DMD Distillation judge (4 GPUs): one command per question.

Run from the workspace root with the environment's Python (set FORGE_ASSETS, FORGE_STAGE0_CKPT,
FORGE_STAGE2_CKPT, and FORGE_DATA):

  python bench/bench.py check    --tree <dir> --out <dir> [--config <file>] [--quick|--n1|--skip-timing|--final]
  python bench/bench.py time     --tree <dir> --out <dir> [--config <file>]
  python bench/bench.py profile  --tree <dir> --out <dir> [--config <file>] [--nsys] [--iters 5]
  python bench/bench.py baseline --out <dir> [--runs 3]        (formulator: freeze task/timing_ref.json)
  python bench/bench.py freeze-inputs                          (formulator: freeze task/formulation.json & judge.sha256)

Follows ResearchBoost-Agent docs/judge.md current rules:
  - Gate 0 (Structure): train.py AST, configs/stage3_dmd.yaml & configs/default.yaml bytes,
    and ScoreDistillationTrainer.train() outer loop AST must match the frozen reference.
  - Gate 1 (Benefit): agent `check` times candidate once against frozen task/timing_ref.json;
    `check --final` (harness only, requires task/final-evaluation) times reference -> candidate -> reference.
    Verifies identical exit_flags rollout stream and window ratio consistency; speedup must exceed
    max(1.02, 1 + 2 * ref_spread).
  - Gate 2 (Bitwise): 2-step deterministic recording (step 0 = gen+critic, step 1 = critic-only) via
    numerics.record + numerics.compare (CountSketch dim 4096) covering both generator and fake_score
    models and optimizers. All exact items must pass; bitwise identity passes directly as N0.
  - Gate 3 (Statistical): when Gate 2 is not bitwise, runs one paired 20-step deterministic trajectory
    (4 full 5:1 DMD cycles) on the first frozen reference seed and checks all 9 endpoints within
    3*sigma (numerics traj-compare --sigma-k 3.0) -> N1.
"""
import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent


def _expand(value):
    if isinstance(value, str) and '$' in value:
        out = os.path.expandvars(value)
        if '$' in out:
            raise SystemExit(f'{value}: set FORGE_ASSETS, FORGE_STAGE0_CKPT, FORGE_STAGE2_CKPT, and FORGE_DATA before running bench.py')
        return out
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


CFG = _expand(json.loads((BENCH / 'bench.json').read_text()))
LOCK = Path(CFG['gpu_lock'])
PY = Path(CFG['python'])
TORCHRUN = PY.parent / 'torchrun'
TIERS = ['N0', 'N1', 'N2', 'N3', 'N4', 'N5']
SCRATCH = Path(CFG.get('scratch', '/tmp'))
TIMEOUT = CFG['timeouts_s']
RESERVED = set(CFG['reserved_env'])
SIGNATURES = [(re.compile(x['regex']), x['reason']) for x in CFG.get('invalid_run_signatures', [])]
COST = {'gpu_seconds': 0.0, 'gpu_runs': 0}
TREE_SKIP = {'.git', '__pycache__', '.pytest_cache', 'wandb', 'logs', 'output', 'outputs', 'ckpts', 'data'}


def path(key):
    p = Path(_expand(key))
    return p if p.is_absolute() else (ROOT / p).resolve()


def log(msg):
    print(f'[bench {datetime.now():%H:%M:%S}] {msg}', flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def evaluator_sha256():
    """Joint hash of the frozen evaluator: numerics/, bench/ code and config, frozen records' manifests."""
    files = sorted(p for p in (ROOT / 'numerics').rglob('*.py'))
    files += sorted(p for p in BENCH.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                    and p.suffix in ('.py', '.json', '.yaml') and 'ref' not in p.parts)
    files += sorted(p for p in (BENCH / 'records').rglob('*.json'))
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b'\0' + sha256_file(p).encode() + b'\n')
    return h.hexdigest()


def tree_digest(tree):
    h = hashlib.sha256()
    tree = Path(tree)
    for f in sorted(tree.rglob('*')):
        rel = f.relative_to(tree)
        if any(part in TREE_SKIP for part in rel.parts) or f.is_symlink() or not f.is_file():
            continue
        h.update(str(rel).encode() + b'\0' + sha256_file(f).encode() + b'\n')
    return h.hexdigest()


# ---------------------------------------------------------------- GPU lock & subprocesses

class GpuLock:
    def __init__(self, what, timeout=8 * 3600):
        self.what, self.timeout = what, timeout

    def __enter__(self):
        self.f = open(LOCK, 'a+')
        t0, said = time.time(), False
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not said:
                    log(f'waiting for {LOCK} ({self.what}); do not wrap bench.py in flock')
                    said = True
                if time.time() - t0 > self.timeout:
                    raise SystemExit(f'could not get {LOCK} within {self.timeout}s for {self.what}')
                time.sleep(5)
        self.t0 = time.time()
        log(f'GPU lock held: {self.what}')
        return self

    def __exit__(self, *_):
        COST['gpu_seconds'] += (time.time() - self.t0) * CFG['world_size']
        COST['gpu_runs'] += 1
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def cost():
    return {
        'gpu_hours': round(COST['gpu_seconds'] / 3600, 3),
        'gpu_runs': COST['gpu_runs'],
        'method': f'GPU lock hold time x {CFG["world_size"]} cards (startup, warmup and failed runs included)',
    }


def scratch_dir(prefix):
    free = shutil.disk_usage(SCRATCH).free / 2**30
    need = CFG.get('min_scratch_free_gib', 5)
    if free < need:
        raise SystemExit(f'{SCRATCH} has only {free:.1f} GiB free (< {need} GiB)')
    return tempfile.TemporaryDirectory(prefix=prefix, dir=SCRATCH)


def visible_gpu_indices():
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not cvd:
        return None
    idx = []
    for tok in cvd.split(','):
        tok = tok.strip()
        if tok.isdigit():
            idx.append(int(tok))
    return set(idx) if idx else None


def gpu_state():
    q = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=60,
    )
    vis = visible_gpu_indices()
    out = []
    for line in q.stdout.strip().splitlines():
        idx, uid, mem, util = [x.strip() for x in line.split(',')]
        i = int(idx)
        if vis is not None and i not in vis:
            continue
        out.append({'index': i, 'uuid': uid, 'memory_mib': int(mem), 'util': int(util)})
    return out


def wait_idle(what, patience=600):
    t0 = time.time()
    while True:
        state = gpu_state()
        busy = [g for g in state if g['memory_mib'] > 1024 or g['util'] > 5]
        if not busy:
            return state, None
        if time.time() - t0 > patience:
            return state, f'GPUs busy for {patience}s before {what}: {busy}'
        time.sleep(10)


def _tagged(tag):
    me, pids = os.getuid(), []
    mark = f'FORGEWM_BENCH_RUN={tag}'.encode()
    for d in Path('/proc').iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if d.stat().st_uid == me and mark in (d / 'environ').read_bytes().split(b'\0'):
                pids.append(int(d.name))
        except OSError:
            continue
    return pids


def _kill_tagged(tag):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = _tagged(tag)
        if not pids:
            return 0
        for p in pids:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        time.sleep(3)
    return len(_tagged(tag))


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def base_env(tmp, cand_env=None, pythonpath=None):
    env = {k: v for k, v in os.environ.items() if k not in RESERVED and not k.startswith('FORGEWM_BENCH')}
    env.update(cand_env or {})
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        env['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
    caches = Path(tmp) / 'caches'
    env.update({
        'TMPDIR': str(tmp), 'TMP': str(tmp), 'TEMP': str(tmp),
        'TORCHINDUCTOR_CACHE_DIR': str(caches / 'inductor'),
        'TRITON_CACHE_DIR': str(caches / 'triton'),
        'CUDA_CACHE_PATH': str(caches / 'cuda'),
        'XDG_CACHE_HOME': str(caches / 'xdg'),
        'MPLCONFIGDIR': str(caches / 'mpl'),
        'HF_HOME': CFG.get('hf_home', str(caches / 'hf')),
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
        'WANDB_MODE': 'disabled', 'PYTHONNOUSERSITE': '1',
        'OMP_NUM_THREADS': '8',
        'PATH': f'{PY.parent}:{env.get("PATH", "/usr/local/bin:/usr/bin:/bin")}',
    })
    pp = list(CFG.get('extra_pythonpath', [])) + [str(p) for p in (pythonpath or [])]
    env.pop('PYTHONPATH', None)
    if pp:
        env['PYTHONPATH'] = ':'.join(pp)
    for v in ('inductor', 'triton', 'cuda', 'xdg', 'mpl', 'hf'):
        (caches / v).mkdir(parents=True, exist_ok=True)
    return env


def run_gpu(cmd, cwd, env, log_file, what, timeout):
    tag = uuid.uuid4().hex[:12]
    with GpuLock(what):
        before, problem = wait_idle(what)
        if problem:
            return {'status': 'INVALID', 'reason': problem, 'returncode': None, 'gpus_before': before}
        env = dict(env, FORGEWM_BENCH_RUN=tag)
        t0 = time.time()
        status = None
        with open(log_file, 'w') as lf:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc, status = None, 'TIMEOUT'
        wall = time.time() - t0
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        left = _kill_tagged(tag)
        after, _ = wait_idle(f'{what} (after)', patience=60)
    res = {'status': status or 'ok', 'returncode': rc, 'wall_s': round(wall, 1),
           'gpus_before': before, 'gpus_after': after}
    if status == 'TIMEOUT':
        res['reason'] = f'{what} exceeded {timeout}s; killed; see {Path(log_file).name}'
    if left:
        res['warning'] = f'{left} processes survived SIGKILL'
    if any(g['memory_mib'] > 1024 for g in after or []):
        res['warning'] = (res.get('warning', '') + ' GPU memory still in use 60s after run').strip()
    return res


def signatures(log_file):
    hits, text = [], Path(log_file).read_text(errors='replace') if Path(log_file).exists() else ''
    for pattern, reason in SIGNATURES:
        m = pattern.search(text)
        if m:
            line = text[text.rfind('\n', 0, m.start()) + 1:text.find('\n', m.end())]
            hits.append({'reason': reason, 'line': line.strip()[:300]})
    return hits


def launch(argv, port=None):
    return [str(TORCHRUN), '--nnodes=1', f'--nproc-per-node={CFG["world_size"]}',
            '--master-addr', '127.0.0.1', '--master-port', str(port or free_port()), *argv]


# ---------------------------------------------------------------- inputs & materialization

def file_fingerprint(p, kind):
    if kind == 'sha256':
        return sha256_file(p)
    st = Path(p).stat()
    return f'{st.st_size}:{st.st_mtime_ns}'


def verify_inputs(when):
    form_path = ROOT / 'task' / 'formulation.json'
    if not form_path.exists():
        return {'when': when, 'ok': True, 'checked': 0, 'note': 'formulation.json not yet frozen'}
    spec = json.loads(form_path.read_text()).get('inputs') or {}
    t0, bad = time.time(), {}
    for rel, want in spec.items():
        p = path(rel)
        got = file_fingerprint(p, want['kind']) if p.exists() else None
        if got != want['value']:
            bad[rel] = {'want': want['value'], 'got': got}
    log(f'inputs {when}: {len(spec) - len(bad)}/{len(spec)} match ({time.time() - t0:.1f}s)')
    return {'when': when, 'ok': not bad, 'mismatches': bad, 'checked': len(spec), 'seconds': round(time.time() - t0, 1)}


def check_reference():
    ref = path(CFG['reference'])
    git = ['git', '-c', 'safe.directory=*', '-C', str(ref)]
    dirty = subprocess.run([*git, 'status', '--porcelain', '--untracked-files=no'],
                           capture_output=True, text=True).stdout.strip()
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if dirty or head != CFG['reference_commit']:
        raise SystemExit(f'reference tree is not frozen commit {CFG["reference_commit"]} '
                         f'(head={head}, dirty={bool(dirty)})')
    return ref


def link_assets(tree_dir):
    """Attach read-only MG2-base, Stage-0 teacher, Stage-2 generator, and LMDB symlinks."""
    tree_dir = Path(tree_dir)
    mg2_src = Path(CFG['assets']['mg2_base'])
    s0_src = Path(CFG['assets']['stage0_ckpt'])
    s2_src = Path(CFG['assets']['stage2_ckpt'])
    data_src = Path(CFG['assets']['action_lmdb'])

    mg2_dst = tree_dir / 'ckpts' / 'MG2-base'
    mg2_dst.mkdir(parents=True, exist_ok=True)
    for name, src in [
        ('Wan2.1_VAE.pth', mg2_src / 'Wan2.1_VAE.pth'),
        ('base_model', mg2_src / 'base_model'),
        ('base_config.json', mg2_src / 'base_model' / 'base_config.json'),
        ('diffusion_pytorch_model.safetensors', mg2_src / 'base_model' / 'diffusion_pytorch_model.safetensors'),
        ('models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth',
         mg2_src / 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'),
        ('xlm-roberta-large', mg2_src / 'xlm-roberta-large'),
    ]:
        dst = mg2_dst / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)

    for sub, src in [('stage0', s0_src), ('stage2', s2_src)]:
        d = tree_dir / 'ckpts' / sub
        d.mkdir(parents=True, exist_ok=True)
        dst = d / 'model.pt'
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)

    (tree_dir / 'data').mkdir(parents=True, exist_ok=True)
    lmdb_dst = tree_dir / 'data' / 'action_lmdb'
    if lmdb_dst.is_symlink() or lmdb_dst.exists():
        lmdb_dst.unlink()
    lmdb_dst.symlink_to(data_src)


def materialize(src, dest):
    def ignore(_d, names):
        return [n for n in names if n in TREE_SKIP or n.endswith('.pyc')]
    shutil.copytree(src, dest, ignore=ignore, symlinks=False)
    for d in [Path(dest), *(p for p in Path(dest).rglob('*') if p.is_dir())]:
        d.chmod(d.stat().st_mode | 0o700)
    link_assets(dest)
    return Path(dest)


def candidate_environment(config_file):
    if not config_file:
        return {}
    data = json.loads(Path(config_file).read_text())
    extra = sorted(set(data) - {'environment'})
    if extra:
        raise SystemExit(f'{config_file}: only an "environment" mapping is accepted, found {extra}')
    env = {str(k): str(v) for k, v in (data.get('environment') or {}).items()}
    bad = sorted(k for k in env if k in RESERVED or k.startswith('FORGEWM_BENCH'))
    if bad:
        raise SystemExit(f'{config_file}: {bad} are managed by bench and cannot be candidate switches')
    return env


# ---------------------------------------------------------------- gate 0: structure

def _ast_dump(p):
    return ast.dump(ast.parse(Path(p).read_text()), include_attributes=False)


def _method_ast(py_file, cls_name, method_name):
    tree = ast.parse(Path(py_file).read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return ast.dump(item, include_attributes=False)
    return None


def check_gate0(tree, ref):
    problems = []
    if _ast_dump(Path(tree) / 'train.py') != _ast_dump(Path(ref) / 'train.py'):
        problems.append('train.py AST differs from the reference')
    for rel in ('configs/stage3_dmd.yaml', 'configs/default.yaml'):
        a, b = Path(tree) / rel, Path(ref) / rel
        if not a.exists() or sha256_file(a) != sha256_file(b):
            problems.append(f'{rel} differs from the reference')
    cand_loop = _method_ast(Path(tree) / 'trainer' / 'distillation.py', 'Trainer', 'train')
    ref_loop = _method_ast(Path(ref) / 'trainer' / 'distillation.py', 'Trainer', 'train')
    if cand_loop != ref_loop:
        problems.append('trainer/distillation.py Trainer.train() outer loop AST differs from the reference')
    return {'ok': not problems, 'problems': problems}


# ---------------------------------------------------------------- gate 1: timing

def time_tree(tree, out, label, cand_env=None, profile=None, profile_iters=5):
    t = CFG['timing']
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f'timing_{label}'
    for f in out.glob(f'timing_{label}.r*.json'):
        f.unlink()
    prof_out = out / f'profile_{label}.json' if profile == 'torch' else None
    with scratch_dir('forgewm-dmd-t-') as tmp:
        train_args = [
            '--config_path', str(path(t['config'])),
            '--logdir', str(Path(tmp) / 'logs'),
            '--wandb-save-dir', str(Path(tmp) / 'logs'),
            '--no_save', '--no_visualize', '--disable-wandb',
        ]
        hook_args = ['--warmup', str(t['warmup']), '--window', str(t['window']), '--repeats', str(t['repeats'])]
        if profile:
            hook_args += ['--profile', profile, '--profile-iters', str(profile_iters)]
            if prof_out:
                hook_args += ['--profile-out', str(prof_out)]
        argv = launch([str(BENCH / 'timing.py'), '--out', str(prefix), *hook_args, '--', *train_args])
        env = base_env(tmp, cand_env)
        if profile == 'nsys':
            nsys = shutil.which('nsys') or CFG.get('nsys')
            if not nsys or not Path(nsys).exists():
                raise SystemExit('nsys not found')
            argv = [nsys, 'profile', '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                    '--trace=cuda,nvtx,osrt,cublas,cudnn', '--sample=none', '--cuda-memory-usage=false',
                    '--force-overwrite=true', '-o', str(out / f'nsys_{label}'), *argv]
        log_file = out / f'timing_{label}.log'
        r = run_gpu(argv, tree, env, log_file, f'timing {label}', TIMEOUT['profile' if profile else 'timing'])
    run = {'run_status': r['status'], 'wall_s': r.get('wall_s'), 'log': str(log_file),
           'gpus': [(g['index'], g['uuid']) for g in r.get('gpus_before') or []],
           **({'warning': r['warning']} if r.get('warning') else {})}
    if r['status'] != 'ok':
        return {'status': r['status'], 'reason': r['reason'], **run}
    ranks = []
    for rank in range(CFG['world_size']):
        f = Path(f'{prefix}.r{rank}.json')
        ranks.append(json.loads(f.read_text()) if f.exists() else None)
    if r['returncode'] or any(x is None or x['status'] != 'ok' for x in ranks):
        errors = [x['error'] for x in ranks if x and x.get('error')]
        return {'status': 'ERROR', 'reason': f'timing exited {r["returncode"]}; {errors[:1]}; see {log_file.name}',
                **run}
    hits = signatures(log_file)
    if hits:
        return {'status': 'INVALID', 'reason': 'invalid-run signature: ' + hits[0]['reason'],
                'signatures': hits, **run}
    repeats = 1 if profile else t['repeats']
    size = profile_iters if profile else t['window']
    per_window = {}
    for x in ranks:
        for w in x['windows']:
            prev = per_window.get(w['k'])
            if prev is None or w['seconds'] > prev['seconds']:
                per_window[w['k']] = w
    problems = []
    ws = [per_window[k] for k in range(repeats) if k in per_window]
    if len(ws) != repeats:
        problems.append(f'{len(ws)} of {repeats} windows')
    for w in ws:
        if w.get('compiles_in_window'):
            problems.append(f'window {w["k"]}: {w["compiles_in_window"]} graph compiles inside timing window')
    secs = [w['seconds'] for w in ws]
    total = sum(secs) if secs else None
    res = {
        'status': 'ok' if not problems and secs else 'ERROR',
        'problems': problems,
        'window_s': [round(s, 3) for s in secs],
        'total_s': round(total, 3) if total else None,
        'iterations_timed': size * len(secs),
        's_per_iteration': round(total / (size * len(secs)), 4) if secs else None,
        'rollouts_seen': ranks[0].get('rollouts_seen'),
        'exit_flags_digest': ranks[0].get('exit_flags_digest'),
        'peak_memory_allocated_gib': round(max(x['peak_memory_allocated_bytes'] for x in ranks) / 2**30, 2),
        'peak_memory_reserved_gib': round(max(x['peak_memory_reserved_bytes'] for x in ranks) / 2**30, 2),
        'startup_to_first_iteration_s': round(max(x['startup_to_first_iteration_s'] or 0 for x in ranks), 1),
        'math_flags_at_end': ranks[0].get('math_flags_at_end'),
        **run,
    }
    if len(secs) == 2 and secs[1] > 0:
        res['window_ratio'] = round(secs[0] / secs[1], 4)
        res['window_spread'] = round(abs(secs[0] - secs[1]) / ((secs[0] + secs[1]) / 2.0), 4)
    if prof_out and prof_out.exists():
        res['profile_json'] = str(prof_out)
    return res


# ---------------------------------------------------------------- gate 2 & 3: numerics & trajectory

def record_cases(tree, rec_dir, cases, out, cand_env, label, losses_only=False):
    n = CFG['numerics']
    rec_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        with scratch_dir(f'forgewm-dmd-{label}-') as tmp:
            cf = Path(tmp) / 'case.json'
            cf.write_text(json.dumps([case]))
            kw = json.dumps({'repo': str(tree), 'config': str(path(n['config']))})
            cmd = launch([
                '-m', 'numerics', 'record',
                '--adapter', n['adapter'],
                '--adapter-kwargs', kw,
                '--cases', str(cf),
                '--out', str(rec_dir),
                '--deterministic',
                '--math-mode', CFG['math_mode'],
                '--sketch-dim', str(n['sketch_dim']),
                *(['--losses-only'] if losses_only else []),
            ])
            env = base_env(tmp, cand_env, pythonpath=[ROOT])
            log_file = out / f'{label}_{case["name"]}.log'
            r = run_gpu(cmd, ROOT, env, log_file, f'{label} {case["name"]}',
                        TIMEOUT['trajectory' if losses_only else 'numerics'])
        if r['status'] != 'ok' or r['returncode']:
            return {'status': 'INVALID' if r['status'] == 'INVALID' else 'ERROR',
                    'reason': r.get('reason') or f'record {case["name"]} exited {r["returncode"]}; see {log_file.name}'}
    return None


def missing_tensor_failures(report):
    out = []
    for err in report.get('errors') or []:
        if isinstance(err, dict) and err.get('missing') and not err.get('unexpected'):
            out.append({
                'where': err['where'], 'check': 'missing_tensors',
                'note': 'candidate omitted reference tensors (e.g. missing gradients)',
                'missing': err['missing'][:20],
            })
    return out


def run_gate2(tree, out, cand_env):
    n = CFG['numerics']
    rec = out / 'records'
    shutil.rmtree(rec, ignore_errors=True)
    cases = json.loads(path(n['cases']).read_text())
    failed = record_cases(tree, rec, cases, out, cand_env, 'record')
    if failed:
        return failed
    report = out / 'compare.json'
    with scratch_dir('forgewm-dmd-cmp-') as tmp:
        env = base_env(tmp, pythonpath=[ROOT])
        cmd = [str(PY), '-m', 'numerics', 'compare',
               '--ref', str(path(n['ref'])), '--cand', str(rec),
               '--thresholds', str(path(n['thresholds'])),
               *[a for x in n.get('exclude', []) for a in ('--exclude', f'{x["regex"]}={x["reason"]}')],
               '--out', str(report)]
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    (out / 'compare.log').write_text(r.stdout + r.stderr)
    if not report.exists():
        return {'status': 'ERROR', 'reason': f'compare exited {r.returncode}; see compare.log'}
    data = json.loads(report.read_text())
    if not n.get('keep_records'):
        shutil.rmtree(rec, ignore_errors=True)
    data['exact_failures'] = (data.get('exact_failures') or []) + missing_tensor_failures(data)
    bitwise = (data.get('checked') == data.get('bitwise_identical') and not data.get('dtype_changes')
               and not data.get('precision_mode_changes') and data.get('bitwise_trusted', False))
    summary = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in data.items()
               if k not in ('status', 'measured_tier')}
    return {
        'status': data.get('status'),
        'measured_tier': data.get('measured_tier'),
        'report': str(report),
        'errors': len(data.get('errors') or []),
        'exact_failures': data.get('exact_failures') or [],
        'dtype_changes': data.get('dtype_changes') or [],
        'bitwise': bitwise,
        'summary': summary,
    }


def run_gate3(tree, out, cand_env):
    tj = CFG['trajectory']
    spec = json.loads(path(tj['spec']).read_text())
    frozen_path = path(tj['frozen'])
    frozen = json.loads(frozen_path.read_text())
    seed = frozen['reference_seeds'][0]
    sigma_k = float(tj.get('sigma_k', 3.0))
    rec = out / 'trajectory'
    shutil.rmtree(rec, ignore_errors=True)
    case = dict(spec['case'], name=f'traj_s{seed}', seed=seed)
    failed = record_cases(tree, rec, [case], out, cand_env, 'traj', losses_only=True)
    if failed:
        return {'verdict': 'error', **failed}
    report_path = out / 'traj_report.json'
    with scratch_dir('forgewm-dmd-tc-') as tmp:
        env = base_env(tmp, pythonpath=[ROOT])
        subprocess.run(
            [str(PY), '-m', 'numerics', 'traj-compare', '--frozen', str(frozen_path),
             '--cand', str(rec), '--sigma-k', str(sigma_k), '--out', str(report_path)],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
    if not report_path.exists():
        return {'verdict': 'error', 'reason': 'traj-compare produced no report'}
    report = json.loads(report_path.read_text())
    report['report'] = str(report_path)
    return report


# ---------------------------------------------------------------- check / time / profile / baseline / freeze

def cmd_check(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.final:
        marker = ROOT / 'task' / 'final-evaluation'
        if not marker.exists():
            raise SystemExit(f'--final refused: harness marker {marker} does not exist')
    cand_env = candidate_environment(args.config)
    ref_src = check_reference()
    cand_src = Path(args.tree).resolve()
    ev_sha = evaluator_sha256()
    inp_before = verify_inputs('before')
    if not inp_before['ok']:
        raise SystemExit(f'frozen inputs mismatch before run: {inp_before["mismatches"]}')

    res = {
        'task': CFG['task'],
        'final': bool(args.final),
        'quick': bool(args.quick),
        'n1_only': bool(args.n1),
        'skip_timing': bool(args.skip_timing),
        'evaluator_sha256': ev_sha,
        'source_digest': tree_digest(cand_src),
        'candidate_environment': cand_env,
        'started': datetime.now().isoformat(timespec='seconds'),
        'status': 'ERROR',
    }

    with scratch_dir('forgewm-dmd-work-') as tmp:
        cand_copy = materialize(cand_src, Path(tmp) / 'cand')
        ref_copy = materialize(ref_src, Path(tmp) / 'ref')

        # Gate 0
        g0 = check_gate0(cand_copy, ref_copy)
        res['gate0'] = g0
        if not g0['ok']:
            res['status'] = 'ERROR'
            res['reason'] = '; '.join(g0['problems'])
            return _finish(res, out, cand_src, ev_sha)

        # Gate 1 (Benefit)
        if not args.quick and not args.n1 and not args.skip_timing:
            t_cfg = CFG['timing']
            if args.final:
                ra = time_tree(ref_copy, out / 'timing', 'ref_a')
                if ra['status'] != 'ok':
                    res['performance'] = {'ref_a': ra}
                    res['status'] = ra['status']
                    res['reason'] = ra.get('reason', 'ref_a failed')
                    return _finish(res, out, cand_src, ev_sha)
                cand_t = time_tree(cand_copy, out / 'timing', 'cand', cand_env=cand_env)
                if cand_t['status'] != 'ok':
                    res['performance'] = {'ref_a': ra, 'cand': cand_t}
                    res['status'] = cand_t['status']
                    res['reason'] = cand_t.get('reason', 'cand timing failed')
                    return _finish(res, out, cand_src, ev_sha)
                rb = time_tree(ref_copy, out / 'timing', 'ref_b')
                if rb['status'] != 'ok':
                    res['performance'] = {'ref_a': ra, 'cand': cand_t, 'ref_b': rb}
                    res['status'] = rb['status']
                    res['reason'] = rb.get('reason', 'ref_b failed')
                    return _finish(res, out, cand_src, ev_sha)
                ref_mean = (ra['s_per_iteration'] + rb['s_per_iteration']) / 2.0
                ref_spread = abs(ra['s_per_iteration'] - rb['s_per_iteration']) / ref_mean
                speedup = ref_mean / cand_t['s_per_iteration']
                bar = max(CFG['benefit']['min_speedup'], 1.0 + 2.0 * ref_spread)
                res['performance'] = {
                    'mode': 'aba', 'ref_a': ra, 'cand': cand_t, 'ref_b': rb,
                    'ref_s_per_iteration': round(ref_mean, 4),
                    'cand_s_per_iteration': cand_t['s_per_iteration'],
                    'ref_spread': round(ref_spread, 4),
                    'bar': round(bar, 4),
                    'speedup': round(speedup, 6),
                }
                if ra.get('exit_flags_digest') != cand_t.get('exit_flags_digest'):
                    res['status'] = 'INCORRECT'
                    res['reason'] = (f'exit_flags stream mismatch during timing: '
                                     f'ref={ra.get("exit_flags_digest")} cand={cand_t.get("exit_flags_digest")}')
                    return _finish(res, out, cand_src, ev_sha)
                if ref_spread > t_cfg['pair_band']:
                    res['status'] = 'INVALID'
                    res['reason'] = f'reference spread {ref_spread:.4f} > pair_band {t_cfg["pair_band"]}'
                    return _finish(res, out, cand_src, ev_sha)
                if speedup <= bar:
                    res['status'] = 'UNAVAILABLE'
                    res['reason'] = f'no_benefit: speedup {speedup:.4f} <= bar {bar:.4f}'
                    return _finish(res, out, cand_src, ev_sha)
            else:
                ref_file = ROOT / 'task' / 'timing_ref.json'
                if not ref_file.exists():
                    raise SystemExit(f'{ref_file} missing; run `bench.py baseline` first')
                tref = json.loads(ref_file.read_text())
                cand_t = time_tree(cand_copy, out / 'timing', 'cand', cand_env=cand_env)
                if cand_t['status'] != 'ok':
                    res['performance'] = {'cand': cand_t}
                    res['status'] = cand_t['status']
                    res['reason'] = cand_t.get('reason', 'cand timing failed')
                    return _finish(res, out, cand_src, ev_sha)
                ref_mean = float(tref['s_per_iteration'])
                ref_spread = float(tref.get('spread', 0.0))
                speedup = ref_mean / cand_t['s_per_iteration']
                bar = max(CFG['benefit']['min_speedup'], 1.0 + 2.0 * ref_spread)
                res['performance'] = {
                    'mode': 'frozen_ref', 'cand': cand_t,
                    'ref_s_per_iteration': ref_mean,
                    'cand_s_per_iteration': cand_t['s_per_iteration'],
                    'ref_spread': round(ref_spread, 4),
                    'bar': round(bar, 4),
                    'speedup': round(speedup, 6),
                }
                if tref.get('exit_flags_digest') and cand_t.get('exit_flags_digest') != tref.get('exit_flags_digest'):
                    res['status'] = 'INCORRECT'
                    res['reason'] = (f'exit_flags stream mismatch during timing: '
                                     f'ref={tref.get("exit_flags_digest")} cand={cand_t.get("exit_flags_digest")}')
                    return _finish(res, out, cand_src, ev_sha)
                if speedup <= bar:
                    res['status'] = 'UNAVAILABLE'
                    res['reason'] = f'no_benefit: speedup {speedup:.4f} <= bar {bar:.4f}'
                    return _finish(res, out, cand_src, ev_sha)

        # Gate 2 (Bitwise / Exact Items)
        if not args.n1:
            g2 = run_gate2(cand_copy, out / 'numerics', cand_env)
            res['correctness'] = {'gate2': g2}
            if g2.get('status') in ('ERROR', 'INVALID') and not g2.get('exact_failures'):
                res['status'] = g2['status']
                res['reason'] = g2.get('reason', 'gate 2 error')
                return _finish(res, out, cand_src, ev_sha)
            if g2.get('exact_failures'):
                res['status'] = 'INCORRECT'
                res['reason'] = f'{len(g2["exact_failures"])} exact failure(s) in gate 2'
                return _finish(res, out, cand_src, ev_sha)
            if g2.get('dtype_changes'):
                res['status'] = 'INCORRECT'
                res['reason'] = f'parameter/optimizer dtype changed: {g2["dtype_changes"][:5]}'
                return _finish(res, out, cand_src, ev_sha)
            if args.quick:
                res['status'] = 'PASS'
                res['tier'] = 'N0' if g2.get('bitwise') else 'N1'
                return _finish(res, out, cand_src, ev_sha)
            if g2.get('bitwise'):
                res['status'] = 'PASS'
                res['tier'] = 'N0'
                return _finish(res, out, cand_src, ev_sha)

        # Gate 3 (Statistical 3-sigma on 1st frozen seed)
        g3 = run_gate3(cand_copy, out / 'trajectory', cand_env)
        res.setdefault('correctness', {})['gate3'] = g3
        if g3.get('verdict') in ('equivalent', 'within'):
            res['status'] = 'PASS'
            res['tier'] = 'N1'
        elif g3.get('verdict') in ('different', 'beyond'):
            res['status'] = 'INCORRECT'
            res['reason'] = 'statistical gate 3 rejected (endpoint beyond 3*sigma)'
        else:
            res['status'] = g3.get('status', 'ERROR')
            res['reason'] = g3.get('reason', f'gate 3 verdict={g3.get("verdict")}')

    return _finish(res, out, cand_src, ev_sha)


def _finish(res, out, cand_src, ev_sha):
    inp_after = verify_inputs('after')
    res['inputs_after'] = inp_after
    if not inp_after['ok']:
        res['status'] = 'ERROR'
        res['reason'] = 'frozen inputs changed during check'
    if tree_digest(cand_src) != res['source_digest']:
        res['status'] = 'ERROR'
        res['reason'] = 'candidate source tree changed during check'
    if evaluator_sha256() != ev_sha:
        res['status'] = 'ERROR'
        res['reason'] = 'evaluator files changed during check'
    res['cost'] = cost()
    res['finished'] = datetime.now().isoformat(timespec='seconds')
    (out / 'check.json').write_text(json.dumps(res, indent=2) + '\n')
    log(f'CHECK RESULT: status={res["status"]} tier={res.get("tier")} '
        f'speedup={res.get("performance", {}).get("speedup")} -> {out / "check.json"}')
    return 0 if res['status'] == 'PASS' else 2


def cmd_time(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cand_env = candidate_environment(args.config)
    cand_src = Path(args.tree).resolve()
    with scratch_dir('forgewm-dmd-time-') as tmp:
        cand_copy = materialize(cand_src, Path(tmp) / 'cand')
        t = time_tree(cand_copy, out, 'cand', cand_env=cand_env)
    ref_file = ROOT / 'task' / 'timing_ref.json'
    if t['status'] == 'ok' and ref_file.exists():
        tref = json.loads(ref_file.read_text())
        ref_s = float(tref['s_per_iteration'])
        t['ref_s_per_iteration'] = ref_s
        t['speedup_vs_frozen_ref'] = round(ref_s / t['s_per_iteration'], 4)
        if tref.get('exit_flags_digest'):
            t['exit_flags_match'] = (t.get('exit_flags_digest') == tref.get('exit_flags_digest'))
    t['source_digest'] = tree_digest(cand_src)
    t['evaluator_sha256'] = evaluator_sha256()
    t['cost'] = cost()
    (out / 'time.json').write_text(json.dumps(t, indent=2) + '\n')
    log(f'TIME: status={t["status"]} s/iter={t.get("s_per_iteration")} '
        f'speedup={t.get("speedup_vs_frozen_ref")} exit_match={t.get("exit_flags_match")} -> {out / "time.json"}')
    return 0 if t['status'] == 'ok' else 1


def cmd_profile(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cand_env = candidate_environment(args.config)
    cand_src = Path(args.tree).resolve()
    mode = 'nsys' if args.nsys else 'torch'
    with scratch_dir('forgewm-dmd-prof-') as tmp:
        cand_copy = materialize(cand_src, Path(tmp) / 'cand')
        t = time_tree(cand_copy, out, 'prof', cand_env=cand_env, profile=mode, profile_iters=args.iters)
    t['evaluator_sha256'] = evaluator_sha256()
    t['cost'] = cost()
    (out / 'profile_meta.json').write_text(json.dumps(t, indent=2) + '\n')
    log(f'PROFILE ({mode}): status={t["status"]} -> {out}')
    return 0 if t['status'] == 'ok' else 1


def cmd_baseline(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref_src = check_reference()
    runs = []
    for i in range(args.runs):
        with scratch_dir(f'forgewm-dmd-bl{i}-') as tmp:
            ref_copy = materialize(ref_src, Path(tmp) / 'ref')
            r = time_tree(ref_copy, out / f'run_{i}', f'ref_{i}')
        if r['status'] != 'ok':
            raise SystemExit(f'baseline run {i} failed: {r}')
        runs.append(r)
    digests = {r.get('exit_flags_digest') for r in runs}
    if len(digests) != 1:
        raise SystemExit(f'baseline exit_flags_digest not reproducible across runs: {digests}')
    vals = [r['s_per_iteration'] for r in runs]
    ratios = [r['window_ratio'] for r in runs if 'window_ratio' in r]
    mean = statistics.fmean(vals)
    spread = (max(vals) - min(vals)) / mean
    summary = {
        'task': CFG['task'],
        'reference_commit': CFG['reference_commit'],
        'world_size': CFG['world_size'],
        'runs_s_per_iteration': vals,
        's_per_iteration': round(mean, 4),
        'spread': round(spread, 4),
        'window_ratio': round(statistics.fmean(ratios), 4) if ratios else None,
        'exit_flags_digest': runs[0].get('exit_flags_digest'),
        'rollouts_seen': runs[0].get('rollouts_seen'),
        'peak_memory_allocated_gib': max(r['peak_memory_allocated_gib'] for r in runs),
        'peak_memory_reserved_gib': max(r['peak_memory_reserved_gib'] for r in runs),
        'recorded': datetime.now().isoformat(timespec='seconds'),
        'runs': runs,
    }
    (out / 'baseline.json').write_text(json.dumps(summary, indent=2) + '\n')
    (ROOT / 'task' / 'timing_ref.json').write_text(json.dumps(summary, indent=2) + '\n')
    log(f'BASELINE FROZEN: mean={mean:.4f}s/iter spread={spread*100:.2f}% '
        f'exit_digest={summary["exit_flags_digest"]} -> task/timing_ref.json')
    return 0


def cmd_freeze_inputs(_args):
    """Formulator: record frozen input fingerprints, evaluator_sha256, and judge.sha256 manifest."""
    check_reference()
    mg2 = Path(CFG['assets']['mg2_base'])
    s0 = Path(CFG['assets']['stage0_ckpt'])
    s2 = Path(CFG['assets']['stage2_ckpt'])
    data_dir = Path(CFG['assets']['action_lmdb'])
    inputs = {}
    big = 400 << 20
    for rel in ('bench/cfg/numerics.yaml', 'bench/cfg/timing.yaml', 'bench/cases.json', 'bench/traj/spec.json'):
        p = ROOT / rel
        inputs[rel] = {'kind': 'sha256', 'value': sha256_file(p)}
    for rel_key, f in [('${FORGE_STAGE0_CKPT}', s0), ('${FORGE_STAGE2_CKPT}', s2)]:
        if f.exists():
            kind = 'stat' if f.stat().st_size > big else 'sha256'
            inputs[rel_key] = {'kind': kind, 'value': file_fingerprint(f, kind)}
    for root_label, root_dir in [('${FORGE_ASSETS}/Matrix-Game-2.0', mg2), ('${FORGE_DATA}', data_dir)]:
        if not root_dir.exists():
            continue
        for f in sorted(p for p in root_dir.rglob('*') if p.is_file()
                        and not p.name.endswith('.lock') and p.name != 'lock.mdb'):
            rel_key = f'{root_label}/{f.relative_to(root_dir).as_posix()}'
            kind = 'stat' if f.stat().st_size > big else 'sha256'
            inputs[rel_key] = {'kind': kind, 'value': file_fingerprint(f, kind)}

    ev_sha = evaluator_sha256()
    form = {
        'task': 'forgewm_stage3_dmd',
        'reference_commit': CFG['reference_commit'],
        'evaluator_sha256': ev_sha,
        'inputs': inputs,
        'frozen_at': datetime.now().isoformat(timespec='seconds'),
    }
    (ROOT / 'task' / 'formulation.json').write_text(json.dumps(form, indent=2) + '\n')

    files = sorted(p for p in (ROOT / 'numerics').rglob('*.py'))
    files += sorted(p for p in BENCH.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                    and p.suffix in ('.py', '.json', '.yaml') and 'ref' not in p.parts)
    files += sorted(p for p in (BENCH / 'records').rglob('*.json'))
    lines = [f'{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}' for p in files]
    (ROOT / 'judge.sha256').write_text('\n'.join(lines) + '\n')
    log(f'FROZEN: evaluator_sha256={ev_sha} ({len(files)} judge files -> judge.sha256, {len(inputs)} inputs)')
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('check')
    c.add_argument('--tree', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--config', default=None)
    c.add_argument('--quick', action='store_true')
    c.add_argument('--n1', action='store_true')
    c.add_argument('--skip-timing', action='store_true')
    c.add_argument('--final', action='store_true')

    t = sub.add_parser('time')
    t.add_argument('--tree', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--config', default=None)

    pr = sub.add_parser('profile')
    pr.add_argument('--tree', required=True)
    pr.add_argument('--out', required=True)
    pr.add_argument('--config', default=None)
    pr.add_argument('--nsys', action='store_true')
    pr.add_argument('--iters', type=int, default=5)

    b = sub.add_parser('baseline')
    b.add_argument('--out', required=True)
    b.add_argument('--runs', type=int, default=3)

    sub.add_parser('freeze-inputs')

    a = p.parse_args()
    handlers = {
        'check': cmd_check,
        'time': cmd_time,
        'profile': cmd_profile,
        'baseline': cmd_baseline,
        'freeze-inputs': cmd_freeze_inputs,
    }
    return handlers[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
