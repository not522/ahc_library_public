"""Persistent, single-writer ask/tell interface for the adopted KG search."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

from . import acquisition
from .export import export_cpp
from .model import ContextualGP, initialize


def _implementation():
    root = Path(__file__).parent
    names = ('session.py', 'model.py', 'acquisition.py', 'export.py')
    return {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}


def _vector(values, bounds, bounded=False):
    if len(values) != len(bounds) or not all(math.isfinite(v) for v in values):
        raise ValueError('invalid dimensions or nonfinite value')
    if bounded and any(not a <= v <= b for v, (a, b) in zip(values, bounds)):
        raise ValueError('theta outside bounds')


def _key(row):
    return row['input_sha256'], tuple(row['theta']), row['solver_seed']


class Session:
    """One process owns a checkpoint. Execute jobs externally; report raw scores.

    budget counts warm-up and every successful recorded solver execution.
    contract identifies the solver, scoring tools and measurement settings.
    Solver seed is fixed at 1; repeated input/theta pairs are never proposed.
    """

    @classmethod
    def create(cls, path, *, pool, warmup, feature_bounds, parameter_bounds,
               budget, contract, sign=1, seed=0, batch_size=64,
               input_candidates=128, reference_count=64):
        if Path(path).exists():
            raise FileExistsError(path)
        if not isinstance(contract, str) or not contract.strip():
            raise ValueError('solver/scoring contract identifier required')
        for bounds in (feature_bounds, parameter_bounds):
            if not bounds or any(not math.isfinite(a) or not math.isfinite(b) or a >= b
                                 for a, b in bounds):
                raise ValueError('finite increasing bounds required')
        if sign not in (-1, 1):
            raise ValueError('sign must be 1 or -1')
        if any(type(v) is not int or v < 1 for v in
               (budget, batch_size, input_candidates, reference_count)):
            raise ValueError('positive integer counts required')
        if batch_size > input_candidates or not pool or not warmup or budget < len(warmup):
            raise ValueError('invalid pool, warm-up or budget')
        contexts = {}
        for p in pool:
            if not isinstance(p['sha256'], str) or not p['sha256'] or p['sha256'] in contexts:
                raise ValueError('unique nonempty input hashes required')
            _vector(p['x'], feature_bounds)
            contexts[p['sha256']] = p['x']
        used = set()
        for r in warmup:
            if r['input_sha256'] not in contexts or list(r['x']) != list(contexts[r['input_sha256']]):
                raise ValueError('warm-up input/features do not match pool')
            _vector(r['theta'], parameter_bounds, True)
            if type(r['solver_seed']) is not int or r['solver_seed'] != 1 or not math.isfinite(r['score']):
                raise ValueError('fixed solver seed 1 and finite score required')
            if _key(r) in used:
                raise ValueError('duplicate solver execution')
            used.add(_key(r))
        if len({r['input_sha256'] for r in warmup}) < 2 or not any(
            len({tuple(r['theta']) for r in warmup if r['input_sha256'] == h}) > 1
            for h in contexts
        ):
            raise ValueError('warm-up requires multiple inputs and within-input theta variation')
        specification = initialize(warmup, feature_bounds, parameter_bounds, sign=sign)
        state = dict(version=2, solver_seed=1, implementation=_implementation(), contract=contract,
                     pool=pool, observations=warmup, specification=specification,
                     budget=budget, seed=seed, batch_size=batch_size,
                     input_candidates=input_candidates, round=0, pending=[],
                     reference=random.Random(f'reference-{seed}').sample(
                         range(len(pool)), min(reference_count, len(pool))))
        self = cls(path, state)
        self._save(exclusive=True)
        return self

    def __init__(self, path, state):
        self.path = Path(path)
        self._state = copy.deepcopy(state)
        self._revision = None

    @classmethod
    def load(cls, path, *, contract):
        raw = Path(path).read_bytes()
        state = json.loads(raw)
        if state['version'] != 2 or state['implementation'] != _implementation():
            raise ValueError('checkpoint implementation mismatch; use the original code version')
        if state['contract'] != contract:
            raise ValueError('solver/scoring contract mismatch')
        self = cls(path, state)
        self._revision = hashlib.sha256(raw).hexdigest()
        return self

    def _save(self, exclusive=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(self._state, ensure_ascii=False, allow_nan=False) + '\n').encode()
        if not exclusive and hashlib.sha256(self.path.read_bytes()).hexdigest() != self._revision:
            raise ValueError('checkpoint changed; reload before writing')
        fd, tmp = tempfile.mkstemp(prefix='.tuning-', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            if exclusive:
                os.link(tmp, self.path)
            else:
                os.replace(tmp, self.path)
            self._revision = hashlib.sha256(raw).hexdigest()
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _commit(self, state):
        old = self._state
        self._state = state
        try:
            self._save()
        except Exception:
            self._state = old
            raise

    @property
    def completed(self):
        return len(self._state['observations'])

    @property
    def remaining(self):
        return self._state['budget'] - self.completed

    def _model(self):
        model = ContextualGP(self._state['specification'])
        for row in self._state['observations']:
            model.observe(row)
        return model

    def ask(self):
        """Return persisted unfinished jobs; start a new batch only after all finish."""
        s = self._state
        if s['pending'] or not self.remaining:
            return copy.deepcopy(s['pending'])
        indices = random.Random(f"contexts-{s['seed']}-{s['round']}").sample(
            range(len(s['pool'])), min(s['input_candidates'], len(s['pool'])))
        choices = acquisition.select(
            self._model(), s['pool'], s['observations'], indices, s['reference'],
            seed=f"{s['seed']}-{s['round']}", batch_size=min(s['batch_size'], self.remaining))
        state = copy.deepcopy(s)
        for j, choice in enumerate(choices):
            p = s['pool'][choice['index']]
            state['pending'].append(dict(id=f"{s['round']}:{j}",
                input_sha256=p['sha256'], x=p['x'], theta=choice['theta'],
                solver_seed=choice['seed'], index=choice['index']))
        state['round'] += 1
        self._commit(state)
        return copy.deepcopy(state['pending'])

    def tell(self, job_id, score):
        """Record one successful execution. Invalid/failed runs must not be reported."""
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('finite raw score required')
        state = copy.deepcopy(self._state)
        jobs = [j for j in state['pending'] if j['id'] == job_id]
        if len(jobs) != 1:
            raise ValueError('unknown or already completed job')
        job = jobs[0]
        state['pending'].remove(job)
        row = {k: job[k] for k in ('input_sha256', 'x', 'theta', 'solver_seed')}
        state['observations'].append({**row, 'score': score})
        self._commit(state)

    def export(self, directory):
        """Write the completed policy as JSON and a standard-library C++17 header."""
        if self.remaining or self._state['pending']:
            raise ValueError('finish the observation budget before exporting')
        policy = self._model().policy()
        header = export_cpp(policy)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        (directory / 'policy.json').write_text(json.dumps(policy, allow_nan=False) + '\n')
        (directory / 'tuned_policy.hpp').write_text(header)
        (directory / 'provenance.json').write_text(json.dumps(dict(
            contract=self._state['contract'], implementation=self._state['implementation'],
            checkpoint_sha256=self._revision, observations=self.completed)) + '\n')
        return directory / 'tuned_policy.hpp'
