"""Select one fresh parameter vector per input and rank by knowledge gradient."""
import itertools
import math
import random

from . import model as cs
from .model import dot, solve
from .export import predict


def measurement(model, input_id, x, theta):
    """Standardized measurement mean, variance, and Cov(weights, measurement)."""
    weights, chol = model.posterior()
    n, total, target = model.groups.get(input_id, (0, [0.] * model.dimension, 0.))
    noise, tau = model.spec['noise'], model.spec['input_variance']
    shrink = tau / (noise + n * tau)
    effective = [p - shrink * s for p, s in zip(model.basis(x, theta), total)]
    cross = solve(chol, effective)
    variance = dot(effective, cross) + noise + noise * shrink
    return dot(effective, weights) + shrink * target, variance, cross


def expected_max(lines):
    """Exact E[max_i(a_i+b_i Z)] for Z~N(0,1), using its upper envelope."""
    unique = {}
    for a, b in lines:
        unique[b] = max(a, unique.get(b, -math.inf))
    hull = []
    starts = []
    for b, a in sorted(unique.items()):
        start = -math.inf
        while hull:
            aa, bb = hull[-1]
            start = (aa - a) / (b - bb)
            if start > starts[-1]: break
            hull.pop()
            starts.pop()
        if not hull: start = -math.inf
        hull.append((a, b))
        starts.append(start)
    def cdf(z): return .5 * (1 + math.erf(z / math.sqrt(2)))
    def pdf(z): return math.exp(-z*z/2) / math.sqrt(2*math.pi)
    return sum(a*(cdf(hi)-cdf(lo)) + b*(pdf(lo)-pdf(hi))
               for (a,b),lo,hi in zip(hull,starts,starts[1:]+[math.inf]))


def knowledge_gradient(model, measurement_info, reference_features):
    """Expected increase of best posterior means, averaged over reference x.

Finite decision sets approximate the runtime continuous optimizer. Observation
noise enters the fantasy distribution, not the latent decision values.
"""
    _, variance, cross = measurement_info
    weights = model.posterior()[0][model.offset:]
    shift = [v / math.sqrt(variance) for v in cross[model.offset:]]
    values = []
    for features in reference_features:
        means = [dot(p, weights) for p in features]
        lines = [(a, dot(p, shift)) for a, p in zip(means, features)]
        values.append(max(0., expected_max(lines) - max(means)))
    return sum(values)/len(values)


def select(model, pool, observations, indices, reference, *, seed,
           batch_size=64, extra_candidates=0):
    if batch_size < 1 or extra_candidates != 0:
        raise ValueError('positive batch size and zero extras required')
    if len(set(indices)) != len(indices) or not reference:
        raise ValueError('unique eligible inputs and nonempty reference required')
    if any(r['solver_seed'] != 1 for r in observations):
        raise ValueError('solver seed must be 1')
    used = {(r['input_sha256'], tuple(r['theta'])) for r in observations}
    if len(used) != len(observations):
        raise ValueError('repeated input/theta observation')
    grid = list(itertools.product(*[(a, (a+b)/2, b)
                                   for a, b in model.spec['parameter_bounds']]))
    policy = model.policy()
    refs = []
    for i in reference:
        x = pool[i]['x']
        points = grid + [predict(policy, x)]
        refs.append([model.basis(x, t)[model.offset:] for t in points])
    result = []
    for i in indices:
        context = pool[i]
        points, features = cs.candidates(model, context['x'], random.Random(f'candidates-{seed}-{i}'))
        fresh = [(t, f) for t, f in zip(points, features)
                 if (context['sha256'], tuple(t)) not in used]
        if not fresh:
            raise ValueError('no unobserved candidate; cannot spend budget on duplicates')
        pf = tuple(zip(*fresh))
        theta = cs.propose(model, context['x'], random.Random(f'ts-{seed}-{i}'),
                           points_and_features=pf)
        value = knowledge_gradient(
            model, measurement(model, context['sha256'], context['x'], theta), refs)
        result.append(dict(index=i, theta=theta, seed=1, value=value, repeat=False))
    result.sort(key=lambda v: v['value'], reverse=True)
    return result[:batch_size]
