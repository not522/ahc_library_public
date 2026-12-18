"""Finite-basis contextual GP with marginal Gaussian input effects.

Single observations survive: input effects have finite variance rather than
being unrestricted intercepts removed by centering. All scores are raw solver
observations. Sufficient statistics support unequal observations per input.
"""
import math
import statistics


def kernel(a, b, length):
    return math.exp(-0.5 * sum(((x - y) ** 2 for x, y in zip(a, b))) / (length * length))


def factor(matrix):
    n = len(matrix)
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = matrix[i][j] - sum((chol[i][k] * chol[j][k] for k in range(j)))
            if i == j:
                if s <= 0:
                    raise ValueError('covariance is not positive definite')
                chol[i][j] = math.sqrt(s)
            else:
                chol[i][j] = s / chol[j][j]
    return chol


def forward(chol, b):
    out = []
    for i, v in enumerate(b):
        out.append((v - sum((chol[i][j] * out[j] for j in range(i)))) / chol[i][i])
    return out


def solve(chol, b):
    return backward(chol, forward(chol, b))


def backward(chol, out):
    for i in range(len(out) - 1, -1, -1):
        out[i] = (out[i] - sum((chol[j][i] * out[j] for j in range(i + 1, len(out))))) / chol[i][i]
    return out


def normalize(x, bounds):
    if len(x) != len(bounds) or not all((math.isfinite(v) for v in x)):
        raise ValueError('invalid features')
    return [(v - a) / (b - a) for (v, (a, b)) in zip(x, bounds)]


def cover(points, count):
    def distance(p, q):
        return sum((a - b) ** 2 for a, b in zip(p, q))

    chosen = [list(points[0])]
    distances = [distance(p, chosen[0]) for p in points]
    while len(chosen) < min(count, len(points)):
        i = max(range(len(points)), key=distances.__getitem__)
        if distances[i] < 1e-20:
            break
        chosen.append(list(points[i]))
        distances = [min(d, distance(p, chosen[-1])) for d, p in zip(distances, points)]
    return chosen


class ContextualGP:
    def __init__(self, specification):
        self.spec = specification
        self.offset = 1 + len(specification['input_centers'])
        self.dimension = self.offset + len(specification['centers'])
        n = self.dimension
        self.matrix = [[float(i == j) for j in range(n)] for i in range(n)]
        self.rhs = [0.0] * n
        self.groups = {}
        self.count = 0
        self.quadratic = 0.0
        self.cholesky = None
        self.weights = None

    def basis(self, x, theta):
        s = self.spec
        nx = normalize(x, s['feature_bounds'])
        z = nx + normalize(theta, s['parameter_bounds'])
        intercept = [10.0] + [10 * kernel(nx, c, s['length']) for c in s['input_centers']]
        return intercept + [kernel(z, c, s['length']) for c in s['centers']]

    def observe(self, row):
        s = self.spec
        phi = self.basis(row['x'], row['theta'])
        y = (s['sign'] * row['score'] - s['mean']) / s['scale']
        if not all((math.isfinite(v) for v in phi + [y])):
            raise ValueError('nonfinite observation')
        noise = s['noise']
        tau = s['input_variance']
        n = self.dimension
        (count, total, target) = self.groups.get(row['input_sha256'], (0, [0.0] * n, 0.0))
        updated = [a + b for a, b in zip(total, phi)]
        new_target = target + y
        # Undo this input's old intercept correction, then apply the new one.
        old = tau / (noise * (noise + count * tau))
        new = tau / (noise * (noise + (count + 1) * tau))
        for i in range(n):
            self.rhs[i] += phi[i] * y / noise + old * total[i] * target - new * updated[i] * new_target
            for j in range(i + 1):
                self.matrix[i][j] += (phi[i] * phi[j] / noise + old * total[i] * total[j]
                                      - new * updated[i] * updated[j])
        self.quadratic += y * y / noise + old * target * target - new * new_target * new_target
        self.groups[row['input_sha256']] = (count + 1, updated, new_target)
        self.count += 1
        self.cholesky = None
        self.weights = None

    def posterior(self):
        if self.cholesky is None:
            # factor reads only the lower triangle.
            self.cholesky = factor(self.matrix)
            self.weights = solve(self.cholesky, self.rhs)
        return (self.weights, self.cholesky)

    def nll(self):
        (weights, chol) = self.posterior()
        s = self.spec
        noise = s['noise']
        logdet = sum((n - 1) * math.log(noise) + math.log(noise + n * s['input_variance'])
                     for n, _, _ in self.groups.values())
        logdet += 2 * sum((math.log(chol[i][i]) for i in range(self.dimension)))
        return 0.5 * (logdet + self.quadratic - sum((a * b for a, b in zip(self.rhs, weights))))

    def policy(self):
        (weights, _) = self.posterior()
        s = self.spec
        # Input-only terms cancel when comparing parameters for the same input.
        return dict(kind='shared_basis_gp', feature_bounds=s['feature_bounds'],
                    parameter_bounds=s['parameter_bounds'], centers=s['centers'],
                    weights=weights[self.offset:], length=s['length'], observations=self.count)

    def draw(self, rng):
        (weights, chol) = self.posterior()
        delta = [rng.gauss(0, 1) for _ in weights]
        backward(chol, delta)
        return [a + b for a, b in zip(weights, delta)][self.offset:]


def initialize(observations, feature_bounds, parameter_bounds, *, sign=1):
    if not observations:
        raise ValueError('warm-up required')
    groups = {}
    for r in observations:
        groups.setdefault(r['input_sha256'], []).append(sign * r['score'])
    residual = [v - statistics.mean(vs) for vs in groups.values() for v in vs]
    scale = max(statistics.pstdev(residual), 1e-12)
    inputs = [normalize(r['x'], feature_bounds) for r in observations]
    joint = [x + normalize(r['theta'], parameter_bounds) for x, r in zip(inputs, observations)]
    spec = dict(feature_bounds=feature_bounds, parameter_bounds=parameter_bounds, sign=sign,
                input_centers=cover(inputs, 16), centers=cover(joint, 32),
                mean=statistics.mean(sign * r['score'] for r in observations),
                scale=scale, length=0.5)
    choices = []
    for noise in (0.1, 1.0, 10.0):
        for tau in (1.0, 10.0, 100.0):
            model = ContextualGP({**spec, 'noise': noise, 'input_variance': tau})
            for row in observations:
                model.observe(row)
            choices.append(dict(noise=noise, input_variance=tau, nll=model.nll()))
    best = min(choices, key=lambda v: v['nll'])
    return {**spec, 'noise': best['noise'], 'input_variance': best['input_variance'], 'selection': choices}


def candidates(model, x, rng, count=128):
    s = model.spec
    points = [[rng.uniform(a, b) for a, b in s['parameter_bounds']] for _ in range(count)]
    nx = normalize(x, s['feature_bounds'])
    joint = [nx + normalize(t, s['parameter_bounds']) for t in points]
    features = [[kernel(z, c, s['length']) for c in s['centers']] for z in joint]
    return (points, features)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)))


def propose(model, x, rng, *, points_and_features=None):
    (points, features) = points_and_features or candidates(model, x, rng)
    weights = model.draw(rng)
    return points[max(range(len(points)), key=lambda i: dot(features[i], weights))]
