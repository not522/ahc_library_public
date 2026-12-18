"""Runnable synthetic integration example; this is not a performance benchmark."""
import argparse
import hashlib
from pathlib import Path
import random

from library.tuning.session import Session


def score(x, theta, seed):
    return -(theta[0] - x[0])**2 + random.Random(seed).gauss(0, .01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--export', type=Path, required=True)
    args = parser.parse_args()
    contract = 'synthetic-quadratic-v1'
    if args.state.exists():
        session = Session.load(args.state, contract=contract)
    else:
        pool = [dict(sha256=hashlib.sha256(str(i).encode()).hexdigest(), x=[i / 7])
                for i in range(8)]
        warmup = [dict(input_sha256=p['sha256'], x=p['x'], theta=[t],
                       solver_seed=1, score=score(p['x'], [t], 1))
                  for p in pool[:4] for t in (0., .5, 1.)]
        session = Session.create(args.state, pool=pool, warmup=warmup,
                                 feature_bounds=[(0, 1)], parameter_bounds=[(0, 1)],
                                 budget=20, contract=contract)
    while session.remaining:
        for job in session.ask():
            # Replace this call with your solver and official scoring adapter.
            measured = score(job['x'], job['theta'], job['solver_seed'])
            session.tell(job['id'], measured)
    print(session.export(args.export))


if __name__ == '__main__':
    main()
