"""Optimize the learned mean in Python and generate the same search in C++17."""
import itertools

from .model import kernel, normalize


def value(policy, x, theta):
    z = normalize(x, policy['feature_bounds']) + list(theta)
    return sum(w * kernel(z, c, policy['length'])
               for w, c in zip(policy['weights'], policy['centers']))


def predict(policy, x):
    dimensions = len(policy['parameter_bounds'])
    grid = itertools.product((0., .5, 1.), repeat=dimensions)
    best = max(grid, key=lambda t: value(policy, x, t))
    score = value(policy, x, best)
    for step in (.25, .125, .0625, .03125):
        for axis in range(dimensions):
            center = best
            for direction in (-1, 1):
                t = list(center)
                t[axis] = min(1., max(0., t[axis] + step * direction))
                v = value(policy, x, t)
                if v > score:
                    best, score = t, v
    return [a + v * (b - a) for v, (a, b) in zip(best, policy['parameter_bounds'])]


def export_cpp(p):
    def num(x):return format(x,'.17g')
    def arr(xs):return '{'+','.join(num(v) for v in xs)+'}'
    d = len(p['feature_bounds'])
    q = len(p['parameter_bounds'])
    n = len(p['centers'])
    starts = list(itertools.product((0., .5, 1.), repeat=q))
    s = [
        '#pragma once','#include <array>','#include <cmath>','#include <algorithm>',
        f'inline std::array<double,{q}> tuned_parameters(const std::array<double,{d}>& features) {{',
        f'std::array<double,{d}> x{{}};']
    for j,(a,b) in enumerate(p['feature_bounds']):s.append(f'x[{j}]=(features[{j}]-{num(a)})/{num(b-a)};')
    s.extend([
        f'static constexpr double centers[{n}][{d+q}]='+'{'+','.join(arr(c) for c in p['centers'])+'};',
        f'static constexpr double weights[{n}]='+arr(p['weights'])+';',
        f'auto value=[&](const std::array<double,{q}>& t) {{double sum=0;for(int i=0;i<{n};++i){{double dist=0;for(int j=0;j<{d};++j)dist+=(x[j]-centers[i][j])*(x[j]-centers[i][j]);for(int j=0;j<{q};++j)dist+=(t[j]-centers[i][{d}+j])*(t[j]-centers[i][{d}+j]);sum+=weights[i]*std::exp(-dist/{num(2*p["length"]**2)});}}return sum;}};',
        f'std::array<double,{q}> best{{}};double score=value(best);',
        f'static constexpr double starts[{len(starts)}][{q}]='+'{'+','.join(arr(c) for c in starts)+'};',
        f'for(auto& row:starts){{std::array<double,{q}> t{{}};std::copy(row,row+{q},t.begin());double v=value(t);if(v>score){{best=t;score=v;}}}}',
        f'for(double step:{{.25,.125,.0625,.03125}})for(int axis=0;axis<{q};++axis){{auto center=best;for(int direction:{{-1,1}}){{auto t=center;t[axis]=std::clamp(t[axis]+step*direction,0.,1.);double v=value(t);if(v>score){{best=t;score=v;}}}}}}'])
    for j,(a,b) in enumerate(p['parameter_bounds']):s.append(f'best[{j}]={num(a)}+best[{j}]*{num(b-a)};')
    s.extend(['return best;','}'])
    return '\n'.join(s)+'\n'
