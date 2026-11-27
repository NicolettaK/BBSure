"""
Blind plan of a validation: which data sets, with which r and which sky,
written where nobody looks until the end.

    bbsure-plan --config run.yml
or from Python:
    from bbsure.so_sims import make_plan
    make_plan('run.yml')

From the section sims: plan of the run config (configs/run_example.yml):
    n_sets:    number of data sets (simulations), seeds seed0 ...
    seed0:     seed of the first one (the covariance sims use other seeds)
    n_r0:      how many of them with r = 0 (chosen at random)
    r_min, r_max: the others with r log-uniform in [r_min, r_max]
    rng_seed:  seed of the draws (r, sets with r = 0, skies): the same
               rng_seed gives the same plan
and the skies, at least one of:
    skies:     PySM skies (or gaussian) among which the sky of each
               realization is drawn at random
    fixed_sky: one sky for every realization
Names of the sets: set<i>_rnd with the random sky, set<i>_<fixed_sky>
with the fixed sky (e.g. set007_d9s4). With both, every realization is
simulated twice, with the same seed and r.
Writes in <root>, with sims: blind: true
    truth/plan.csv  name, seed, r, pysm   (do NOT open until the end; read by
                                           bbsure-sims, never shown)
    plan/sets.csv   name, seed            (can be looked at)
and with blind: false
    plan/plan.csv   name, seed, r, pysm   (visible)
A plan already there is never overwritten.
"""
import csv
import os

import numpy as np

from ..paths import load_yaml

PLAN_KEYS = ('n_sets', 'seed0', 'n_r0', 'r_min', 'r_max', 'rng_seed')
PLAN_OPTIONAL = ('skies', 'fixed_sky')


def draw_plan(plan):
    """Rows (name, seed, r, pysm) of the plan (section plan of the config):
    r log-uniform, then the n_r0 sets with r = 0, then the skies (and the
    sets with fixed_sky, if given)."""
    missing = set(PLAN_KEYS) - set(plan)
    unknown = set(plan) - set(PLAN_KEYS) - set(PLAN_OPTIONAL)
    if missing or unknown:
        raise KeyError(f"Section plan: missing {sorted(missing)}, unknown "
                       f"{sorted(unknown)}")
    n, n_r0 = int(plan['n_sets']), int(plan['n_r0'])
    if not 0 <= n_r0 <= n:
        raise ValueError(f"plan: n_r0 = {n_r0} must be in [0, n_sets]")
    skies, fixed = plan.get('skies'), plan.get('fixed_sky')
    if not skies and not fixed:
        raise KeyError("Section plan: skies and/or fixed_sky needed")
    rng = np.random.default_rng(plan['rng_seed'])
    r = 10 ** rng.uniform(np.log10(plan['r_min']), np.log10(plan['r_max']),
                          n)
    r[rng.choice(n, n_r0, replace=False)] = 0.
    sky = rng.choice(skies, n) if skies else None
    rows = []
    for i in range(n):
        seed = int(plan['seed0']) + i
        if skies:
            rows.append((f'set{i:03d}_rnd', seed, r[i], str(sky[i])))
        if fixed:
            rows.append((f'set{i:03d}_{fixed}', seed, r[i], str(fixed)))
    return rows


def make_plan(config):
    """Writes the plan of the config (see above) and returns its path:
    blind, <root>/truth/plan.csv (and plan/sets.csv without r and skies),
    nothing printed about r or the skies; not blind, <root>/plan/plan.csv
    (visible)."""
    from ..read_config import as_run, sims_config
    rc = as_run(config)
    raw = (sims_config(rc) if rc is not None else
           load_yaml(config) if isinstance(config, str) else dict(config))
    if 'plan' not in raw:
        raise KeyError("Simulation config: section plan missing (with "
                       "maps_from the plan of the old run is copied by "
                       "bbsure-sims)")
    run = raw['run']
    root = os.path.abspath(os.path.expanduser(run['root']))
    blind = bool(run.get('blind', True))
    truth = os.path.join(root, run.get('plan', os.path.join('truth',
                                                            'plan.csv')))
    visible = os.path.join(root, 'plan', 'sets.csv')
    if os.path.exists(truth):
        raise FileExistsError(f"{truth} already there: a plan is never "
                              "overwritten (another root, or remove it by "
                              "hand)")
    rows = draw_plan(raw['plan'])
    os.makedirs(os.path.dirname(truth), exist_ok=True)
    # lines ending with \n only (the csv default \r\n leaves a \r on the last
    # field when the files are read with awk)
    with open(truth, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['name', 'seed', 'r', 'pysm'])
        w.writerows((n, s, f'{r:.6e}', p) for n, s, r, p in rows)
    if not blind:
        print(f"written {truth} ({len(rows)} data sets, not blind)")
        return truth
    os.makedirs(os.path.dirname(visible), exist_ok=True)
    with open(visible, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['name', 'seed'])
        w.writerows((n, s) for n, s, _, _ in rows)
    print(f"written {visible} ({len(rows)} data sets) and {truth} (r and "
          "skies: do not open until the end)")
    return truth
