#!/usr/bin/env python
"""
Test of the logic of the profile scheme without running BBCompSep.

A MockRunner replaces BBCompSepRunner: the chi2 of each model is a parabola
in r, chi2(r) = chi2_min + ((r - r_min) / 0.003)^2, and the local evidences
are given per scenario. A fake concluded tree (the files the scheme reads,
with its undecided choices) is written in a temporary directory, and the
scheme must compare the right models (those not chosen in the undecided
choices) at their own r and take r from the profile of the winner.

Usage:  python tests/test_profile_scheme.py
"""
import json
import os
import tempfile

import numpy as np
import yaml

import bbsure.profile_scheme as psm
from bbsure.config import build_config, free_param_names
from bbsure.models import model_from_label
from bbsure.paths import load_yaml
from bbsure.stats import FitResult

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = load_yaml(os.path.join(REPO, 'configs', 'base_config_tree.yml'))
NDATA = 455
SIG_R = 0.003


class MockRunner:
    """
    scen: dict with
      r_min[label]   minimum of the profile of each model (r-free label)
      logz[label]    local evidence of each model at its own r (error 0.1)
    """

    def __init__(self, scen):
        self.s = scen
        self.base = BASE
        self.calls = []
        self.evidence_sampler = 'polychord'

    def _names(self, model, sampler, fixed=None, free_temp=False):
        cfg = build_config(self.base, model, sampler, fixed,
                           free_temp=free_temp)
        return free_param_names(cfg['BBCompSep'])

    def ml(self, model, tag, fixed=None, centers=None):
        lab = model.with_r(True).label
        r = (fixed or {}).get('r_tensor', 0.)
        chi2 = 450. + ((r - self.s['r_min'][lab]) / SIG_R) ** 2
        names = self._names(model, 'maximum_likelihood', fixed)
        self.calls.append(('ml', lab, round(r, 6)))
        return FitResult(model, tag, names, {n: 0.1 for n in names}, chi2,
                         NDATA)

    def evidence(self, model, tag, fixed=None, centers=None,
                 free_temp=False):
        lab = model.with_r(True).label
        names = self._names(model, 'polychord', fixed, free_temp)
        self.calls.append(('pc', lab, tuple(sorted(names)), tag))
        samp = np.full([400, len(names)], 0.1)
        return self.s['logz'][lab], 0.1, names, samp, np.full(400, 450.)

    def emcee(self, model, tag, fixed=None, centers=None):
        names = self._names(model, 'emcee', fixed)
        return names, 0.1 + 0.01 * np.random.randn(2000, len(names))


def und(chosen, other, kind='M_1,r vs M_0,r', lnB=0.3):
    """An undecided choice of the tree."""
    return dict(kind=kind, chosen=chosen, other=other, lnB=lnB,
                lnB_err=0.02, threshold=0.)


def fake_tree(d, model, undecided=()):
    """Files of a concluded tree read by the scheme: M_0,r `model` and its
    undecided choices (list of und(...))."""
    M = model_from_label(model)
    json.dump([], open(os.path.join(d, 'decision_log.json'), 'w'))
    cfg = build_config(BASE, M, 'polychord')
    names = free_param_names(cfg['BBCompSep'])
    json.dump(dict(conclusion='r_detection', model=model, chi2=450.,
                   best_fit={n: 0.1 for n in names},
                   undecided=bool(undecided),
                   undecided_choices=list(undecided)),
              open(os.path.join(d, 'conclusion.json'), 'w'))
    ev_dir = os.path.join(d, f'{model}_EV')
    os.makedirs(os.path.join(ev_dir, 'polychord'))
    yaml.safe_dump(cfg, open(os.path.join(ev_dir, 'config.yml'), 'w'))
    open(os.path.join(ev_dir, 'config.md5'), 'w').write('test')
    samp = np.full([1000, 2 + len(names)], 0.1)
    samp[:, 2 + names.index('r_tensor')] = 0.012 + SIG_R * np.random.randn(1000)
    np.savetxt(os.path.join(ev_dir, 'polychord', 'pch_equal_weights.txt'),
               samp)


def run(scen, model, undecided=(), seed_max_runs=1, candidates=True):
    tree = tempfile.mkdtemp()
    fake_tree(tree, model, undecided)
    tc = dict(paths=dict(runs_dir=tree, base_config='unused'),
              thresholds=dict(seed_band=2.0, seed_max_runs=seed_max_runs),
              moments=dict(requires={}),
              profile_scheme=dict(candidates=candidates))
    orig = psm.BBCompSepRunner
    psm.BBCompSepRunner = lambda tc, log: MockRunner(scen)
    try:
        ps = psm.ProfileScheme(tc, tree, os.path.join(tree, 'profile'),
                               n=21, nproc=1)
    finally:
        psm.BBCompSepRunner = orig
    res = ps.run()
    return res, ps.R


def check(name, cond):
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    if not cond:
        raise SystemExit(1)


def close(a, b, tol=2e-4):
    return abs(a - b) < tol


def main():
    np.random.seed(3)
    print("Profile scheme scenarios:")

    # 1. no undecided choice in the tree: no candidates, profile of M*
    res, R = run({'r_min': {'M_d11_r': 0.010}}, 'M_d11_r')
    check("no undecided choice: no candidates, result from the profile of M*",
          res['model_final'] == 'M_d11_r' and res['candidates'] == []
          and res['start'] == 'no undecided choices in the tree'
          and close(res['r_star_final'], 0.010)
          and not any(c[0] == 'pc' for c in R.calls))
    check("  r detection at 0.010 +- 0.003",
          res['conclusion'] == 'r_detection'
          and close(res['r_med_pl'], 0.010) and close(res['r_std_pl'], SIG_R))

    # 2. three undecided choices; M* has the highest evidence -> final M*
    scen = {'r_min': {'M_none_r': 0.010, 'M_d11_r': 0.006, 'M_s11_r': 0.004,
                      'M_d11+s11_r': 0.003},
            'logz': {'M_none_r': -10., 'M_d11_r': -11., 'M_s11_r': -12.,
                     'M_d11+s11_r': -13.}}
    U = [und('M_none_r', 'M_d11_r'), und('M_none_r', 'M_s11_r'),
         und('M_none_r', 'M_d11+s11_r')]
    res, R = run(scen, 'M_none_r', U)
    check("candidates d11, s11, d11+s11; M* wins -> final M*, all rejected",
          res['model_final'] == 'M_none_r'
          and res['candidates'] == ['M_d11_r', 'M_s11_r', 'M_d11+s11_r']
          and res['rejected'] == ['M_d11+s11_r', 'M_d11_r', 'M_s11_r']
          and res['start'] == 'undecided choices in the tree'
          and close(res['r_star_final'], 0.010))
    at = lambda lab, r: any(c[0] == 'ml' and c[1] == lab
                            and abs(c[2] - r) < 2e-5 for c in R.calls)
    check("  every model at its own r",
          at('M_d11_r', 0.006) and at('M_s11_r', 0.004)
          and at('M_none_r', 0.01))

    # 2b. the same with profile_scheme: candidates: false: no comparison,
    #     only the profile of M*
    scen_s = dict(scen, logz=dict(scen['logz'], **{'M_s11_r': -5.}))
    res, R = run(scen_s, 'M_none_r', U, candidates=False)
    check("candidates: false -> only M*, candidates listed as skipped",
          res['model_final'] == 'M_none_r' and res['candidates'] == []
          and res['candidates_skipped'] == ['M_d11_r', 'M_s11_r',
                                            'M_d11+s11_r']
          and res['start'] == 'candidates not compared'
          and close(res['r_star_final'], 0.010))
    check("  no profile or local evidence of the candidates",
          not any(c[1] in ('M_d11_r', 'M_s11_r', 'M_d11+s11_r') for c in R.calls
                  if len(c) > 1))

    # 3. s11 has the highest evidence -> final M_s11, r from its profile
    scen['logz'] = {'M_none_r': -10., 'M_d11_r': -9., 'M_s11_r': -8.,
                    'M_d11+s11_r': -8.5}
    res, R = run(scen, 'M_none_r', U)
    check("s11 wins -> final M_s11_r, r from its profile",
          res['model_final'] == 'M_s11_r'
          and res['rejected'] == ['M_d11+s11_r', 'M_d11_r']
          and close(res['r_star_final'], 0.004)
          and res['conclusion'] == 'upper_limit')

    # 4. a model at r = 0 (M_1,0 not chosen) enters with r free; a choice of
    #    a frequency split, a repeated model and M* itself are not candidates
    scen = {'r_min': {'M_none_r': 0.010, 'M_d11_r': 0.006},
            'logz': {'M_none_r': -10., 'M_d11_r': -11.}}
    res, R = run(scen, 'M_none_r',
                 [und('M_none_r', 'M_d11_0', kind='M_1,0 vs M_0,r'),
                  und('M_none_r', 'M_d11_r'),
                  und('M_s11_r', 'M_none_r', kind='M_1,r vs M_0,r'),
                  und('M_s11_0', 'M_none_0', kind='frequency split low')])
    check("M_d11_0 -> M_d11_r once; split choice and M* itself skipped",
          res['candidates'] == ['M_d11_r'] and res['model_final'] == 'M_none_r')

    # 5. spectral parameters in the local evidences: beta_d and beta_s in
    #    all the models, T_d only in the ones with dT11
    scen = {'r_min': {'M_none_r': 0.010, 'M_d11_r': 0.006, 'M_dT11_r': 0.008,
                      'M_d11+dT11_r': 0.005},
            'logz': {'M_none_r': -10., 'M_d11_r': -11., 'M_dT11_r': -12.,
                     'M_d11+dT11_r': -13.}}
    res, R = run(scen, 'M_none_r', [und('M_none_r', x) for x in
                                    ('M_d11_r', 'M_dT11_r', 'M_d11+dT11_r')])
    free = {c[1]: set(c[2]) for c in R.calls if c[0] == 'pc'}
    check("  beta_d, beta_s free in all; T_d only with dT11",
          len(free) == 4
          and all({'beta_d', 'beta_s'} <= f for f in free.values())
          and 'temp_d' in free['M_dT11_r'] and 'temp_d' not in free['M_d11_r']
          and 'temp_d' not in free['M_none_r']
          and 'r_tensor' not in set().union(*free.values()))

    # 6. the two best models within 2 errors (ln B = 0.1 +- 0.14): their
    #    local evidences are repeated with other seeds, up to 3 runs each
    scen = {'r_min': {'M_d11_r': 0.010, 'M_d11+s11_r': 0.006},
            'logz': {'M_d11_r': -10., 'M_d11+s11_r': -10.1}}
    U = [und('M_d11_r', 'M_d11+s11_r')]
    res, R = run(scen, 'M_d11_r', U, seed_max_runs=3)
    reps = [c[3] for c in R.calls if c[0] == 'pc' and '_rep' in c[3]]
    check("close evidences: evidence runs repeated with other seeds (2 + 2)",
          len(reps) == 4 and res['comparison']['M_d11_r']['logZ_runs']
          == [-10.] * 3)
    res, R = run(scen, 'M_d11_r', U)
    check("  no repetitions with seed_max_runs = 1",
          not any('_rep' in c[3] for c in R.calls if c[0] == 'pc'))
    check("  the two best still within 2 errors: choice flagged",
          res['undecided'] and res['undecided_choices'][0]['chosen']
          == 'M_d11_r' and res['undecided_choices'][0]['other'] == 'M_d11+s11_r')
    print("\nAll tests passed.")


if __name__ == '__main__':
    main()
