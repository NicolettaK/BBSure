"""
The analysis of one data set, as Python functions (the terminal commands
bbsure-tree and bbsure-profile in cli.py call them):

    run_tree(config)     decision tree, then (with run: profile_scheme: true)
                         the profile scheme and (with frequency_split) the
                         frequency split; returns the final result and writes
                         conclusion.json in runs_dir
    run_profile(config, tree_dir, out)
                         profile scheme on a concluded tree; returns its
                         result and writes result.json in out

config is the path of a tree config (yaml) or the config already loaded as a
dictionary (it is not modified).

Output of run_tree in paths: runs_dir: decision_log.{txt,json},
conclusion.json, one directory per BBCompSep run; with the profile scheme
also conclusion_tree.json (conclusion of the tree alone) and profile/; with
an analysis B from the frequency split, <runs_dir>_split/.
"""
import copy
import json
import os

import yaml

from .fitter import Fitter
from .frequency_split import FrequencySplit
from .log import DecisionLog, fmt, json_default
from .models import model_from_label
from .profile_scheme import ProfileScheme
from .runner import BBCompSepRunner
from .tree import DecisionTree


def load_config(config):
    """The tree config: a copy of the dictionary, or the yaml file read."""
    if isinstance(config, dict):
        return copy.deepcopy(config)
    with open(config) as f:
        return yaml.safe_load(f)


def write_json(obj, fname):
    with open(fname, 'w') as f:
        json.dump(obj, f, indent=2, default=json_default)


def run_tree(config, frequency_split=None, run_b=True):
    """
    The analysis of one data set: decision tree (+ profile scheme with
    run: profile_scheme: true).

    frequency_split  True / False: run the frequency split after the
                     analysis (A) or not; None: as in the config
                     (frequency_split: enabled). If it keeps a group that is
                     not in the final model of A, a second analysis (B) starts
                     from its model, in <runs_dir>_split; A stays the main
                     result, conclusion.json gets a block frequency_split
                     with B (model, r, conclusion) and the flags
                     model_differs / conclusion_changed.
    run_b            False: the frequency split only as a check (flag), no
                     analysis B (the block has the groups it keeps that are
                     not in the final model, extra_groups).

    Returns the final result (the content of conclusion.json).
    """
    tc = load_config(config)
    runs_dir = tc['paths']['runs_dir']
    os.makedirs(runs_dir, exist_ok=True)
    log = DecisionLog(runs_dir)
    final = _analyse(tc, runs_dir, log)
    if frequency_split is None:
        frequency_split = (tc.get('frequency_split') or {}).get('enabled',
                                                                 False)
    if frequency_split:
        final['frequency_split'] = _frequency_split_check(tc, runs_dir, log,
                                                          final, run_b)
    # conclusion.json only at the very end (a set that has it is concluded)
    write_json(final, os.path.join(runs_dir, 'conclusion.json'))
    return final


def run_profile(config, tree_dir, out, n=37, nproc=None):
    """
    Profile scheme on the concluded tree in tree_dir, output in out.
    n: points of the initial profile grid; nproc: profile points fitted in
    parallel (default: environment variable PROFILE_NPROC, else 8).
    Returns the result (the content of out/result.json).
    """
    tc = load_config(config)
    if nproc is None:
        nproc = int(os.environ.get('PROFILE_NPROC', 8))
    name = os.path.basename(os.path.normpath(tree_dir))
    return ProfileScheme(tc, tree_dir, out, n=n, nproc=nproc,
                         name=name).run()


def _analyse(tc, runs_dir, log, undecided=()):
    """Tree (+ profile scheme with run: profile_scheme: true) in runs_dir:
    the final result."""
    mc = tc.get('moments', {})
    fitter = Fitter(BBCompSepRunner(tc, log),
                    residual_test=mc.get('residual_test', 'aic'))
    dt = DecisionTree(tc, fitter, log)
    dt.undecided.extend(undecided)
    result = dt.run()
    log.info("\n==> CONCLUSION")
    for k, v in result.items():
        if k != 'best_fit':
            log.info(f"    {k:<18} {fmt(v)}")
    if not tc['run'].get('profile_scheme', False):
        return result

    # ── profile scheme on the concluded tree ──────────────────────────────
    write_json(result, os.path.join(runs_dir, 'conclusion_tree.json'))
    ps = tc.get('profile_scheme', {})
    pdir = os.path.join(runs_dir, 'profile')
    log.info(f"\n==> Profile scheme in {pdir}")
    prof = run_profile(tc, runs_dir, pdir, n=ps.get('n', 37),
                       nproc=ps.get('nproc'))
    return _final_result(result, prof, log)


def _final_result(result, prof, log):
    """conclusion.json with the profile scheme: its conclusion, r from the
    profile, and both parts (Bayesian = tree, profiled = scheme)."""
    ul = prof['conclusion'] == 'upper_limit'
    rkeys = ('r_med', 'r_lo1', 'r_hi1', 'r_95', 'r_lo3', 'r_hi3', 'r_std')
    final = dict(
        conclusion=prof['conclusion'], model=prof['model_final'],
        r_med=prof['r_med_pl'], r_lo1=prof['r_lo1_pl'],
        r_hi1=prof['r_hi1_pl'], r_std=prof['r_std_pl'],
        r_95=prof['r_95_pl0'] if ul else None, source='profile scheme',
        # choices taken with ln B within seed_band errors (also after the
        # repetitions of the evidence runs), in the tree and in the scheme
        undecided_tree=result.get('undecided', False),
        undecided_profile=prof.get('undecided', False),
        undecided_choices=dict(tree=result.get('undecided_choices', []),
                               profile=prof.get('undecided_choices', [])),
        # final model with PTE < pte_flag: it does not describe the data
        # well (e.g. a foreground outside the moment groups)
        low_pte_tree=result.get('low_pte', False),
        low_pte_profile=prof.get('low_pte', False),
        # Bayesian part: model chosen by the tree, best fit, posterior of
        # all the parameters (evidence runs), conclusion of the tree
        bayesian=dict(prof['bayes'], conclusion=result.get('conclusion')),
        # profiled part: final model, posterior of r from the profile (prior
        # of the tree; r_95 with r >= 0), best fit at r = r*, posterior of
        # the other parameters conditioned on r = r* (emcee)
        profiled=dict(model=prof['model_final'], r_star=prof['r_star_final'],
                      r_posterior={k: prof[k + '_pl'] for k in rkeys},
                      r_95_rpos=prof['r_95_pl0'],
                      r_profile=dict(best=prof['r_best'], lo1=prof['r_lo1'],
                                     hi1=prof['r_hi1'],
                                     ul95=prof['r_ul95_profile'],
                                     dchi2_r0=prof['dchi2_r0']),
                      best_fit_at_rstar=prof['best_fit_at_rstar'],
                      chi2_at_rstar=prof['chi2_at_rstar'],
                      posterior_at_rstar=prof['params_at_rstar'],
                      conclusion=prof['conclusion'], start=prof['start'],
                      rejected=prof['rejected']),
        tree=result)

    b = final['bayesian']
    log.info("\n==> BAYESIAN PART (tree): " + b['model'] +
             f", chi2 = {b['chi2_ml']:.1f}, conclusion {b['conclusion']}")
    for n, v in b['posterior'].items():
        log.info(f"    {n:<18} best fit {fmt(b['best_fit'].get(n))}   "
                 f"posterior {fmt(v['med'])} [{fmt(v['lo1'])}, "
                 f"{fmt(v['hi1'])}]")
    p_ = final['profiled']
    log.info("\n==> PROFILED PART: " + p_['model'] +
             f", r* = {fmt(p_['r_star'])}, chi2 = {p_['chi2_at_rstar']:.1f}")
    rp = p_['r_posterior']
    log.info(f"    {'r_tensor':<18} posterior from the profile "
             f"{fmt(rp['r_med'])} [{fmt(rp['r_lo1'])}, {fmt(rp['r_hi1'])}]"
             f", r_95 (r >= 0) {fmt(p_['r_95_rpos'])}")
    for n, v in p_['posterior_at_rstar'].items():
        log.info(f"    {n:<18} best fit {fmt(p_['best_fit_at_rstar'].get(n))}"
                 f"   posterior | r* {fmt(v['med'])} [{fmt(v['lo1'])}, "
                 f"{fmt(v['hi1'])}]")
    log.info("\n==> FINAL CONCLUSION (profile scheme)")
    for k in ('conclusion', 'model', 'r_med', 'r_lo1', 'r_hi1', 'r_95'):
        log.info(f"    {k:<18} {fmt(final[k])}")
    return final


def _frequency_split_check(tc, runs_dir, log, A, run_b):
    """Frequency split after analysis A; analysis B from its model if it
    keeps a group that is not in the final model of A (and run_b). Returns
    the frequency_split block of conclusion.json."""
    fs = FrequencySplit(tc, log)
    S = fs.run()
    final_A = model_from_label(A['model'])
    extra = sorted(S.moments - final_A.moments)
    out = dict(start=S.label, extra_groups=extra,
               run_b=bool(extra) and run_b, undecided=fs.undecided)
    question = (f"frequency split ({S.label}): anything not in the final "
                f"model of the analysis ({A['model']})?")
    if not extra or not run_b:
        log.node('split_check', question, 'Yes' if extra else 'No',
                 **(dict(extra=extra) if extra else {}))
        return out
    log.node('split_check', question, 'Yes', extra=extra)

    # analysis B: the same, starting from the model of the frequency split
    dB = runs_dir.rstrip('/') + '_split'
    os.makedirs(dB, exist_ok=True)
    tcB = copy.deepcopy(tc)
    tcB['paths']['runs_dir'] = dB
    tcB['run']['initial_model'] = S.label
    logB = DecisionLog(dB)
    logB.info(f"==> Analysis B: tree from the model of the frequency split, "
              f"{S.label}")
    B = _analyse(tcB, dB, logB, undecided=fs.undecided)
    write_json(B, os.path.join(dB, 'conclusion.json'))
    keys = ('conclusion', 'model', 'r_med', 'r_lo1', 'r_hi1', 'r_std',
            'r_95')
    out.update(b={k: B.get(k) for k in keys}, b_dir=dB,
               model_differs=B['model'] != A['model'],
               conclusion_changed=B['conclusion'] != A['conclusion'])
    log.info("\n==> ANALYSIS B (from the frequency split): "
             + ', '.join(f"{k} {fmt(B.get(k))}" for k in keys))
    return out
