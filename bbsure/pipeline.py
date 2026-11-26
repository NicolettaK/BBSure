"""
The analysis of one data set, as Python functions (the terminal commands
bbsure-tree and bbsure-profile in cli.py call them):

    run_tree(config)     decision tree, then (with run: profile_scheme: true)
                         the profile scheme and (with frequency_split) the
                         frequency split
    run_profile(config)  profile scheme on a concluded tree

config is the path of a tree config (yaml) or the config already loaded as a
dictionary (it is not modified). Everything is found from root (directory
of all the outputs) and name (of the data set), in the config or given as
arguments (resolve_paths):

    <root>/spectra/<name>/cells_coadded.fits, cells_noise.fits   data
    <root>/cov/spectra/cells_coadded.fits     covariance (bbsure-cov)
    <root>/cov/fiducial.fits                  fiducial (bbsure-cov)
    <root>/runs/<name>/                       output

the section paths of the config can give any of these files elsewhere (and
gives base_config, the BBPower model).

Output, in <root>/runs/<name>/:

    tree/      the decision tree: decision_log.{txt,json}, conclusion.json
               (its result), one directory per fit
    profile/   the profile scheme (with run: profile_scheme: true):
               decision_log.{txt,json}, conclusion.json (its result, with the
               Bayesian part of the tree), profile_<model>.npz, its fits
    split/     the frequency split (if run): decision_log.{txt,json},
               conclusion.json (the check), one directory per split
               (<split>/conclusion.json: its model) and, if needed, B/ (the
               analysis B, with its own tree/ and profile/)

Each part writes its conclusion.json only when it is concluded.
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
from .version import code_version


def load_config(config):
    """The tree config: a copy of the dictionary, or the yaml file read; a
    run config (bbsure/read_config.py) gives its section tree."""
    from .read_config import as_run, tree_config
    rc = as_run(config)
    if rc is not None:
        return tree_config(rc)
    if isinstance(config, dict):
        return copy.deepcopy(config)
    with open(config) as f:
        return yaml.safe_load(f)


def resolve_paths(tc, root=None, name=None):
    """
    root and name (arguments, else from the config) and the paths of the
    tree config tc (completed in place): cells_coadded, cells_noise,
    cells_fiducial, cells_coadded_cov from root and name unless given in
    paths; base_config required. Checks that the files exist. Returns
    (name, run_dir = <root>/runs/<name>).
    """
    if 'output' in tc:
        raise KeyError("tree config: section output replaced by root and "
                       "name (outputs in <root>/runs/<name>)")
    root = root or tc.get('root')
    name = name or tc.get('name')
    if not root or not name:
        raise ValueError("root and name needed: in the config or as "
                         "arguments (--root / --name)")
    root = os.path.abspath(os.path.expanduser(str(root)))
    name = str(name)
    p = dict(tc.get('paths') or {})
    data = os.path.join(root, 'spectra', name)
    cov = os.path.join(root, 'cov')
    for k, v in [('cells_coadded', os.path.join(data, 'cells_coadded.fits')),
                 ('cells_noise', os.path.join(data, 'cells_noise.fits')),
                 ('cells_fiducial', os.path.join(cov, 'fiducial.fits')),
                 ('cells_coadded_cov', os.path.join(cov, 'spectra',
                                                    'cells_coadded.fits'))]:
        p.setdefault(k, v)
    if 'base_config' not in p:
        raise KeyError("tree config: paths: base_config missing")
    keys = ('base_config', 'cells_coadded', 'cells_noise', 'cells_fiducial',
            'cells_coadded_cov')
    for k in keys:
        p[k] = os.path.abspath(os.path.expanduser(p[k]))
    missing = [f"{k}: {p[k]}" for k in keys if not os.path.isfile(p[k])]
    if missing:
        raise FileNotFoundError("tree config, files not found:\n  "
                                + "\n  ".join(missing))
    tc['paths'] = p
    return name, os.path.join(root, 'runs', name)


def write_json(obj, fname):
    with open(fname, 'w') as f:
        json.dump(obj, f, indent=2, default=json_default)


def run_tree(config, root=None, name=None, frequency_split=None, run_b=True,
             verbose=True):
    """
    The analysis of one data set: decision tree (+ profile scheme with
    run: profile_scheme: true), in <root>/runs/<name>/.

    root, name       directory of all the outputs and name of the data set.
                     None: from the config (root, name).
    frequency_split  True / False: run the frequency split after the
                     analysis (A) or not; None: as in the config
                     (frequency_split: enabled). If it keeps a group that is
                     not in the final model of A, a second analysis (B) starts
                     from its model, in split/B; A stays the main result.
    run_b            False: the frequency split only as a check, no analysis
                     B (its conclusion lists the groups it keeps that are not
                     in the final model, extra_groups).
    verbose          False: nothing printed on the screen (the decision logs
                     are written to their files in any case).

    Returns {'tree': ..., 'profile': ..., 'frequency_split': ...}: the
    conclusions of the parts that ran (the content of their conclusion.json).
    """
    tc = load_config(config)
    name, run_dir = resolve_paths(tc, root, name)
    res = _run_analysis(tc, run_dir, name, verbose)

    if frequency_split is None:
        frequency_split = (tc.get('frequency_split') or {}).get('enabled',
                                                                 False)
    if frequency_split:
        res['frequency_split'] = _frequency_split_check(
            tc, run_dir, name, res, run_b, verbose)
    return res


def run_profile(config, root=None, name=None, n=None, nproc=None,
                verbose=True):
    """
    Profile scheme on the concluded tree in <root>/runs/<name>/tree, output
    in <root>/runs/<name>/profile (root, name: None, from the config).
    n: points of the initial profile grid; nproc: profile points fitted in
    parallel (default: profile_scheme: n / nproc of the config, else 37 and
    the environment variable PROFILE_NPROC, else 8); verbose: False,
    nothing printed (the log is written to its files).
    Returns its result (the content of profile/conclusion.json).
    """
    tc = load_config(config)
    name, run_dir = resolve_paths(tc, root, name)
    ps = tc.get('profile_scheme', {})
    return _profile(tc, os.path.join(run_dir, 'tree'),
                    os.path.join(run_dir, 'profile'), name,
                    n or ps.get('n', 37), nproc or ps.get('nproc'), verbose)


def _profile(tc, tree_dir, out, name, n, nproc, verbose):
    if nproc is None:
        nproc = int(os.environ.get('PROFILE_NPROC', 8))
    return ProfileScheme(tc, tree_dir, out, n=n, nproc=nproc, name=name,
                         verbose=verbose).run()


def _run_analysis(tc, run_dir, name, verbose, undecided=()):
    """Tree in run_dir/tree (+ profile scheme in run_dir/profile with
    run: profile_scheme: true). Returns {'tree': ..., 'profile': ...}."""
    tree_dir = os.path.join(run_dir, 'tree')
    os.makedirs(tree_dir, exist_ok=True)
    tc = copy.deepcopy(tc)
    tc['paths']['runs_dir'] = tree_dir
    log = DecisionLog(tree_dir, verbose=verbose)
    log.info(f"==> Run {name}: output in {run_dir}")

    mc = tc.get('moments', {})
    fitter = Fitter(BBCompSepRunner(tc, log),
                    residual_test=mc.get('residual_test', 'aic'))
    dt = DecisionTree(tc, fitter, log)
    dt.undecided.extend(undecided)
    tree = dict(name=name, **dt.run(), code=code_version())
    log.info("\n==> CONCLUSION OF THE TREE")
    for k, v in tree.items():
        if k != 'best_fit':
            log.info(f"    {k:<18} {fmt(v)}")
    write_json(tree, os.path.join(tree_dir, 'conclusion.json'))
    res = dict(tree=tree)
    if not tc['run'].get('profile_scheme', False):
        return res

    # ── profile scheme on the concluded tree ──────────────────────────────
    ps = tc.get('profile_scheme', {})
    pdir = os.path.join(run_dir, 'profile')
    log.info(f"\n==> Profile scheme in {pdir}")
    res['profile'] = _profile(tc, tree_dir, pdir, name, ps.get('n', 37),
                              ps.get('nproc'), verbose)
    _print_summary(res['profile'], log)
    return res


def _print_summary(prof, log):
    """Both parts of the result on the screen (and in the log of the tree):
    Bayesian (tree) and profiled (profile scheme)."""
    b = prof['bayes']
    log.info("\n==> BAYESIAN PART (tree): " + b['model'] +
             f", chi2 = {b['chi2_ml']:.1f}, conclusion {b['conclusion']}")
    for n, v in b['posterior'].items():
        log.info(f"    {n:<18} best fit {fmt(b['best_fit'].get(n))}   "
                 f"posterior {fmt(v['med'])} [{fmt(v['lo1'])}, "
                 f"{fmt(v['hi1'])}]")
    log.info("\n==> PROFILED PART: " + prof['model_final'] +
             f", r* = {fmt(prof['r_star_final'])}, "
             f"chi2 = {prof['chi2_at_rstar']:.1f}")
    log.info(f"    {'r_tensor':<18} posterior from the profile "
             f"{fmt(prof['r_med_pl'])} [{fmt(prof['r_lo1_pl'])}, "
             f"{fmt(prof['r_hi1_pl'])}], r_95 (r >= 0) "
             f"{fmt(prof['r_95_pl0'])}")
    for n, v in prof['params_at_rstar'].items():
        log.info(f"    {n:<18} best fit "
                 f"{fmt(prof['best_fit_at_rstar'].get(n))}   posterior | r* "
                 f"{fmt(v['med'])} [{fmt(v['lo1'])}, {fmt(v['hi1'])}]")
    log.info("\n==> FINAL CONCLUSION (profile scheme)")
    log.info(f"    {'conclusion':<18} {prof['conclusion']}")
    log.info(f"    {'model':<18} {prof['model_final']}")
    for k in ('r_med_pl', 'r_lo1_pl', 'r_hi1_pl'):
        log.info(f"    {k[:-3]:<18} {fmt(prof[k])}")
    if prof['conclusion'] == 'upper_limit':
        log.info(f"    {'r_95':<18} {fmt(prof['r_95_pl0'])}")


def _frequency_split_check(tc, run_dir, name, A, run_b, verbose):
    """Frequency split after analysis A, in run_dir/split; analysis B in
    run_dir/split/B from its model if it keeps a group that is not in the
    final model of A (and run_b). Returns the conclusion of the check."""
    split_dir = os.path.join(run_dir, 'split')
    os.makedirs(split_dir, exist_ok=True)
    log = DecisionLog(split_dir, verbose=verbose)
    fs = FrequencySplit(tc, log, split_dir)
    S = fs.run()
    # final model of A: that of the profile scheme if it ran
    final_A = A.get('profile') or A['tree']
    model_A = final_A.get('model_final', final_A.get('model'))
    extra = sorted(S.moments - model_from_label(model_A).moments)
    out = dict(start=S.label, model_A=model_A, extra_groups=extra,
               run_b=bool(extra) and run_b, undecided=fs.undecided,
               code=code_version())
    question = (f"frequency split ({S.label}): anything not in the final "
                f"model of the analysis ({model_A})?")
    log.node('split_check', question, 'Yes' if extra else 'No',
             **(dict(extra=extra) if extra else {}))
    if extra and run_b:
        # analysis B: the same, starting from the model of the split
        tcB = copy.deepcopy(tc)
        tcB['run']['initial_model'] = S.label
        log.info(f"\n==> Analysis B in {split_dir}/B: from the model of the "
                 f"frequency split, {S.label}")
        B = _run_analysis(tcB, os.path.join(split_dir, 'B'), name + ' (B)',
                          verbose, undecided=fs.undecided)
        final_B = B.get('profile') or B['tree']
        model_B = final_B.get('model_final', final_B.get('model'))
        out.update(model_B=model_B, conclusion_B=final_B['conclusion'],
                   model_differs=model_B != model_A,
                   conclusion_changed=(final_B['conclusion']
                                       != final_A['conclusion']))
        log.info(f"\n==> ANALYSIS B: model {model_B}, conclusion "
                 f"{final_B['conclusion']}")
    write_json(out, os.path.join(split_dir, 'conclusion.json'))
    return out
