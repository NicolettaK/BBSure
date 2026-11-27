"""
Terminal commands (installed with the package, see pyproject.toml). They
all read the config of the run (one yaml file with a section per step, see
bbsure/read_config.py and configs/run_example.yml):

    bbsure-cov      --config run.yml          covariance (section covariance)
    bbsure-plan     --config run.yml          plan of the sets (sims: plan)
    bbsure-sims     --config run.yml [--quiet]   maps of the sets (sims)
    bbsure-spectra  --config run.yml [--quiet]   their spectra
    bbsure-tree     --config run.yml [--name SET] [--root DIR]
                    [--frequency-split [--no-b]] [--quiet]
                    the analysis (section tree): one set, or all the sets
                    with spectra in <root>/spectra
    bbsure-profile  --config run.yml [--name SET] [--n 37] [--nproc 8]
                    [--quiet]   profile scheme on concluded trees
    bbsure-collect  --config run.yml [--unblind]      tables
    bbsure-plot     --config run.yml [--unblind] [--kind K] [--color C]
                    [--set NAME]                      figures
    bbsure-page     --config run.yml [--unblind] [--title T]
                    [--notes notes.html] [--no-set-figures]   summary page

Each command keeps a copy of the config in <root>/run_config.yml. They call
the functions of pipeline.py, so_sims/ (run_sims, make_covariance,
make_spectra, make_plan) and products/ (collect, make_plots, make_page),
which take the same config and can also be called directly (e.g. from a
notebook).
"""
import argparse
import importlib

from . import pipeline
from .read_config import (as_run, load_run, root_of, run_names, save_copy,
                          tree_data)


def _parser(prog, doc, config_help='config of the run (yaml)'):
    ap = argparse.ArgumentParser(
        prog=prog, description=doc,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help=config_help)
    return ap


def _keep(config):
    """Copy of a run config in its root (nothing for the other configs)."""
    rc = as_run(config)
    if rc is not None:
        save_copy(rc, config)
    return rc


def _names(rc, name):
    """The sets to analyse: name; the one of tree: data; or, with data:
    sims, all those with spectra in <root>/spectra."""
    if name or rc is None:
        return [name]
    d = tree_data(rc)
    if d != 'sims':
        return [str(d['name'])]
    names = run_names(rc)
    if not names:
        raise SystemExit(f"tree: data: sims, but no set with spectra in "
                         f"{root_of(rc)}/spectra: run bbsure-spectra first")
    return names


def _start(name, i, n, quiet):
    """With --quiet: one line per set, so that the progress is seen."""
    import time
    if quiet:
        print(f"[{time.strftime('%H:%M')}] {name} ({i}/{n})...", end=' ',
              flush=True)
    return time.time()


def _done(res, t0, quiet):
    import time
    if quiet:
        concl = (res or {}).get('conclusion', '?').replace('_', ' ')
        model = (res or {}).get('model_final') or (res or {}).get('model')
        print(f"done: {concl}, {model}, "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)


def main_tree(argv=None):
    ap = _parser('bbsure-tree', pipeline.run_tree.__doc__)
    ap.add_argument('--name', default=None,
                    help='data set (default: all the sets with spectra in '
                         '<root>/spectra, one after the other)')
    ap.add_argument('--root', default=None,
                    help='directory of all the outputs (default: root in '
                         'the config)')
    ap.add_argument('--frequency-split', action='store_true', default=None,
                    help='frequency split after the analysis (default: as '
                         'frequency_split: enabled in the config)')
    ap.add_argument('--no-b', action='store_true',
                    help='with the frequency split: no analysis B, only the '
                         'check')
    ap.add_argument('--quiet', action='store_true',
                    help='only one line per set (the decision log is written '
                         'to its files anyway)')
    a = ap.parse_args(argv)
    rc = _keep(a.config)
    names = _names(rc, a.name)
    for i, name in enumerate(names, 1):
        t0 = _start(name, i, len(names), a.quiet)
        res = pipeline.run_tree(a.config, root=a.root, name=name,
                                frequency_split=a.frequency_split,
                                run_b=not a.no_b, verbose=not a.quiet)
        _done(res.get('profile') or res['tree'], t0, a.quiet)


def main_profile(argv=None):
    ap = _parser('bbsure-profile', pipeline.run_profile.__doc__)
    ap.add_argument('--name', default=None,
                    help='data set (default: all the sets with spectra in '
                         '<root>/spectra)')
    ap.add_argument('--root', default=None,
                    help='directory of all the outputs (default: root in '
                         'the config)')
    ap.add_argument('--n', type=int, default=None,
                    help='points of the initial profile grid (default: '
                         'profile_scheme: n of the config, else 37)')
    ap.add_argument('--nproc', type=int, default=None,
                    help='profile points fitted in parallel (default: '
                         'profile_scheme: nproc of the config, else '
                         '$PROFILE_NPROC, else 8)')
    ap.add_argument('--quiet', action='store_true',
                    help='only one line per set (the log is written to its '
                         'files anyway)')
    a = ap.parse_args(argv)
    rc = _keep(a.config)
    names = _names(rc, a.name)
    for i, name in enumerate(names, 1):
        t0 = _start(name, i, len(names), a.quiet)
        res = pipeline.run_profile(a.config, root=a.root, name=name, n=a.n,
                                   nproc=a.nproc, verbose=not a.quiet)
        _done(res, t0, a.quiet)


def main_sims(argv=None):
    from .so_sims.maps import run_sims
    ap = _parser('bbsure-sims', run_sims.__doc__)
    ap.add_argument('--quiet', action='store_true',
                    help='print nothing (sims.log is written anyway)')
    a = ap.parse_args(argv)
    _keep(a.config)
    raise SystemExit(1 if run_sims(a.config, verbose=not a.quiet) else 0)


def main_cov(argv=None):
    mod = importlib.import_module('bbsure.so_sims.covariance')
    a = _parser('bbsure-cov', mod.__doc__).parse_args(argv)
    _keep(a.config)
    mod.make_covariance(a.config)


def main_spectra(argv=None):
    mod = importlib.import_module('bbsure.so_sims.spectra')
    ap = _parser('bbsure-spectra', mod.__doc__)
    ap.add_argument('--quiet', action='store_true', help='print nothing')
    a = ap.parse_args(argv)
    _keep(a.config)
    raise SystemExit(1 if mod.make_spectra(a.config, verbose=not a.quiet)
                     else 0)


def main_plan(argv=None):
    mod = importlib.import_module('bbsure.so_sims.plan')
    a = _parser('bbsure-plan', mod.__doc__).parse_args(argv)
    _keep(a.config)
    mod.make_plan(a.config)


def _root_arg(ap):
    ap.add_argument('--root', default=None,
                    help='directory of all the outputs (default: root of '
                         'the config)')


def _root(a):
    return a.root or root_of(load_run(a.config))


def main_collect(argv=None):
    mod = importlib.import_module('bbsure.products.collect')
    ap = _parser('bbsure-collect', mod.__doc__)
    _root_arg(ap)
    ap.add_argument('--unblind', action='store_true',
                    help='add the true r and sky (ONLY at the end of a '
                         'blind validation)')
    a = ap.parse_args(argv)
    mod.collect(_root(a), unblind=a.unblind)


def main_plot(argv=None):
    mod = importlib.import_module('bbsure.products.figures')
    ap = _parser('bbsure-plot', mod.make_plots.__doc__)
    _root_arg(ap)
    ap.add_argument('--unblind', action='store_true',
                    help='figures with the true r (ONLY at the end of a '
                         'blind validation)')
    ap.add_argument('--kind', default=None,
                    help='only the sets of this kind (e.g. rnd, d9s4)')
    ap.add_argument('--color', default=mod.GREEN,
                    help='colour of the tree histogram')
    ap.add_argument('--set', default=None, dest='name',
                    help='the figures of one set (tree path, corner)')
    a = ap.parse_args(argv)
    mod.make_plots(_root(a), unblind=a.unblind, kind=a.kind, color=a.color,
                   name=a.name)


def main_page(argv=None):
    mod = importlib.import_module('bbsure.products.page')
    ap = _parser('bbsure-page', mod.__doc__)
    _root_arg(ap)
    ap.add_argument('--unblind', action='store_true',
                    help='with the true r and skies (ONLY at the end of a '
                         'blind validation)')
    ap.add_argument('--title', default=None, help='default: name of root')
    ap.add_argument('--notes', default=None,
                    help='html fragment with notes on the run')
    ap.add_argument('--no-set-figures', action='store_true',
                    help='no figures of the single sets (faster)')
    a = ap.parse_args(argv)
    mod.make_page(_root(a), unblind=a.unblind, tree_config=a.config,
                  title=a.title, notes=a.notes,
                  set_figures=not a.no_set_figures)
