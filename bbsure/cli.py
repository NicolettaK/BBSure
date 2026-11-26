"""
Terminal commands (installed with the package, see pyproject.toml):

    bbsure-tree --config tree_config.yml [--root <dir>] [--name <set>]
                [--frequency-split [--no-b]] [--quiet]
    bbsure-profile --config tree_config.yml [--root <dir>] [--name <set>]
                   [--n 37] [--nproc 8] [--quiet]
    bbsure-sims --config sims_config.yml [--quiet]
    bbsure-cov --config cov_config.yml
    bbsure-spectra --config sims_config.yml
    bbsure-plan --config sims_config.yml
    bbsure-collect --root <root> [--unblind]
    bbsure-plot --root <root> [--unblind] [--kind K] [--color C] [--set NAME]
    bbsure-page --root <root> [--unblind] [--config tree_config.yml]
                [--title T] [--notes notes.html] [--no-set-figures]

They read the arguments and call the functions of pipeline.py,
so_sims/maps.py (run_sims), so_sims/covariance.py (make_covariance),
so_sims/spectra.py (make_spectra), so_sims/plan.py (make_plan) and
products/ (collect, make_plots, make_page), which can also be called
directly (e.g. from a notebook).
"""
import argparse

from . import pipeline


def _root_name(ap):
    ap.add_argument('--root', default=None,
                    help='directory of all the outputs (default: root in '
                         'the config)')
    ap.add_argument('--name', default=None,
                    help='name of the data set, the output goes in '
                         '<root>/runs/<name> (default: name in the config)')


def main_tree(argv=None):
    ap = argparse.ArgumentParser(
        prog='bbsure-tree', description=pipeline.run_tree.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='tree config (yaml)')
    _root_name(ap)
    ap.add_argument('--frequency-split', action='store_true', default=None,
                    help='frequency split after the analysis (default: as '
                         'frequency_split: enabled in the config)')
    ap.add_argument('--no-b', action='store_true',
                    help='with the frequency split: no analysis B, only the '
                         'check')
    ap.add_argument('--quiet', action='store_true',
                    help='print nothing (the decision log is written to its '
                         'files anyway)')
    a = ap.parse_args(argv)
    pipeline.run_tree(a.config, root=a.root, name=a.name,
                      frequency_split=a.frequency_split, run_b=not a.no_b,
                      verbose=not a.quiet)


def main_profile(argv=None):
    ap = argparse.ArgumentParser(
        prog='bbsure-profile', description=pipeline.run_profile.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='tree config (yaml)')
    _root_name(ap)
    ap.add_argument('--n', type=int, default=None,
                    help='points of the initial profile grid (default: '
                         'profile_scheme: n of the config, else 37)')
    ap.add_argument('--nproc', type=int, default=None,
                    help='profile points fitted in parallel (default: '
                         'profile_scheme: nproc of the config, else '
                         '$PROFILE_NPROC, else 8)')
    ap.add_argument('--quiet', action='store_true',
                    help='print nothing (the log is written to its files '
                         'anyway)')
    a = ap.parse_args(argv)
    pipeline.run_profile(a.config, root=a.root, name=a.name, n=a.n,
                         nproc=a.nproc, verbose=not a.quiet)


def main_sims(argv=None):
    from .so_sims.maps import run_sims
    ap = argparse.ArgumentParser(
        prog='bbsure-sims', description=run_sims.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True,
                    help='simulation config (yaml), with the section run')
    ap.add_argument('--quiet', action='store_true',
                    help='print nothing (sims.log is written anyway)')
    a = ap.parse_args(argv)
    failed = run_sims(a.config, verbose=not a.quiet)
    raise SystemExit(1 if failed else 0)


def main_cov(argv=None):
    from .so_sims import covariance
    ap = argparse.ArgumentParser(
        prog='bbsure-cov', description=covariance.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True,
                    help='covariance config (yaml): simulation parameters, '
                         'section run, section covariance')
    a = ap.parse_args(argv)
    covariance.make_covariance(a.config)


def main_spectra(argv=None):
    from .so_sims import spectra
    ap = argparse.ArgumentParser(
        prog='bbsure-spectra', description=spectra.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True,
                    help='simulation config (yaml) of bbsure-sims')
    ap.add_argument('--quiet', action='store_true', help='print nothing')
    a = ap.parse_args(argv)
    failed = spectra.make_spectra(a.config, verbose=not a.quiet)
    raise SystemExit(1 if failed else 0)


def main_plan(argv=None):
    from .so_sims import plan
    ap = argparse.ArgumentParser(
        prog='bbsure-plan', description=plan.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True,
                    help='simulation config (yaml) with the section plan')
    plan.make_plan(ap.parse_args(argv).config)


def main_collect(argv=None):
    import importlib
    mod = importlib.import_module('bbsure.products.collect')
    ap = argparse.ArgumentParser(
        prog='bbsure-collect', description=mod.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True,
                    help='directory of all the outputs')
    ap.add_argument('--unblind', action='store_true',
                    help='add the true r and sky (ONLY at the end of a '
                         'blind validation)')
    a = ap.parse_args(argv)
    mod.collect(a.root, unblind=a.unblind)


def main_plot(argv=None):
    import importlib
    mod = importlib.import_module('bbsure.products.figures')
    ap = argparse.ArgumentParser(
        prog='bbsure-plot', description=mod.make_plots.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True,
                    help='directory of all the outputs (tables of '
                         'bbsure-collect in <root>/results)')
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
    mod.make_plots(a.root, unblind=a.unblind, kind=a.kind, color=a.color,
                   name=a.name)


def main_page(argv=None):
    import importlib
    mod = importlib.import_module('bbsure.products.page')
    ap = argparse.ArgumentParser(
        prog='bbsure-page', description=mod.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True,
                    help='directory of all the outputs')
    ap.add_argument('--unblind', action='store_true',
                    help='with the true r and skies (ONLY at the end of a '
                         'blind validation)')
    ap.add_argument('--config', default=None,
                    help='tree config of the analyses: tables of the priors')
    ap.add_argument('--title', default=None, help='default: name of root')
    ap.add_argument('--notes', default=None,
                    help='html fragment with notes on the run')
    ap.add_argument('--no-set-figures', action='store_true',
                    help='no figures of the single sets (faster)')
    a = ap.parse_args(argv)
    mod.make_page(a.root, unblind=a.unblind, tree_config=a.config,
                  title=a.title, notes=a.notes,
                  set_figures=not a.no_set_figures)
