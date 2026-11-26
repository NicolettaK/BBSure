"""
Terminal commands (installed with the package, see pyproject.toml):

    bbsure-tree --config tree_config.yml [--out <dir>] [--name <run>]
                [--frequency-split [--no-b]] [--quiet]
    bbsure-profile --config tree_config.yml --tree-dir <out>/<name>/tree --out <dir>
                   [--n 37] [--nproc 8] [--quiet]

They read the arguments and call the functions of pipeline.py, which can
also be called directly (e.g. from a notebook).
"""
import argparse

from . import pipeline


def main_tree(argv=None):
    ap = argparse.ArgumentParser(
        prog='bbsure-tree', description=pipeline.run_tree.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='tree config (yaml)')
    ap.add_argument('--out', default=None,
                    help='output directory (default: output: dir in the '
                         'config)')
    ap.add_argument('--name', default=None,
                    help='name of the run, the output goes in <out>/<name> '
                         '(default: output: name in the config)')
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
    pipeline.run_tree(a.config, out=a.out, name=a.name,
                      frequency_split=a.frequency_split, run_b=not a.no_b,
                      verbose=not a.quiet)


def main_profile(argv=None):
    ap = argparse.ArgumentParser(
        prog='bbsure-profile', description=pipeline.run_profile.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='tree config (yaml)')
    ap.add_argument('--tree-dir', required=True,
                    help='runs_dir of the concluded tree')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--n', type=int, default=37,
                    help='points of the initial profile grid')
    ap.add_argument('--nproc', type=int, default=None,
                    help='profile points fitted in parallel (default: '
                         '$PROFILE_NPROC, else 8)')
    ap.add_argument('--quiet', action='store_true',
                    help='print nothing (the log is written to its files '
                         'anyway)')
    a = ap.parse_args(argv)
    pipeline.run_profile(a.config, a.tree_dir, a.out, n=a.n, nproc=a.nproc,
                         verbose=not a.quiet)
