"""
Version of the code that ran: written in the conclusions of the analyses
and in the logs of the simulations, so that every result says with which
code it was made.
"""
import os
import subprocess


def _git(path):
    """(short commit, modified tracked files?) of the git repository holding
    path, or (None, None) if it is not in one (e.g. a normal pip install)."""
    def run(*args):
        return subprocess.run(['git', '-C', path, *args], capture_output=True,
                              text=True, timeout=10)
    try:
        c = run('rev-parse', '--short', 'HEAD')
        if c.returncode != 0:
            return None, None
        st = run('status', '--porcelain', '--untracked-files=no')
        return c.stdout.strip(), bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def code_version():
    """{bbsure, bbsure_commit, bbsure_modified, bbpower_commit,
    bbpower_modified}: the installed version of bbsure and, when the code
    is run from a git repository (editable install), its commit and whether
    it had uncommitted changes; the same for BBPower (None if not
    importable or not in a repository)."""
    from importlib import metadata
    try:
        version = metadata.version('bbsure')
    except metadata.PackageNotFoundError:
        version = None
    out = dict(bbsure=version)
    out['bbsure_commit'], out['bbsure_modified'] = _git(
        os.path.dirname(os.path.abspath(__file__)))
    try:
        import bbpower
        out['bbpower_commit'], out['bbpower_modified'] = _git(
            os.path.dirname(os.path.abspath(bbpower.__file__)))
    except ImportError:
        out['bbpower_commit'] = out['bbpower_modified'] = None
    return out


def version_text(v):
    """One line for logs and pages: 'bbsure 0.2.0 (a1b2c3d, modified),
    BBPower b4abbaf'."""
    if not v:
        return 'unknown'

    def one(commit, modified):
        if not commit:
            return ''
        return f"{commit}{', modified' if modified else ''}"
    b = f"bbsure {v.get('bbsure') or '?'}"
    c = one(v.get('bbsure_commit'), v.get('bbsure_modified'))
    p = one(v.get('bbpower_commit'), v.get('bbpower_modified'))
    return b + (f" ({c})" if c else '') + (f", BBPower {p}" if p else '')
