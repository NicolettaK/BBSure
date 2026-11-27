"""
Spectra of the simulated data sets, the input of the tree:

    bbsure-spectra --config run.yml
or from Python:
    from bbsure.so_sims import make_spectra
    make_spectra('run.yml')

For every simulated data set of the section sims of the run config, the
maps in <root>/sims/<name> give the data vector in <root>/spectra/<name>/
(cells_coadded.fits, cells_noise.fits, read by the tree). Same BBPower
settings and coupling matrices as the covariance (bbsure-cov, run before
with the same root: <root>/cov/), and the
covariance of the covariance sims put into the two files. The data sets
already there are skipped. Progress on the screen, the output of BBPower in
<root>/spectra/<name>/spectra.log.
"""
import glob
import os
import shutil
import time

import yaml

from ..paths import load_yaml
from .covariance import put_covariance, run_spectra
from .maps import load_sim_config, sims_of_run


def _one_set(args):
    """Spectra of one data set (in a worker process): None if it went well,
    else the error."""
    name, maps, out, cov_dir, settings = args
    try:
        os.makedirs(out, exist_ok=True)
        # coupling matrices of the covariance: not recomputed
        mcm = glob.glob(os.path.join(cov_dir, 'spectra', 'mcm_*.fits'))
        for f in mcm:
            shutil.copy(f, out)
        # the covariance of the data files comes from cov/ (put_covariance):
        # the Summarizer needs only some sims to run
        with open(os.path.join(cov_dir, 'spectra', 'cells_all_sims.txt')) as f:
            two = [line for line in f if line.strip()][:2]
        cells_2sims = os.path.join(out, 'cells_2sims.txt')
        with open(cells_2sims, 'w') as f:
            f.writelines(two)
        with open(os.path.join(out, 'spectra.log'), 'a') as log:
            log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}  {name}\n")
            run_spectra(maps, out, settings, settings['nside'],
                        settings['nsplits'], log, sims_cells=cells_2sims)
        put_covariance(cov_dir, os.path.join(out, 'cells_coadded.fits'),
                       os.path.join(out, 'cells_noise.fits'))
        for f in glob.glob(os.path.join(out, 'mcm_*.fits')):
            os.remove(f)
        return None
    except Exception as e:                            # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def make_spectra(config, verbose=True):
    """Spectra of all the data sets of the config (see above). Returns the
    sets that failed {name: error}."""
    from multiprocessing import Pool

    from ..read_config import as_run, sims_config
    rc = as_run(config)
    raw = (sims_config(rc) if rc is not None else
           load_yaml(config) if isinstance(config, str) else dict(config))
    run = raw['run']
    c = load_sim_config(raw)
    root = os.path.abspath(os.path.expanduser(run['root']))
    if 'maps_from' in run:              # maps linked: the list of the sims
        with open(os.path.join(root, 'sims', 'sims_list.txt')) as f:
            sims = [(os.path.basename(line.strip()), None, {})
                    for line in f if line.strip()]
    else:
        sims, _ = sims_of_run(run)
    cov_dir = os.path.join(root, 'cov')
    fset = os.path.join(cov_dir, 'spectra_settings.yml')
    if not os.path.isfile(fset):
        raise FileNotFoundError(f"{fset}: run bbsure-cov first (same root)")
    with open(fset) as f:
        settings = yaml.safe_load(f)
    for k in ('nside', 'nsplits'):
        if settings[k] != c[k]:
            raise ValueError(f"{k} = {c[k]}, but the covariance has "
                             f"{settings[k]}")
    nproc = int(run.get('nproc', 1))

    jobs = []
    for name, _, _ in sims:
        maps = os.path.join(root, 'sims', name)
        out = os.path.join(root, 'spectra', name)
        if os.path.isfile(os.path.join(out, 'cells_noise.fits')):
            continue
        if not os.path.isfile(os.path.join(
                maps, f"obs_split{c['nsplits']}of{c['nsplits']}.fits.gz")):
            raise FileNotFoundError(f"{maps}: no maps (bbsure-sims first)")
        jobs.append((name, maps, out, cov_dir, settings))
    if verbose:
        print(f"==> spectra of {len(sims)} data sets in {root}/spectra: "
              f"{len(jobs)} to make, {len(sims) - len(jobs)} already there "
              f"({nproc} at a time)")
    failed = {}
    with Pool(nproc) as pool:
        for i, ((name, *_), err) in enumerate(
                zip(jobs, pool.imap(_one_set, jobs)), 1):
            if err:
                failed[name] = err
            if verbose:
                print(f"    {name}: {'FAILED ' + err if err else 'done'} "
                      f"({i}/{len(jobs)})", flush=True)
    if verbose:
        print(f"==> {len(sims) - len(failed)} data sets ok, {len(failed)} "
              f"failed" + (f": {sorted(failed)}" if failed else ''))
    return failed
