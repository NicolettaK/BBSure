"""
Covariance of the data vector from Gaussian simulations, everything from a
run config (section covariance, e.g. configs/run_example.yml):

    bbsure-cov --config run.yml
or from Python:
    from bbsure.so_sims import make_covariance
    make_covariance('run.yml')

Steps, all in <root>/cov/ (root of the section run of the config):
  1. simulations: the seeds of the section run with the parameters of the
     config (bbsure.so_sims.run_sims), in cov/sims/;
  2. spectra of every simulation with BBPowerSpecter (nproc of the config
     at a time, on groups of simulations), and the covariance of
     the cross-split coadded spectra with BBPowerSummarizer (the first
     simulation stands in for the data), in cov/spectra/; the settings of
     the spectra in cov/spectra_settings.yml, used for the data sets
     (bbsure-spectra);
  3. covariance saved in cov/cov_coadded.npy and cov/cov_noise.npy (the
     covariance of the data sacc files cells_coadded.fits and
     cells_noise.fits), to put into the data sets (put_covariance);
  4. fiducial of the Hamimeche-Lewis likelihood, cov/fiducial.fits, from
     the section covariance: fiducial
       sims:  mean over the simulations of their cross-split coadded
              spectra (works for any simulation);
       model: BBPower model without moments (BBCompSep) at the parameters
              of the simulations (r and gaussian_fg of the config, A_lens =
              1); exact only if the simulations follow that model
              (Gaussian foregrounds without moment maps). Needs base_config.
Every step reuses what is already there (simulations and their spectra),
so a run that stopped can be relaunched with the same command. Progress on
the screen, the output of BBPower in cov/cov.log.

BBPower must be importable (python -m bbpower).
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import sacc
import yaml

from ..config import build_config, free_param_names, iter_param_entries
from ..models import Model
from ..paths import ANCILLARY_DIR, load_yaml
from ..version import code_version, version_text
from .maps import load_sim_config, run_sims

BANDS = ['LF1', 'LF2', 'MF1', 'MF2', 'UHF1', 'UHF2']


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── 2. spectra ────────────────────────────────────────────────────────────

def _inputs(data, out, cov, nside, nsplits, sims):
    """Input files of BBPowerSpecter / BBPowerSummarizer in out; returns
    their paths."""
    os.makedirs(out, exist_ok=True)
    f = {k: os.path.join(out, v) for k, v in [
        ('config', 'config_spectra.yml'), ('bpass', 'bpass_list.txt'),
        ('beams', 'beams_list.txt'), ('splits', 'splits_list.txt'),
        ('sims', 'sims_list.txt')]}
    with open(f['config'], 'w') as fh:
        yaml.safe_dump({'global': {'nside': nside, 'compute_dell': True},
                        'BBPowerSpecter': cov['BBPowerSpecter'],
                        'BBPowerSummarizer': cov['BBPowerSummarizer']},
                       fh, sort_keys=False)
    with open(f['bpass'], 'w') as fh:
        fh.writelines(f"{ANCILLARY_DIR}/bandpasses/SO_SAT_{b}.txt\n"
                      for b in BANDS)
    with open(f['beams'], 'w') as fh:
        fh.writelines(f"{ANCILLARY_DIR}/beams/SO_SAT_beam_{b}.txt\n"
                      for b in BANDS)
    with open(f['splits'], 'w') as fh:
        fh.writelines(f"{data}/obs_split{i}of{nsplits}.fits.gz\n"
                      for i in range(1, nsplits + 1))
    with open(f['sims'], 'w') as fh:
        fh.writelines(d + '\n' for d in sims)
    return f


def _bbpower_cmd(stage, f, **args):
    return ([sys.executable, '-m', 'bbpower', stage]
            + [f'--{k}={v}' for k, v in args.items()]
            + [f"--config={f['config']}"])


def _specter_cmd(f, out, cov):
    return _bbpower_cmd('BBPowerSpecter', f, splits_list=f['splits'],
                        masks_apodized=cov['mask'],
                        bandpasses_list=f['bpass'], sims_list=f['sims'],
                        beams_list=f['beams'],
                        cells_all_splits=os.path.join(out,
                                                      'cells_all_splits.fits'),
                        cells_all_sims=os.path.join(out, 'cells_all_sims.txt'),
                        mcm=os.path.join(out, 'mcm.dum'))


def _sims_in_parallel(data, out, cov, nside, nsplits, log, sims, nproc):
    """Spectra of the sims not yet computed (out/cells_all_splits_sim<i>.fits)
    with nproc BBPowerSpecter at a time, each on a group of sims in its own
    directory out/part<k> with the coupling matrices of out (computed
    first, once, by a BBPowerSpecter without sims); the results are moved
    to out with the index of the sim in the full list."""
    todo = [i for i in range(len(sims)) if not os.path.isfile(
        os.path.join(out, f'cells_all_splits_sim{i}.fits'))]
    if not todo:
        return
    if not glob.glob(os.path.join(out, 'mcm_*.fits')):
        f = _inputs(data, out, cov, nside, nsplits, [])
        cmd = _specter_cmd(f, out, cov)
        log.write(f"\n$ {' '.join(cmd)}   (coupling matrices)\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=log)
    nproc = min(nproc, len(todo))
    groups = [todo[k::nproc] for k in range(nproc)]
    say(f"  {len(todo)} sims in {nproc} parallel groups")
    procs = []
    for k, grp in enumerate(groups):
        part = os.path.join(out, f'part{k}')
        os.makedirs(part, exist_ok=True)
        for m in glob.glob(os.path.join(out, 'mcm_*.fits')):
            shutil.copy(m, part)
        f = _inputs(data, part, cov, nside, nsplits, [sims[i] for i in grp])
        plog = open(os.path.join(part, 'spectra.log'), 'w')
        procs.append((part, grp, plog, subprocess.Popen(
            _specter_cmd(f, part, cov), stdout=plog, stderr=plog)))
    failed = []
    for part, grp, plog, p in procs:
        p.wait()
        plog.close()
        with open(os.path.join(part, 'spectra.log')) as fh:
            log.write(f"\n# {part}: sims {grp}\n" + fh.read())
        for j, i in enumerate(grp):
            fj = os.path.join(part, f'cells_all_splits_sim{j}.fits')
            if os.path.isfile(fj):
                os.replace(fj, os.path.join(out,
                                            f'cells_all_splits_sim{i}.fits'))
        if p.returncode != 0:
            failed.append(part)
        else:
            shutil.rmtree(part)
    log.flush()
    if failed:
        raise RuntimeError(f"BBPowerSpecter failed in {failed} (log in "
                           "their spectra.log): rerun, the spectra already "
                           "made are kept")


def run_spectra(data, out, cov, nside, nsplits, log, sims=(),
                sims_cells=None, nproc=1):
    """
    BBPowerSpecter and BBPowerSummarizer, in out: spectra of the maps in
    the directory data (cells_all_splits.fits, cells_coadded.fits,
    cells_noise.fits, cells_coadded_total.fits), with the covariance of
      sims:       directories of sims whose spectra are computed here
                  (cells_all_splits_sim<i>.fits, cells_all_sims.txt; those
                  already there are reused), nproc BBPowerSpecter at a time
                  (groups of sims, the coupling matrices computed once), or
      sims_cells: list of the spectra of sims already computed.
    cov: section covariance of the config (mask, BBPowerSpecter,
    BBPowerSummarizer). The coupling matrices mcm_*.fits already in out are
    reused.
    """
    if sims and nproc > 1:
        _sims_in_parallel(data, out, cov, nside, nsplits, log, list(sims),
                          nproc)
    f = _inputs(data, out, cov, nside, nsplits, sims)

    def bbpower(cmd):
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=log)

    out_f = {k: os.path.join(out, k + ext) for k, ext in [
        ('cells_all_splits', '.fits'), ('cells_all_sims', '.txt'),
        ('cells_coadded_total', '.fits'), ('cells_coadded', '.fits'),
        ('cells_noise', '.fits'), ('cells_null', '.fits')]}
    bbpower(_specter_cmd(f, out, cov))
    if sims_cells:
        out_f['cells_all_sims'] = sims_cells
    bbpower(_bbpower_cmd('BBPowerSummarizer', f, splits_list=f['splits'],
                         bandpasses_list=f['bpass'],
                         **{k: out_f[k] for k in (
                             'cells_all_splits', 'cells_all_sims',
                             'cells_coadded_total', 'cells_coadded',
                             'cells_noise', 'cells_null')}))
    os.remove(out_f['cells_null'])          # large, not used


# ── 3. covariance ─────────────────────────────────────────────────────────

def save_covariance(spectra, cov_dir):
    """Covariance of spectra/cells_coadded.fits and cells_noise.fits saved
    in cov_dir (cov_coadded.npy, cov_noise.npy)."""
    for k in ('coadded', 'noise'):
        s = sacc.Sacc.load_fits(os.path.join(spectra, f'cells_{k}.fits'))
        np.save(os.path.join(cov_dir, f'cov_{k}.npy'), s.covariance.covmat)


def put_covariance(cov_dir, cells_coadded, cells_noise):
    """Puts the saved covariance into the sacc files of a data set (same
    tracers and bandpowers), in place of theirs."""
    for f, k in ((cells_coadded, 'coadded'), (cells_noise, 'noise')):
        s = sacc.Sacc.load_fits(f)
        cov = np.load(os.path.join(cov_dir, f'cov_{k}.npy'))
        if len(cov) != len(s.mean):
            raise ValueError(f"{f}: {len(s.mean)} data points, covariance "
                             f"{len(cov)}")
        s.add_covariance(cov, overwrite=True)
        s.save_fits(f, overwrite=True)


# ── 4. fiducial ───────────────────────────────────────────────────────────

def _split_indices(sim, cl_type, t1, t2):
    """Indices of the spectrum cl_type of tracers t1 x t2 in a sacc of split
    spectra (stored as t1 x t2, or as t2 x t1 with the polarizations
    swapped: cl_eb of t1 x t2 = cl_be of t2 x t1)."""
    with warnings.catch_warnings():      # empty selection: the other order
        warnings.simplefilter('ignore')
        ind = sim.indices(cl_type, (t1, t2))
    if len(ind) == 0:
        ind = sim.indices('cl_' + cl_type[4:2:-1], (t2, t1))
    return ind


def fiducial_from_sims(spectra, out):
    """Mean over the sims (spectra/cells_all_sims.txt) of their cross-split
    coadded spectra, in the format of spectra/cells_coadded.fits."""
    with open(os.path.join(spectra, 'cells_all_sims.txt')) as fh:
        files = [line.strip() for line in fh if line.strip()]
    template = sacc.Sacc.load_fits(os.path.join(spectra, 'cells_coadded.fits'))
    first = sacc.Sacc.load_fits(files[0])
    nsplits = len({t.split('_split')[1] for t in first.tracers})
    pairs = [(s1, s2) for s1 in range(1, nsplits + 1)
             for s2 in range(1, nsplits + 1) if s1 != s2]

    # for every spectrum of the template: its indices in the template and,
    # for each pair of different splits, its indices in the sims (the same
    # in every sim, all made by the same BBPowerSpecter run)
    blocks = []
    for cl_type in template.get_data_types():
        for t1, t2 in template.get_tracer_combinations(cl_type):
            ind = template.indices(cl_type, (t1, t2))
            sim_ind = [_split_indices(first, cl_type, f'{t1}_split{s1}',
                                      f'{t2}_split{s2}') for s1, s2 in pairs]
            blocks.append((ind, np.array(sim_ind)))

    mean = np.zeros(len(template.mean))
    for fname in files:
        spec = sacc.Sacc.load_fits(fname).mean
        for ind, sim_ind in blocks:
            mean[ind] += spec[sim_ind].mean(axis=0)
    mean /= len(files)
    for i, d in enumerate(template.data):
        d.value = mean[i]
    template.save_fits(out, overwrite=True)
    say(f"fiducial: mean of {len(files)} sims ({nsplits} splits, "
        "cross-split coadd)")


def fiducial_from_model(c, base_config, spectra, out, log):
    """BBPower model without moments (BBCompSep predicted_spectra) at the
    parameters of the sims: r and gaussian_fg of the config c."""
    fg = c['gaussian_fg']
    cfg = build_config(load_yaml(base_config),
                       Model(frozenset(), r_free=False), 'predicted_spectra')
    cs = cfg['BBCompSep']
    cs['predict_at_minimum'] = False
    cs['predict_to_sacc'] = True
    fixed = {'r_tensor': c['r'], 'beta_d': fg['beta_d'], 'temp_d': fg['T_d'],
             'amp_d_bb': fg['A_d_BB'], 'alpha_d_bb': fg['alpha_d'],
             'beta_s': fg['beta_s'], 'amp_s_bb': fg['A_s_BB'],
             'alpha_s_bb': fg['alpha_s'], 'epsilon_ds': 0.}
    entries = iter_param_entries(cs)
    for k, v in fixed.items():
        entries[k][1:] = ['fixed', [float(v)]]
    if free_param_names(cs):
        raise ValueError(f"model fiducial: free parameters left "
                         f"{free_param_names(cs)}")
    tmp = tempfile.mkdtemp()
    try:
        cfg_path = os.path.join(tmp, 'config.yml')
        with open(cfg_path, 'w') as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        cells = os.path.join(spectra, 'cells_coadded.fits')
        cmd = [sys.executable, '-m', 'bbpower', 'BBCompSep',
               f"--cells_coadded={cells}",
               f"--cells_noise={os.path.join(spectra, 'cells_noise.fits')}",
               f"--cells_fiducial={cells}", f"--cells_coadded_cov={cells}",
               f"--output_dir={tmp}", f"--config_copy={tmp}/cc.yml",
               f"--config={cfg_path}"]
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=log)
        shutil.copy(os.path.join(tmp, 'cells_model.fits'), out)
    finally:
        shutil.rmtree(tmp)
    say("fiducial: BBPower model at the parameters of the sims")


# ── all ───────────────────────────────────────────────────────────────────

def make_covariance(config):
    """All the steps above for the config (yaml file): simulation
    parameters, section run (root, seeds, nproc), section covariance."""
    from ..read_config import as_run, cov_sims
    rc = as_run(config)
    raw = (cov_sims(rc) if rc is not None else
           dict(config) if isinstance(config, dict) else load_yaml(config))
    label = config if isinstance(config, str) else 'dict'
    if 'covariance' not in raw:
        raise KeyError(f"{label}: section covariance missing")
    cov = raw.pop('covariance')
    for k in ('mask', 'BBPowerSpecter', 'BBPowerSummarizer', 'fiducial'):
        if k not in cov:
            raise KeyError(f"{label}: covariance: {k} missing")
    if cov['fiducial'] not in ('sims', 'model'):
        raise ValueError("covariance: fiducial must be sims or model")
    c = load_sim_config(raw)
    if 'maps_from' in raw['run']:
        # maps of an old run: its parameters (for the model fiducial)
        old = os.path.join(os.path.expanduser(raw['run']['maps_from']),
                           'cov', 'sims', 'sims_config.yml')
        if os.path.isfile(old):
            with open(old) as fh:
                c = yaml.safe_load(fh)
    elif raw['run'].get('blind') or c['pysm']:
        raise ValueError("covariance: Gaussian simulations, not blind")
    root = os.path.abspath(os.path.expanduser(raw['run']['root']))
    cov_dir = os.path.join(root, 'cov')
    spectra = os.path.join(cov_dir, 'spectra')

    say(f"1/4 simulations in {cov_dir}/sims")
    if run_sims(raw, subdir=os.path.join('cov', 'sims')):
        sys.exit("some simulations failed: rerun the same command")
    with open(os.path.join(cov_dir, 'sims', 'sims_list.txt')) as fh:
        sims = [line.strip() for line in fh if line.strip()]

    with open(os.path.join(cov_dir, 'cov.log'), 'a') as log:
        log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}  "
                  f"make_covariance, config "
                  f"{os.path.abspath(label) if label != 'dict' else label}\n"
                  f"# code: {version_text(code_version())}\n")
        say(f"2/4 spectra of {len(sims)} sims (BBPowerSpecter, "
            f"BBPowerSummarizer) in {spectra}; output of BBPower in "
            f"{cov_dir}/cov.log")
        run_spectra(sims[0], spectra, cov, c['nside'], c['nsplits'], log,
                    sims=sims, nproc=int(raw['run'].get('nproc', 1)))
        # settings of the spectra, for those of the data sets (bbsure-spectra)
        with open(os.path.join(cov_dir, 'spectra_settings.yml'), 'w') as fh:
            yaml.safe_dump(dict(cov, nside=c['nside'], nsplits=c['nsplits'],
                                mask=os.path.abspath(cov['mask'])),
                           fh, sort_keys=False)

        say(f"3/4 covariance: {cov_dir}/cov_coadded.npy, cov_noise.npy")
        save_covariance(spectra, cov_dir)

        fid = os.path.join(cov_dir, 'fiducial.fits')
        say(f"4/4 fiducial ({cov['fiducial']}): {fid}")
        if cov['fiducial'] == 'sims':
            fiducial_from_sims(spectra, fid)
        else:
            fiducial_from_model(c, cov['base_config'], spectra, fid, log)
    say("done")

