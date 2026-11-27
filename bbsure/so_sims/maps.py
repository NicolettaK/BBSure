"""
Simulated SO SAT observations: CMB + foregrounds (Gaussian, optionally with
spatially varying spectral parameters, or PySM), made at a higher nside and
brought to the nside of the analysis (optionally without E modes), smoothed
with the SAT beams, plus SO V3 noise; one map file per split.
"""
import contextlib
import os
import time

import healpy as hp
import numpy as np
import yaml

from ..paths import load_yaml
from ..version import code_version, version_text
from . import noise_calc as nc
from .sky import (BAND_NAMES, check_fg_params, get_beta_cls, get_cmb_spectra,
                  get_dust_beta_derivs, get_dust_u_derivs, get_fg_spectra,
                  get_pysm_fg, get_seds, get_synch_beta_derivs,
                  harmonic_downgrade_qu, load_fg_params)


SIM_KEYS = ('nside', 'nside_in', 'nsplits', 'no_e', 'r', 'no_cmb', 'pysm',
            'gaussian_fg', 'amp_beta', 'gamma_beta', 'beta_seed',
            'amp_beta_s', 'gamma_beta_s', 'beta_seed_s', 'amp_u', 'gamma_u',
            'u_seed', 'rho_bu', 'sensitivity', 'one_over_f', 'hits_noise',
            'kludge', 'no_noise')
SENSITIVITY = {'baseline': 1, 'goal': 2}          # sensitivity_mode of V3
ONE_OVER_F = {'pessimistic': 0, 'optimistic': 1}   # one_over_f_mode of V3


def load_sim_config(config, **overrides):
    """
    Parameters of the simulations: config (yaml file or dict, as made by
    bbsure/read_config.py from the sections maps and covariance / data of a
    run config) with all the keys SIM_KEYS (gaussian_fg only with Gaussian
    foregrounds; the sections run and plan, used by run_sims and
    make_plan, are ignored), the values of overrides in place of those of
    the file. gaussian_fg is read with load_fg_params if it is a path.
    """
    c = dict(config) if isinstance(config, dict) else load_yaml(config)
    c.pop('run', None)
    c.pop('plan', None)
    unknown = (set(c) | set(overrides)) - set(SIM_KEYS)
    # gaussian_fg: only with Gaussian foregrounds
    missing = set(SIM_KEYS) - set(c) - set(overrides) - {'gaussian_fg'}
    if unknown or missing:
        raise KeyError(f"Simulation config: missing {sorted(missing)}, "
                       f"unknown {sorted(unknown)}")
    c.update(overrides)
    if c['pysm'] in ('', 'gaussian'):
        c['pysm'] = None                       # Gaussian foregrounds
    fg = c.get('gaussian_fg')
    if fg is None and not c['pysm']:
        raise KeyError("Simulation config: gaussian_fg needed for the "
                       "Gaussian foregrounds (pysm null or gaussian)")
    c['gaussian_fg'] = (None if fg is None else load_fg_params(fg)
                        if isinstance(fg, str) else check_fg_params(fg))
    for key, allowed in [('sensitivity', SENSITIVITY),
                         ('one_over_f', ONE_OVER_F)]:
        if c[key] not in allowed:
            raise ValueError(f"{key} = {c[key]!r}: one of {list(allowed)}")
    if c['nside_in'] < 2 * c['nside']:
        raise ValueError(f"nside_in = {c['nside_in']} must be >= 2 nside = "
                         f"{2 * c['nside']} (E/B separation of the downgrade)")
    if c['pysm'] and (c['amp_beta'] > 0 or c['amp_beta_s'] > 0
                      or c['amp_u'] > 0):
        raise ValueError("delta-beta / delta-u maps cannot be combined "
                         "with pysm")
    return c


def generate_maps(config, seed, output_dir, verbose=True, log=None,
                  blind=False, **overrides):
    """
    Generates and saves the observed maps of all the splits in output_dir:
    obs_split<i>of<nsplits>.fits.gz, [nfreq x (Q, U), npix] at nside in
    uK_CMB, and the delta-beta / delta-u maps used (dbeta.fits.gz,
    dbeta_s.fits.gz, du.fits.gz, at nside).

    config: yaml file (or dict) with all the parameters of the simulation,
    described in configs/run_example.yml; overrides: parameters
    with the same names, in place of those of config (e.g. r=0.01,
    pysm='d10s5'). seed: random numbers of CMB, Gaussian foregrounds and
    noise.

    Signal (CMB + foregrounds): made at nside_in, with E and B modes, then
    brought to nside with harmonic_downgrade_qu (alm up to 3 nside - 1,
    band-limited like the noise) and smoothed with the SAT beams. no_e:
    the E modes of the signal are removed in this downgrade, where map2alm
    at nside_in separates E and B accurately (the noise keeps its E modes).

    Foregrounds: Gaussian dust and synchrotron (get_fg_spectra, with the
    SEDs of get_seds), or the PySM maps (get_pysm_fg, cached). For a given
    seed (and nside_in) CMB and noise are the same in all cases.

    With amp_beta > 0 a Gaussian map delta-beta(n) of the dust spectral
    index, uncorrelated with the dust, with the spectrum of the BBPower
    moments (get_beta_cls), is added and the SED is applied pixel by pixel
    at second order:
        d_nu(n) = d(n) * [S0 + dbeta(n) * S1 + 1/2 * dbeta(n)^2 * S2]
    which is the model of Azzoni et al. 2021 (1x1 and 0x2 terms). The
    delta-beta map uses a separate RNG (beta_seed, default seed + 100000):
    CMB, dust, synch and noise stay identical to the amp_beta = 0 case with
    the same seed.
    amp_beta_s / gamma_beta_s do the same for the synchrotron (independent
    delta-beta_s map, default seed + 200000).
    amp_u / gamma_u add a map of ut = T_d * delta(1/T) for the dust,
    independent of delta-beta (default seed + 300000), or correlated with it
    with rho_bu != 0 (C^bu = rho sqrt(C^bb C^uu)), with the SED at second
    order in (beta, ut), mixed term delta-beta * delta-ut included.

    Noise: SO V3 SAT, made at nside, independent in each split (variance
    nsplits times that of the coadd); with hits_noise it follows the hits
    map (see below).

    no_cmb / no_noise: test, maps without CMB / without noise (the random
    numbers are drawn anyway, so the other components do not change).

    verbose: details of the run on the screen (False: nothing printed).
    log: open file of a group of simulations (open_sims_log): one line per
    simulation (date, seed, overrides, output_dir) and the PySM cache files
    reused; None: no log.
    blind: r and foregrounds never shown: nothing printed, only seed and
    output_dir in the log (no overrides, no PySM cache files).
    """
    c = load_sim_config(config, **overrides)
    os.makedirs(output_dir, exist_ok=True)
    if log is not None:
        shown = {} if blind else overrides
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  seed {seed}  "
                  + ''.join(f'{k}={v}  ' for k, v in shown.items())
                  + f"-> {output_dir}\n")
        log.flush()
    with contextlib.ExitStack() as stack:
        if blind or not verbose:
            devnull = stack.enter_context(open(os.devnull, 'w'))
            stack.enter_context(contextlib.redirect_stdout(devnull))
        _make_maps(c, seed, output_dir, None if blind else log)


BLIND_KEYS = ('r', 'pysm')        # never shown in a blind run


def _shown(c, blind):
    """Parameters c as written in logs and files: r and pysm 'hidden' if
    blind."""
    return {k: ('hidden' if blind and k in BLIND_KEYS else v)
            for k, v in c.items()}


def open_sims_log(fname, config, blind=False, **overrides):
    """
    Log of a group of simulations (e.g. the covariance sims, or the sets of
    a validation): opens fname (appending, e.g. when failed sims are
    rerun), writes the date, the config and all the parameters used
    (config with overrides, the ones common to the group) and returns the
    open file, to pass to generate_maps(log=...) and close at the end
    (blind: r and pysm written as hidden):
        with open_sims_log('<dir>/sims.log', config) as log:
            for seed in seeds:
                generate_maps(config, seed, f'<dir>/s{seed}', log=log)
    """
    c = _shown(load_sim_config(config, **overrides), blind)
    os.makedirs(os.path.dirname(os.path.abspath(fname)), exist_ok=True)
    log = open(fname, 'a')
    log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}  "
              f"bbsure.so_sims, config: "
              f"{config if isinstance(config, str) else 'dict'}"
              f", overrides: {_shown(overrides, blind) or 'none'}"
              f"{', BLIND' if blind else ''}\n# code: "
              f"{version_text(code_version())}\n# parameters:\n#   "
              + yaml.safe_dump(c, sort_keys=False).rstrip()
              .replace('\n', '\n#   ') + '\n')
    log.flush()
    return log


def link_maps(raw, subdir='sims', verbose=True):
    """
    The maps of an old run (run: maps_from: <old root>) instead of new
    simulations: <old>/<subdir>/<name> linked (not copied) in
    <root>/<subdir>/<name>, its sims_config.yml copied and sims_list.txt
    written; for the data sets (subdir sims) also its plan, in truth/
    (blind: run: blind true, the old run must be blind too) or plan/.
    nside and nsplits must be those of the old simulations.
    """
    import shutil
    run = raw['run']
    root = os.path.abspath(os.path.expanduser(run['root']))
    old = os.path.abspath(os.path.expanduser(run['maps_from']))
    src, out = os.path.join(old, subdir), os.path.join(root, subdir)
    if src == out:
        raise ValueError(f"maps_from: {old} is the root of this run")
    for f in ('sims_list.txt', 'sims_config.yml'):
        if not os.path.isfile(os.path.join(src, f)):
            raise FileNotFoundError(f"maps_from: {src}/{f} not found (no "
                                    "simulations there)")
    with open(os.path.join(src, 'sims_config.yml')) as f:
        old_c = yaml.safe_load(f)
    for k in ('nside', 'nsplits'):
        if old_c.get(k) != raw.get(k):
            raise ValueError(f"maps_from: {k} = {old_c.get(k)} in {src}, "
                             f"but maps: {k} = {raw.get(k)}")
    blind = bool(run.get('blind', False))
    if subdir == 'sims':
        t_old = os.path.join(old, 'truth', 'plan.csv')
        if blind != os.path.isfile(t_old):
            raise ValueError(f"maps_from: {old} is "
                             f"{'' if os.path.isfile(t_old) else 'not '}"
                             f"blind, but sims: blind: {str(blind).lower()}")
        for part in (('truth', 'plan.csv'), ('plan', 'sets.csv'),
                     ('plan', 'plan.csv')):
            f = os.path.join(old, *part)
            if os.path.isfile(f):
                dest = os.path.join(root, *part)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy(f, dest)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(src, 'sims_list.txt')) as f:
        dirs = [line.strip() for line in f if line.strip()]
    names = []
    for d in dirs:
        n = os.path.basename(d.rstrip('/'))
        link = os.path.join(out, n)
        if not os.path.exists(link):
            os.symlink(d, link)
        names.append(n)
    with open(os.path.join(out, 'sims_list.txt'), 'w') as f:
        f.writelines(os.path.join(out, n) + '\n' for n in names)
    shutil.copy(os.path.join(src, 'sims_config.yml'),
                os.path.join(out, 'sims_config.yml'))
    with open(os.path.join(out, 'sims.log'), 'a') as log:
        log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}  maps of "
                  f"{len(names)} simulations linked from {src} (no new "
                  f"simulation); code: {version_text(code_version())}\n")
    if verbose:
        print(f"==> {len(names)} simulations linked from {src} in {out}")


def parse_seeds(seeds):
    """Seeds of the section run: an integer, a list, or 'first-last'."""
    if isinstance(seeds, int):
        return [seeds]
    if isinstance(seeds, str):
        first, last = (int(x) for x in seeds.split('-'))
        return list(range(first, last + 1))
    return [int(x) for x in seeds]


def sims_of_run(run):
    """
    Simulations of the section run of a config, as a list of
    (name, seed, overrides) and blind (True/False). The section has exactly
    one of:
      seeds:      one seed, a list, or 'first-last': all with the
                  parameters of the config, in s<seed>;
      sets:       list of {name, seed, and any parameter of the config,
                  e.g. r, pysm} in place of the config, in <name>
                  (default s<seed>);
      plan:       csv file with columns name, seed, r, pysm (gaussian or
                  empty: Gaussian foregrounds), written by bbsure-plan; with
                  blind: true (also: blind_plan: <file>) r and pysm are
                  never shown (the file stays unopened, in <root>/truth/).
                  Relative paths: from root.
    """
    if 'blind_plan' in run:             # blind_plan: <file> = plan, blind
        run = dict(run, plan=run['blind_plan'], blind=True)
        run.pop('blind_plan')
    modes = [k for k in ('seeds', 'sets', 'plan') if k in run]
    if len(modes) != 1:
        raise KeyError("Section run: exactly one of seeds, sets, plan "
                       f"(found {modes or 'none'})")
    if 'seeds' in run:
        sims = [(f's{s}', s, {}) for s in parse_seeds(run['seeds'])]
    elif 'sets' in run:
        sims = []
        for d in run['sets']:
            over = {k: v for k, v in d.items() if k not in ('name', 'seed')}
            sims.append((str(d.get('name', f"s{d['seed']}")), int(d['seed']),
                         over))
    else:
        import csv
        plan = os.path.join(os.path.expanduser(run['root']),
                            os.path.expanduser(run['plan']))
        with open(plan) as f:
            sims = [(row['name'], int(row['seed']),
                     {'r': float(row['r']), 'pysm': row['pysm']})
                    for row in csv.DictReader(f)]
    names = [n for n, _, _ in sims]
    if len(set(names)) != len(names):
        raise ValueError("Section run: two simulations with the same name")
    return sims, 'plan' in run and bool(run.get('blind', False))


def _run_one(args):
    """One simulation of run_sims (in a worker process): None if it went
    well, else the error (without its text if blind)."""
    config, seed, sim_dir, log_file, verbose, blind, over = args
    try:
        with open(log_file, 'a') as log:
            generate_maps(config, seed, sim_dir, verbose=verbose, log=log,
                          blind=blind, **over)
        return None
    except Exception as e:                            # noqa: BLE001
        return type(e).__name__ + ('' if blind else f": {e}")


def run_sims(config, verbose=True, subdir='sims'):
    """
    All the simulations of a config (bbsure-sims, or from Python): a run
    config (its section sims, see bbsure/read_config.py), or the
    simulation parameters with a section run,
        root:       directory of all the outputs (outside the repository);
                    the simulations go in <root>/<subdir>/<name> (subdir:
                    sims, cov/sims for the covariance)
        seeds / sets / plan (+ blind): which simulations (see
                    sims_of_run)
        nproc:      simulations run in parallel
    Writes in <root>/<subdir>:
      - sims_config.yml: the parameters of the config (r and pysm hidden if
        blind). If it is already there with other parameters, nothing is
        done (use another output_dir);
      - sims.log: one log for the group (open_sims_log), one line per
        simulation;
      - sims_list.txt: the directories of all the simulations (input of
        the spectra of the covariance).
    The simulations already there (last split written) are skipped; those
    that fail are listed at the end and can be rerun with the same config.
    verbose: progress on the screen (the details of each simulation only
    with nproc = 1 and not blind).
    """
    from multiprocessing import Pool
    from ..read_config import as_run, sims_config

    rc = as_run(config)
    if rc is not None:                  # run config: its section sims
        config = sims_config(rc)
    raw = dict(config) if isinstance(config, dict) else load_yaml(config)
    if 'run' not in raw:
        raise KeyError("Simulation config: section run missing")
    run = raw['run']
    if 'maps_from' in run:              # maps of an old run: no simulation
        link_maps(raw, subdir, verbose)
        return {}
    sims, blind = sims_of_run(run)
    out = os.path.join(os.path.abspath(os.path.expanduser(run['root'])),
                       subdir)
    nproc = int(run.get('nproc', 1))
    c = load_sim_config(raw)
    for _, _, over in sims:                 # parameters of every simulation
        load_sim_config(c, **over)

    os.makedirs(out, exist_ok=True)
    used = os.path.join(out, 'sims_config.yml')
    shown = _shown(c, blind)
    if os.path.isfile(used):
        with open(used) as f:
            if yaml.safe_load(f) != shown:
                raise ValueError(f"{out} has simulations made with other "
                                 f"parameters ({used}): use another root")
    else:
        with open(used, 'w') as f:
            yaml.safe_dump(shown, f, sort_keys=False)

    log_file = os.path.join(out, 'sims.log')
    open_sims_log(log_file, c, blind=blind).close()
    last = f"obs_split{c['nsplits']}of{c['nsplits']}.fits.gz"
    todo = [(n, s, o) for n, s, o in sims
            if not os.path.isfile(os.path.join(out, n, last))]
    if verbose:
        print(f"==> {len(sims)} simulations in {out}"
              f"{' (blind)' if blind else ''}: {len(todo)} to make, "
              f"{len(sims) - len(todo)} already there ({nproc} at a time)")

    jobs = [(c, s, os.path.join(out, n), log_file,
             verbose and nproc == 1, blind, o) for n, s, o in todo]
    failed = {}
    with Pool(nproc) as pool:
        for i, ((n, _, _), err) in enumerate(
                zip(todo, pool.imap(_run_one, jobs)), 1):
            if err:
                failed[n] = err
            if verbose:
                print(f"    {n}: {'FAILED ' + err if err else 'done'} "
                      f"({i}/{len(todo)})", flush=True)

    with open(os.path.join(out, 'sims_list.txt'), 'w') as f:
        f.writelines(f"{os.path.join(out, n)}\n" for n, _, _ in sims
                     if n not in failed)
    if failed:
        with open(log_file, 'a') as log:
            log.writelines(f"FAILED {n}: {e}\n" for n, e in failed.items())
    if verbose:
        print(f"==> {len(sims) - len(failed)} simulations ok, "
              f"{len(failed)} failed"
              + (f": {sorted(failed)}" if failed else '')
              + f"; list in {out}/sims_list.txt")
    return failed


def _make_maps(c, seed, output_dir, log=None):
    """Body of generate_maps, with the parameters c of load_sim_config."""
    nside, nside_in, nsplits, r = (c['nside'], c['nside_in'], c['nsplits'],
                                   c['r'])
    no_e, no_cmb, no_noise = c['no_e'], c['no_cmb'], c['no_noise']
    pysm = c['pysm']
    fg_params = None if pysm else c['gaussian_fg']
    sens_mode = SENSITIVITY[c['sensitivity']]
    one_over_f = ONE_OVER_F[c['one_over_f']]
    hits_noise, kludge = c['hits_noise'], c['kludge']

    np.random.seed(seed)
    lmax = 3 * nside - 1
    lmax_in = 3 * nside_in - 1
    npix = hp.nside2npix(nside)
    cl0 = np.zeros(lmax + 1)
    nfreq = len(BAND_NAMES)

    print(f"  seed={seed}, nside={nside} (signal made at nside_in="
          f"{nside_in}), lmax={lmax}, r={r}")
    if no_e:
        print("  signal without E modes (no_e): removed in the downgrade "
              f"from {nside_in} to {nside}")

    def downgrade(q, u):
        return harmonic_downgrade_qu(q, u, nside, pixwin=False, no_e=no_e)

    # CMB (SED = 1 in uK_CMB in all the bands)
    clee_cmb, clbb_cmb = get_cmb_spectra(lmax_in, r=r)
    cl0_in = np.zeros(lmax_in + 1)
    alm_cmb = hp.synalm([cl0_in, clee_cmb, clbb_cmb, cl0_in, cl0_in, cl0_in],
                        new=True)
    map_cmb = downgrade(*hp.alm2map(alm_cmb, nside_in)[1:])   # [2, npix]
    if no_cmb:
        map_cmb *= 0.
        print("  no CMB (no_cmb)")

    # Gaussian dust and synchrotron: drawn also with pysm (with zero
    # spectra: same random numbers), so that the noise does not depend on
    # the foregrounds
    if fg_params:
        cldee, cldbb, clsee, clsbb = get_fg_spectra(lmax_in, fg_params)
    else:
        cldee = cldbb = clsee = clsbb = cl0_in
    alm_dust = hp.synalm([cl0_in, cldee, cldbb, cl0_in, cl0_in, cl0_in],
                         new=True)
    alm_synch = hp.synalm([cl0_in, clsee, clsbb, cl0_in, cl0_in, cl0_in],
                          new=True)

    if pysm:
        fg_freq = get_pysm_fg(pysm, nside, nside_in, no_e=no_e, log=log)
        print(f"  foregrounds: PySM {pysm}")
    else:
        fg_in = gaussian_fg(
            alm_dust, alm_synch, nside_in, seed, fg_params,
            **{k: c[k] for k in ('amp_beta', 'gamma_beta', 'beta_seed',
                                 'amp_beta_s', 'gamma_beta_s', 'beta_seed_s',
                                 'amp_u', 'gamma_u', 'u_seed', 'rho_bu')})
        fg_freq = np.array([downgrade(q, u) for q, u in fg_in['fg']])
        for fname, alm in fg_in['maps'].items():
            # delta-beta / delta-u maps saved at nside (alm up to lmax)
            alm = hp.resize_alm(alm, lmax_in, lmax_in, lmax, lmax)
            hp.write_map(os.path.join(output_dir, fname),
                         hp.alm2map(alm, nside), overwrite=True,
                         dtype=np.float32)
    map_freq = map_cmb[None, :, :] + fg_freq            # [nfreq, 2, npix]

    # SAT beams (on the signal only)
    fwhm_arr = nc.Simons_Observatory_V3_SA_beam_FWHM()
    for i_f, fwhm_arcmin in enumerate(fwhm_arr):
        fwhm_rad = fwhm_arcmin * np.pi / 180. / 60.
        for i_p in [0, 1]:
            map_freq[i_f, i_p, :] = hp.smoothing(map_freq[i_f, i_p, :],
                                                 fwhm=fwhm_rad)

    fsky = 0.1
    nell_arr = np.zeros([nfreq, lmax + 1])
    _, nell_arr[:, 2:], _ = nc.Simons_Observatory_V3_SA_noise(
        sens_mode, one_over_f, 1, fsky, lmax + 1, 1, include_beam=False,
        include_kludge=kludge)
    print(f"  noise: {c['sensitivity']}, 1/f {c['one_over_f']}, "
          f"kludge={kludge}")

    # Noise following the hits: sigma(n) = sigma_0 * sqrt(<h> / (fsky h(n))),
    # with sigma_0 the SO level for fsky. Conserves the total observing time
    # (sum 1/sigma^2 as in the uniform case over fsky); zero outside the
    # footprint.
    noise_scale = np.ones(npix)
    if hits_noise:
        h = hp.ud_grade(hp.read_map(hits_noise), nside)
        h = h / h.max()
        h[h < 1e-3] = 0.          # edges of the C -> G rotation (make_mask.py)
        noise_scale = np.zeros(npix)
        good = h > 0
        noise_scale[good] = np.sqrt(np.mean(h) / (fsky * h[good]))
        print(f"  noise scaled with hits ({hits_noise}): <h> = "
              f"{np.mean(h):.4f}, sigma/sigma_0 in "
              f"[{noise_scale[good].min():.2f}, {noise_scale[good].max():.1f}]")

    for i_s in range(nsplits):
        map_noise = np.zeros([nfreq, 2, npix])
        for i_f in range(nfreq):
            _, mpq, mpu = hp.synfast(
                [cl0, nell_arr[i_f], nell_arr[i_f], cl0, cl0, cl0],
                nside, new=True)
            map_noise[i_f, 0, :] = mpq * np.sqrt(nsplits) * noise_scale
            map_noise[i_f, 1, :] = mpu * np.sqrt(nsplits) * noise_scale
        if no_noise:
            map_noise[:] = 0.

        obs = (map_freq + map_noise).reshape([nfreq * 2, npix])
        fname = os.path.join(output_dir,
                             f'obs_split{i_s+1}of{nsplits}.fits.gz')
        hp.write_map(fname, obs, overwrite=True, dtype=np.float32)
        print(f"    written: {fname}")

    print(f"  Seed {seed} done.")


def gaussian_fg(alm_dust, alm_synch, nside, seed, params,
                amp_beta=0., gamma_beta=-3., beta_seed=None,
                amp_beta_s=0., gamma_beta_s=-3., beta_seed_s=None,
                amp_u=0., gamma_u=-3., u_seed=None, rho_bu=0.):
    """
    Gaussian foregrounds per band at nside (generate_maps calls it at
    nside_in), from the alm of dust and synchrotron, with the delta-beta /
    delta-u maps described in generate_maps (alm up to 3 nside - 1, own
    seeds; SEDs applied pixel by pixel). params: foreground parameters
    (see generate_maps). Returns a dict:
      'fg':   foregrounds per band [nfreq, 2, npix];
      'maps': alm of the delta maps, by file name (dbeta.fits.gz,
              dbeta_s.fits.gz, du.fits.gz).
    """
    lmax = 3 * nside - 1
    nfreq = len(BAND_NAMES)
    comp = {1: hp.alm2map(alm_dust, nside)[1:],               # [2, npix]
            2: hp.alm2map(alm_synch, nside)[1:]}

    seds = get_seds(params)
    print(f"  SED dust:  {np.round(seds[1], 4)}")
    print(f"  SED synch: {np.round(seds[2], 4)}")
    fg = np.array([seds[1, i] * comp[1] + seds[2, i] * comp[2]
                   for i in range(nfreq)])
    maps = {}

    def sigma2(cl):
        return np.sum((2 * np.arange(lmax + 1) + 1) * cl) / (4 * np.pi)

    # delta-beta maps: (component, amp, gamma, seed, derivatives, file)
    beta_maps = [
        (1, amp_beta, gamma_beta,
         seed + 100000 if beta_seed is None else beta_seed,
         get_dust_beta_derivs, 'dbeta.fits.gz'),
        (2, amp_beta_s, gamma_beta_s,
         seed + 200000 if beta_seed_s is None else beta_seed_s,
         get_synch_beta_derivs, 'dbeta_s.fits.gz'),
    ]
    dbeta_dust = None
    alm_beta_dust, cl_beta_dust = None, None
    for i_c, amp, gamma, bseed, derivs, fname in beta_maps:
        if amp <= 0:
            continue
        cl_beta = get_beta_cls(lmax, amp, gamma)
        state = np.random.get_state()
        np.random.seed(bseed)
        alm = hp.synalm(cl_beta, new=True)
        np.random.set_state(state)
        dbeta = hp.alm2map(alm, nside)
        S1, S2 = derivs(params)
        if i_c == 1:
            dbeta_dust, alm_beta_dust, cl_beta_dust = dbeta, alm, cl_beta
        print(f"  delta-beta map ({'dust' if i_c == 1 else 'synch'}): "
              f"amp={amp}, gamma={gamma}, rms={np.std(dbeta):.4f}, "
              f"expected sigma2={sigma2(cl_beta):.3e}")
        # first- and second-order term, pixel by pixel (Q and U)
        for i_f in range(nfreq):
            fg[i_f] += comp[i_c] * (dbeta * S1[i_f]
                                    + 0.5 * dbeta**2 * S2[i_f])
        maps[fname] = alm

    # dust temperature map: ut = T_d * delta(1/T); with rho_bu != 0
    # correlated with the dust delta-beta: C^bu = rho sqrt(C^bb C^uu)
    if amp_u > 0:
        cl_u = get_beta_cls(lmax, amp_u, gamma_u)
        state = np.random.get_state()
        np.random.seed(seed + 300000 if u_seed is None else u_seed)
        if rho_bu == 0:
            alm_u = hp.synalm(cl_u, new=True)
        else:
            if alm_beta_dust is None:
                raise ValueError("rho_bu needs the dust delta-beta map "
                                 "(amp_beta)")
            ratio = np.zeros(lmax + 1)
            ok = cl_beta_dust > 0
            ratio[ok] = np.sqrt(cl_u[ok] / cl_beta_dust[ok])
            alm_g = hp.synalm((1 - rho_bu**2) * cl_u, new=True)
            alm_u = hp.almxfl(alm_beta_dust, rho_bu * ratio) + alm_g
        np.random.set_state(state)
        dut = hp.alm2map(alm_u, nside)
        if rho_bu != 0:
            print(f"  delta-u correlated with delta-beta: rho = {rho_bu}, "
                  f"map correlation = {np.corrcoef(dut, dbeta_dust)[0, 1]:.3f}")
        S1u, S2u, Sbu = get_dust_u_derivs(params)
        print(f"  delta-u map (dust): amp={amp_u}, gamma={gamma_u}, "
              f"rms={np.std(dut):.4f} (~ rms dT/T), "
              f"expected sigma2={sigma2(cl_u):.3e}")
        for i_f in range(nfreq):
            corr = dut * S1u[i_f] + 0.5 * dut**2 * S2u[i_f]
            if dbeta_dust is not None:
                corr = corr + dbeta_dust * dut * Sbu[i_f]
            fg[i_f] += comp[1] * corr
        maps['du.fits.gz'] = alm_u

    return {'fg': fg, 'maps': maps}
