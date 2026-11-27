"""
The config of a run: ONE yaml file, grouped by meaning (see
configs/run_example.yml), read by all the commands:

    root        directory of all the outputs (written once)
    nproc       processes in parallel (simulations, spectra)
    maps        how the maps are made, the same for everything: nside,
                nside_in, nsplits, no_e, noise (sensitivity, one_over_f,
                hits, kludge); optional tests no_cmb, no_noise
    spectra     how the spectra are made, the same for everything: mask,
                BBPowerSpecter, BBPowerSummarizer
    covariance  bbsure-cov: seeds and its sky (r, foregrounds,
                gaussian_fg, optional moments), or maps_from (the maps of an
                old run); fiducial
    sims        bbsure-plan / bbsure-sims / bbsure-spectra: the simulated
                data sets. blind (true: r and sky of the sets never shown,
                only with a plan or maps_from; false: everything visible),
                then one of plan (r and sky of each set drawn by
                bbsure-plan), seeds, sets (with seeds or sets also their
                sky: r, foregrounds, gaussian_fg, moments) or maps_from
                (the maps and the plan of an old run, no simulation)
    tree        bbsure-tree / bbsure-profile: the analysis. data: sims (the
                spectra of the sets of the section sims) or the spectra
                already made (name, cells_coadded, cells_noise,
                cells_coadded_cov, cells_fiducial, all required);
                base_config,
                thresholds, moments, evidence, emcee, run,
                profile_scheme, frequency_split

The sky of the simulations: r; foregrounds (gaussian, or PySM presets e.g.
d10s5); gaussian_fg (parameters of the Gaussian foregrounds, or the path of
a yaml file with them; only with gaussian); moments (optional, Gaussian
foregrounds only: maps of delta-beta / delta-u, amp_beta, gamma_beta, ...;
all 0 by default).

Only the sections a command needs must be there (e.g. root and tree to
analyse real data already prepared). The functions below turn the sections
into the input of the functions that do the work.
"""
import copy
import os

from .paths import load_yaml

SECTIONS = ('root', 'nproc', 'maps', 'spectra', 'covariance', 'sims',
            'tree')
SKY_KEYS = ('r', 'foregrounds', 'gaussian_fg', 'moments')
COV_KEYS = ('seeds', 'maps_from', 'fiducial') + SKY_KEYS
SIMS_KEYS = ('blind', 'plan', 'seeds', 'sets', 'maps_from') + SKY_KEYS
MAPS_KEYS = ('nside', 'nside_in', 'nsplits', 'no_e', 'noise', 'no_cmb',
             'no_noise')
NOISE_KEYS = ('sensitivity', 'one_over_f', 'hits', 'kludge')
# maps of spatially varying spectral parameters: off by default
MOMENT_DEFAULTS = dict(amp_beta=0., gamma_beta=-3., beta_seed=None,
                       amp_beta_s=0., gamma_beta_s=-3., beta_seed_s=None,
                       amp_u=0., gamma_u=-3., u_seed=None, rho_bu=0.)


def load_run(config):
    """The run config (yaml file or dict, not modified), its sections
    checked."""
    c = (copy.deepcopy(config) if isinstance(config, dict)
         else load_yaml(config))
    unknown = set(c) - set(SECTIONS)
    if unknown:
        raise KeyError(f"run config: unknown sections {sorted(unknown)} "
                       f"(sections: {', '.join(SECTIONS)})")
    if 'root' not in c:
        raise KeyError("run config: root missing")
    check_consistency(c)
    return c


def check_consistency(c):
    """The values written both in the run config and in the BBPower model
    of the tree (tree: base_config) must agree: nside (maps: nside, global:
    nside) and the number of covariance simulations (covariance: seeds,
    BBCompSep: hartlap_nsims); and BBCompSep: l_max <= 2 nside. Raises
    ValueError otherwise."""
    tree = c.get('tree') or {}
    base_file = tree.get('base_config') or (tree.get('paths') or {}).get(
        'base_config')
    if not base_file or not os.path.isfile(os.path.expanduser(base_file)):
        return
    base = load_yaml(os.path.expanduser(base_file))
    errors = []
    nside_m = (c.get('maps') or {}).get('nside')
    nside_b = (base.get('global') or {}).get('nside')
    if nside_m is not None and nside_b is not None and nside_m != nside_b:
        errors.append(f"maps: nside = {nside_m}, but global: nside = "
                      f"{nside_b} in {base_file}")
    lmax = (base.get('BBCompSep') or {}).get('l_max')
    nside = nside_m if nside_m is not None else nside_b
    if lmax is not None and nside is not None and lmax > 2 * nside:
        errors.append(f"BBCompSep: l_max = {lmax} in {base_file}, but it "
                      f"must be <= 2 nside = {2 * nside}")
    seeds = (c.get('covariance') or {}).get('seeds')
    nh = (base.get('BBCompSep') or {}).get('hartlap_nsims')
    if seeds is not None and nh is not None:
        from .so_sims.maps import parse_seeds
        n = len(parse_seeds(seeds))
        if n != nh:
            errors.append(f"covariance: seeds gives {n} simulations, but "
                          f"BBCompSep: hartlap_nsims = {nh} in {base_file}")
    if errors:
        raise ValueError("run config and BBPower model disagree:\n  "
                         + "\n  ".join(errors))


def as_run(config):
    """The run config if config (path or dict) is one (sections maps,
    covariance, data or tree, no section run), else None."""
    c = config if isinstance(config, dict) else load_yaml(config)
    if 'run' in c or not ({'maps', 'covariance', 'sims', 'tree'}
                          & set(c)):
        return None
    return load_run(c)


def _need(c, section):
    if section not in c:
        raise KeyError(f"run config: section {section} missing")
    return c[section]


def root_of(c):
    return os.path.abspath(os.path.expanduser(str(c['root'])))


def _check(d, keys, where):
    unknown = set(d) - set(keys)
    if unknown:
        raise KeyError(f"run config, {where}: unknown keys {sorted(unknown)} "
                       f"(keys: {', '.join(keys)})")


def _sims(c, sky):
    """The simulation parameters (bbsure.so_sims.SIM_KEYS) from the
    section maps and a sky (r, foregrounds, gaussian_fg, moments)."""
    m = _need(c, 'maps')
    _check(m, MAPS_KEYS, 'maps')
    noise = m.get('noise') or {}
    _check(noise, NOISE_KEYS, 'maps: noise')
    mom = sky.get('moments') or {}
    _check(mom, tuple(MOMENT_DEFAULTS), 'moments')
    fg = sky.get('foregrounds')
    out = dict(nside=m['nside'], nside_in=m['nside_in'],
               nsplits=m['nsplits'], no_e=m.get('no_e', False),
               no_cmb=m.get('no_cmb', False),
               no_noise=m.get('no_noise', False),
               sensitivity=noise.get('sensitivity'),
               one_over_f=noise.get('one_over_f'),
               hits_noise=noise.get('hits'), kludge=noise.get('kludge'),
               r=sky.get('r'),
               pysm=None if fg in (None, 'gaussian') else fg,
               **dict(MOMENT_DEFAULTS, **mom))
    if sky.get('gaussian_fg') is not None:
        out['gaussian_fg'] = sky['gaussian_fg']
    return out


def _set_overrides(d):
    """Parameters of one set of sims: sets, in the names of SIM_KEYS
    (foregrounds -> pysm)."""
    d = {k: v for k, v in d.items() if k not in ('name', 'seed')}
    if 'foregrounds' in d:
        fg = d.pop('foregrounds')
        d['pysm'] = None if fg == 'gaussian' else fg
    return d


def sims_config(c):
    """Input of bbsure.so_sims.run_sims / make_spectra / make_plan for the
    simulated data sets: the simulation parameters (maps and the sky of
    sims) and the section run (root, nproc, blind, and plan, seeds or
    sets), plus plan."""
    d = _need(c, 'sims')
    _check(d, SIMS_KEYS, 'sims')
    which = [k for k in ('plan', 'seeds', 'sets', 'maps_from') if k in d]
    if len(which) != 1:
        raise KeyError("run config, sims: exactly one of plan, seeds, sets, "
                       "maps_from")
    if not isinstance(d.get('blind'), bool):
        raise KeyError("run config, sims: blind: true or false needed")
    blind = d['blind']
    if blind and which[0] in ('seeds', 'sets'):
        raise ValueError("run config, sims: blind: true needs a plan or "
                         "maps_from (with seeds or sets r and sky are "
                         "written here)")
    sky = {k: d[k] for k in SKY_KEYS if k in d}
    run = dict(root=c['root'], nproc=c.get('nproc', 1))
    if 'plan' in d:
        # plan written by bbsure-plan, read by bbsure-sims: r and sky of each
        # set from there (these two values are never used); blind: in
        # truth/ and never shown, else in plan/
        sky.setdefault('r', 0.)
        sky.setdefault('foregrounds', 'from_plan')
        run['plan'] = os.path.join('truth' if blind else 'plan', 'plan.csv')
        run['blind'] = blind
    elif 'maps_from' in d:
        # maps of an old run (bbsure.so_sims.maps.link_maps): no sky here
        sky.setdefault('r', 0.)
        sky.setdefault('foregrounds', 'from_old_run')
        run['maps_from'] = d['maps_from']
        run['blind'] = blind
    elif 'seeds' in d:
        run['seeds'] = d['seeds']
    else:
        run['sets'] = [dict(name=x.get('name', f"s{x['seed']}"),
                            seed=x['seed'], **_set_overrides(x))
                       for x in d['sets']]
    raw = _sims(c, sky)
    if 'plan' in d:
        raw['plan'] = d['plan']
    raw['run'] = run
    return raw


def cov_sims(c):
    """Input of bbsure.so_sims.make_covariance: the simulation parameters
    (maps and the sky of covariance), the section run (root, nproc, seeds)
    and the section covariance (spectra, fiducial, base_config of the
    tree)."""
    cv = _need(c, 'covariance')
    _check(cv, COV_KEYS, 'covariance')
    if 'maps_from' in cv:
        # maps of an old run: no seeds, no sky here
        if set(cv) & {'seeds', 'r', 'foregrounds', 'gaussian_fg',
                      'moments'}:
            raise KeyError("run config, covariance: with maps_from, no "
                           "seeds, r, foregrounds, gaussian_fg, moments")
        raw = _sims(c, dict(r=0., foregrounds='from_old_run'))
        raw['run'] = dict(root=c['root'], nproc=c.get('nproc', 1),
                          maps_from=cv['maps_from'])
    else:
        raw = _sims(c, {k: cv[k] for k in SKY_KEYS if k in cv})
        raw['run'] = dict(root=c['root'], nproc=c.get('nproc', 1),
                          seeds=_need(cv, 'seeds'))
    # BBPower settings of the spectra, fiducial (model: the BBPower model
    # of the section tree)
    raw['covariance'] = dict(_need(c, 'spectra'),
                             fiducial=cv.get('fiducial', 'sims'))
    if 'base_config' in (c.get('tree') or {}):
        raw['covariance']['base_config'] = c['tree']['base_config']
    return raw


DATA_REQUIRED = ('name', 'cells_coadded', 'cells_noise', 'cells_coadded_cov',
                 'cells_fiducial')
DATA_HELP = ("tree: data must be 'sims' (the spectra of the sets of the "
             "section sims, in <root>/spectra; covariance and fiducial of "
             "bbsure-cov in <root>/cov) or the spectra already made, all "
             "required: name (results in <root>/runs/<name>), cells_coadded "
             "(data vector, sacc), cells_noise (noise spectra, sacc), "
             "cells_coadded_cov (sacc with the covariance, e.g. "
             "<root>/cov/spectra/cells_coadded.fits of bbsure-cov), "
             "cells_fiducial (fiducial, e.g. <root>/cov/fiducial.fits)")


def tree_data(c):
    """The data of the tree: 'sims', or the dict of the spectra already
    made (checked: all the keys DATA_REQUIRED)."""
    d = _need(c, 'tree').get('data')
    if d == 'sims':
        return d
    if not isinstance(d, dict):
        raise KeyError(f"run config, {DATA_HELP}")
    missing = set(DATA_REQUIRED) - set(d)
    unknown = set(d) - set(DATA_REQUIRED)
    if missing or unknown:
        raise KeyError(f"run config, tree: data: missing {sorted(missing)}, "
                       f"unknown {sorted(unknown)}. {DATA_HELP}")
    return d


def tree_config(c):
    """Input of bbsure.pipeline (run_tree, run_profile): the section tree
    with root; base_config and the spectra of data (if given) in paths,
    their name as name."""
    tc = copy.deepcopy(_need(c, 'tree'))
    if 'paths' in tc:
        raise KeyError("run config, tree: paths replaced by data. "
                       + DATA_HELP)
    d = tree_data(c)
    tc.pop('data')
    tc['root'] = c['root']
    tc['paths'] = {}
    if 'base_config' in tc:
        tc['paths']['base_config'] = tc.pop('base_config')
    if d != 'sims':
        tc['name'] = str(d['name'])
        tc['paths'].update({k: v for k, v in d.items() if k != 'name'})
    return tc


def run_names(c):
    """Names of the data sets with spectra in <root>/spectra, in order."""
    d = os.path.join(root_of(c), 'spectra')
    if not os.path.isdir(d):
        return []
    return sorted(n for n in os.listdir(d)
                  if os.path.isfile(os.path.join(d, n, 'cells_noise.fits')))


def save_copy(c, config):
    """A copy of the run config in <root>/run_config.yml (the full
    description of the run); a different one already there is kept as
    run_config.<n>.yml."""
    import yaml
    root = root_of(c)
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, 'run_config.yml')
    text = (open(config).read() if isinstance(config, str)
            else yaml.safe_dump(config, sort_keys=False))
    if os.path.isfile(out):
        with open(out) as f:
            if f.read() == text:
                return
        k = 1
        while os.path.isfile(os.path.join(root, f'run_config.{k}.yml')):
            k += 1
        os.rename(out, os.path.join(root, f'run_config.{k}.yml'))
    with open(out, 'w') as f:
        f.write(text)
