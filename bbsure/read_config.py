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
    covariance  bbsure-cov: seeds, its sky (r, foregrounds, gaussian_fg,
                optional moments) and fiducial
    data        bbsure-plan / bbsure-sims / bbsure-spectra: the data sets,
                one of plan (blind plan: r and sky of each set), seeds or
                sets; with seeds or sets also their sky (r, foregrounds,
                gaussian_fg, moments)
    tree        bbsure-tree / bbsure-profile: the analysis (base_config,
                thresholds, moments, evidence, emcee, run, profile_scheme,
                frequency_split, optional paths)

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

SECTIONS = ('root', 'nproc', 'maps', 'spectra', 'covariance', 'data',
            'tree')
SKY_KEYS = ('r', 'foregrounds', 'gaussian_fg', 'moments')
COV_KEYS = ('seeds', 'fiducial') + SKY_KEYS
DATA_KEYS = ('plan', 'seeds', 'sets') + SKY_KEYS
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
    BBCompSep: hartlap_nsims). Raises ValueError otherwise."""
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
    if 'run' in c or not ({'maps', 'covariance', 'data', 'tree'}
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
    """Parameters of one set of data: sets, in the names of SIM_KEYS
    (foregrounds -> pysm)."""
    d = {k: v for k, v in d.items() if k not in ('name', 'seed')}
    if 'foregrounds' in d:
        fg = d.pop('foregrounds')
        d['pysm'] = None if fg == 'gaussian' else fg
    return d


def data_sims(c):
    """Input of bbsure.so_sims.run_sims / make_spectra / make_plan for the
    data sets: the simulation parameters (maps and the sky of data) and the
    section run (root, nproc, and blind_plan, seeds or sets), plus plan."""
    d = _need(c, 'data')
    _check(d, DATA_KEYS, 'data')
    which = [k for k in ('plan', 'seeds', 'sets') if k in d]
    if len(which) != 1:
        raise KeyError("run config, data: exactly one of plan, seeds, sets")
    sky = {k: d[k] for k in SKY_KEYS if k in d}
    run = dict(root=c['root'], nproc=c.get('nproc', 1))
    if 'plan' in d:
        # blind plan written by bbsure-plan, read by bbsure-sims: r and sky
        # of each set from there (these two values are never used)
        sky.setdefault('r', 0.)
        sky.setdefault('foregrounds', 'from_plan')
        run['blind_plan'] = os.path.join('truth', 'plan.csv')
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


def tree_config(c):
    """Input of bbsure.pipeline (run_tree, run_profile): the section tree
    with root, base_config moved into paths."""
    tc = copy.deepcopy(_need(c, 'tree'))
    tc['root'] = c['root']
    paths = tc.setdefault('paths', {}) or {}
    tc['paths'] = paths
    if 'base_config' in tc:
        paths['base_config'] = tc.pop('base_config')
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
