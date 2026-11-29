# BBSure

Decision tree for the foreground modelling of BB cross-spectra analyses with
[BBPower](https://github.com/simonsobs/BBPower), with a profile-likelihood
scheme on the tensor-to-scalar ratio r.

The core of the package is the analysis: given a data vector (BB spectra,
noise, covariance) and a fiducial, it chooses the foreground model and gives
the result on r. Around it, the tools to validate it on simulated SO SAT
data sets: simulations, covariance, spectra, blind plan, tables, figures and
a summary page.

## Installation

BBSure needs the BBPower fork with the moment expansion (branch `main`:
moments, Hartlap correction, nautilus):

```bash
git clone https://github.com/NicolettaK/BBPower.git
pip install -e BBPower
git clone https://github.com/NicolettaK/BBSure.git
pip install -e BBSure
```

The other dependencies (numpy, scipy, pyyaml, healpy, pysm3, sacc,
matplotlib, corner) come with pip; NaMaster (`pymaster`) is needed for the
spectra. The ancillary files (SO SAT masks, hits, beams, bandpasses,
bandpower edges) are in `bbsure/ancillary` and installed with the package;
in the configs they are written `@ANCILLARY@/...` (or set
`BBSURE_ANCILLARY` to use another directory).

## The analysis

The decision tree starts from the model without moments and adds one moment
spectrum at a time, kept only if the Bayesian evidence prefers it:

- Res_wr: residual test of the current model with r free (best fit);
- Res_r0: the same with r = 0, in two rounds at most (round 2 branches from
  each spectrum detected in round 1);
- 3 sigma test on r of the final model: upper limit or detection.

The profile scheme then takes r from the profile likelihood of the final
model; if the tree took choices with inconclusive evidence (undecided), the
models it did not choose there are compared with the final one, each at its
own best r from its profile likelihood. The steps
are drawn in `docs/flowcharts/tree_steps.html` (image in
`bbsure/products/flowchart.png`, also on the summary page).

## One config per run

Everything is described by one yaml file with a section per step
(`configs/run_example.yml`: a blind validation on 100 data sets from zero),
and all the outputs go in its `root` directory:

```bash
bbsure-cov      --config run.yml   # covariance from simulations: <root>/cov/
bbsure-plan     --config run.yml   # blind plan: <root>/truth/ (hidden), plan/
bbsure-sims     --config run.yml   # maps of the data sets: <root>/sims/
bbsure-spectra  --config run.yml   # their spectra: <root>/spectra/
bbsure-tree     --config run.yml   # the analysis of every set: <root>/runs/
bbsure-collect  --config run.yml   # tables: <root>/results/
bbsure-plot     --config run.yml   # figures: <root>/plots/
bbsure-page     --config run.yml   # summary page: <root>/page/
```

`bbsure-tree --name <set>` analyses one set (e.g. one job per set on a
cluster), `--quiet` prints one line per set instead of every step;
`bbsure-profile` runs the profile scheme alone on trees already concluded
(by default it runs at the end of the tree); `--unblind` adds the true r to
tables, figures and page, only at the end of a blind validation. Each
command keeps a copy of the config in `<root>/run_config.yml`; `bbsure-tree
--help` etc. for all the options.

Checks on the config: `nside` and `hartlap_nsims` must agree between the run
config and the BBPower model of the tree (`tree: base_config`), and `l_max`
must be <= 2 nside; the signal is made at `nside_in` >= 2 nside and brought
to `nside`.

Only the sections a command needs must be there: to analyse a data set
already prepared, `root` and the section `tree` are enough
(`configs/example_data.yml`, on the example data set of `data/examples`):

```bash
bbsure-tree --config configs/example_data.yml
```

From Python (e.g. a notebook) the same steps are functions taking the same
config: `bbsure.so_sims.make_covariance`, `make_plan`, `run_sims`,
`make_spectra`, `bbsure.pipeline.run_tree`, `bbsure.products.collect`,
`make_plots`, `make_page`.

BBPower (the fork with the moment expansion) must be installed separately.

## Tests

The logic of the decision tree and of the profile scheme is tested without
running BBCompSep (mock fits with made-up chi2, evidences and residuals):

```bash
python tests/test_decision_tree.py
python tests/test_profile_scheme.py
```
