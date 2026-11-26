# BBSure

Decision tree for the foreground modelling of BB cross-spectra analyses with
[BBPower](https://github.com/simonsobs/BBPower), with a profile-likelihood
scheme on the tensor-to-scalar ratio r.

The core of the package is the analysis: given a data vector (BB spectra,
noise, covariance) and a fiducial, it chooses the foreground model and gives
the result on r. Around it, the tools to validate it on simulated SO SAT
data sets: simulations, covariance, spectra, blind plan, tables, figures and
a summary page.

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
cluster); `--unblind` adds the true r to tables, figures and page, only at
the end of a blind validation. Each command keeps a copy of the config in
`<root>/run_config.yml`.

Only the sections a command needs must be there: to analyse a data set
already prepared, `root` and the section `tree` are enough
(`configs/example_data.yml`, on the example data set of `data/examples`):

```bash
bbsure-tree --config configs/example_data.yml --name example
```

From Python (e.g. a notebook) the same steps are functions taking the same
config: `bbsure.so_sims.make_covariance`, `make_plan`, `run_sims`,
`make_spectra`, `bbsure.pipeline.run_tree`, `bbsure.products.collect`,
`make_plots`, `make_page`.

BBPower (the fork with the moment expansion) must be installed separately.
