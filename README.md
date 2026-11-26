# BBSure

Decision tree for the foreground modelling of BB cross-spectra analyses with
[BBPower](https://github.com/simonsobs/BBPower), with a profile-likelihood
scheme on the tensor-to-scalar ratio r.

The core of the package is the analysis: given a data vector (BB spectra,
noise, covariance) and a fiducial, it chooses the foreground model and gives
the result on r:

```bash
bbsure-tree --config tree_config.yml [--root <dir>] [--name <data set>]
```

or, from Python, `bbsure.pipeline.run_tree('tree_config.yml')`. Everything
is found from the `root` directory and the `name` of the data set (in the
config, or as arguments): the data in `<root>/spectra/<name>/`, the
covariance and the fiducial made by `bbsure-cov` in `<root>/cov/`, the
results written in `<root>/runs/<name>/`.

Simulated SO SAT maps (CMB, Gaussian or PySM foregrounds, SO V3 noise) and
the covariance of the data vector from simulations, everything from a
config file:

```bash
bbsure-sims --config configs/sims_config_example.yml
bbsure-cov  --config configs/cov_config_example.yml
```

or from Python, `bbsure.so_sims.run_sims(config)` and
`bbsure.so_sims.make_covariance(config)`; all the outputs go in the `root`
directory of the config.

Work in progress: the rest (data preparation, validation) is being brought
in.
