# BBSure

Decision tree for the foreground modelling of BB cross-spectra analyses with
[BBPower](https://github.com/simonsobs/BBPower), with a profile-likelihood
scheme on the tensor-to-scalar ratio r.

The core of the package is the analysis: given a data vector (BB spectra,
noise, covariance) and a fiducial, it chooses the foreground model and gives
the result on r:

```bash
bbsure-tree --config tree_config.yml [--out <output dir>] [--name <run>]
```

or, from Python, `bbsure.pipeline.run_tree('tree_config.yml', out, name)`;
everything is written in `<output dir>/<run>/` (also settable in the
config, section `output`).

Work in progress: the rest (simulations, data preparation, validation) is
being brought in.
