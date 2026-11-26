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

Simulated SO SAT maps (CMB, Gaussian or PySM foregrounds, SO V3 noise):
`bbsure.so_sims.generate_maps(config, seed, output_dir)`, with all the
parameters of the simulation in a config file
(`configs/sims_config_example.yml`).

Work in progress: the rest (data preparation, validation) is being brought
in.
