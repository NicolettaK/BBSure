# Example data

Inputs of `configs/example_data.yml`, to run the analysis without
preparing any data (`bbsure-tree --config configs/example_data.yml
--name example`).

- `d12s5_s7047/`: one simulated SO SAT data set (set 47 of a validation run):
  CMB with seed 7047 and r = 0.01113176, PySM d12s5 foregrounds, SO noise
  (goal sensitivity, pessimistic 1/f) following the hits map, nside 128,
  signal without E modes. BB only (sacc files):
  - `cells_coadded.fits`: cross-split coadded spectra of the 6 bands, with
    the covariance of 500 Gaussian simulations (d1s1 foregrounds, r = 0);
  - `cells_noise.fits`: noise spectra estimated from the splits.
- `cls_fid_d1s1_hits_pg_n128.fits`: fiducial spectra of the Hamimeche-Lewis
  likelihood, the mean of the covariance simulations.
