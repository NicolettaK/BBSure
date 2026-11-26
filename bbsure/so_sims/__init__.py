"""Simulated SO SAT maps: CMB, Gaussian or PySM foregrounds, SO V3 noise
(import bbsure.so_sims: not loaded by import bbsure). The parameters of a
simulation are in a config file, e.g. configs/sims_config_example.yml."""
from .maps import generate_maps, load_sim_config, open_sims_log  # noqa: F401
