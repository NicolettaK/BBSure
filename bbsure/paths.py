"""
Data directory of BBSure: the environment variable BBSURE_DATA, or the data/
directory of the package (bbsure/data, installed with it: the CAMB templates
of the CMB model, the SO SAT bandpasses and beams, the hits map and the
analysis mask, the bandpower edges). Configs refer to it as @DATA@.
"""
import os

DATA_DIR = os.environ.get(
    'BBSURE_DATA',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))


def load_yaml(fname):
    """yaml file with @DATA@ replaced by DATA_DIR."""
    import yaml
    with open(fname) as f:
        return yaml.safe_load(f.read().replace('@DATA@', DATA_DIR))
