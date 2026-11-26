"""
Ancillary files of BBSure: the environment variable BBSURE_ANCILLARY, or the
ancillary/ directory of the package (bbsure/ancillary, installed with it:
the CAMB templates of the CMB model, the SO SAT bandpasses and beams, the
hits map and the analysis mask, the bandpower edges). Configs refer to it as
@ANCILLARY@.
"""
import os

ANCILLARY_DIR = os.environ.get(
    'BBSURE_ANCILLARY',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ancillary'))


def load_yaml(fname):
    """yaml file with @ANCILLARY@ replaced by ANCILLARY_DIR."""
    import yaml
    with open(fname) as f:
        return yaml.safe_load(f.read().replace('@ANCILLARY@', ANCILLARY_DIR))
