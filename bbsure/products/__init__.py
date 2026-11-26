"""Products of the analyses of a root (one data set or many): tables
(collect.py, bbsure-collect), figures (figures.py, bbsure-plot) and the
summary page (page.py, bbsure-page)."""
from .collect import collect  # noqa: F401
from .figures import make_plots  # noqa: F401
from .page import make_page  # noqa: F401
