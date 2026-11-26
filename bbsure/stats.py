"""
Containers of the fit results and the statistics computed from them; no fit
is run here (runner.py runs BBCompSep, fitter.py fills these objects).

FitResult       one fit of a model: best fit, chi2, PTE, evidence and the
                summary of the posterior of r (median, central 1, 2, 3 sigma
                intervals, 95% upper limit)
ResidualResult  residual test of a moment group: Delta chi2, AIC / BIC
                threshold, detected or not
lnB             Bayes factor between two fits, with its error
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import stats

from .models import Model


@dataclass
class FitResult:
    model: Model
    tag: str
    names: List[str] = field(default_factory=list)
    best: Dict[str, float] = field(default_factory=dict)  # best fit (ML)
    chi2: float = np.nan        # -2 lnL at the best fit (without priors)
    ndata: int = 0
    logZ: float = np.nan
    logZerr: float = np.nan
    r_samples: Optional[np.ndarray] = None   # equal-weight posterior of r
    sample_names: List[str] = field(default_factory=list)
    samples: Optional[np.ndarray] = None     # equal-weight posterior
    # one element per evidence run (different seeds): logZ is the mean
    logZ_runs: List[float] = field(default_factory=list)
    logZerr_runs: List[float] = field(default_factory=list)

    @property
    def nfree(self):
        return len(self.names)

    @property
    def dof(self):
        return self.ndata - self.nfree

    @property
    def pte(self):
        return float(stats.chi2.sf(self.chi2, self.dof))

    def r_summary(self):
        if self.r_samples is None or len(self.r_samples) == 0:
            return {}
        s = self.r_samples
        q = np.percentile(s, [0.135, 2.275, 15.865, 50., 84.135, 97.725,
                              99.865, 95.])
        # upper limit: 95% of the posterior with r >= 0 (the prior of the
        # tree extends to r < 0 so as not to distort median and bias, but a
        # negative r_95 has no physical meaning); r_95_full = 95% with the
        # full prior
        pos = s[s >= 0.]
        r95 = float(np.percentile(pos, 95.)) if len(pos) else 0.
        return dict(r_med=q[3], r_lo1=q[2], r_hi1=q[4], r_lo2=q[1],
                    r_hi2=q[5], r_lo3=q[0], r_hi3=q[6], r_95=r95,
                    r_95_full=q[7],
                    r_mean=float(np.mean(s)), r_std=float(np.std(s)),
                    n_samples=len(s))

    def r_compatible_with_zero(self, nsigma):
        """0 inside the central nsigma interval of the posterior of r."""
        rs = self.r_summary()
        lo, hi = rs[f'r_lo{nsigma}'], rs[f'r_hi{nsigma}']
        return (lo <= 0.0 <= hi), rs

    def summary(self):
        d = dict(model=self.model.label, tag=self.tag, nfree=self.nfree,
                 chi2=self.chi2, dof=self.dof,
                 chi2_red=self.chi2 / self.dof if self.dof > 0 else np.nan,
                 pte=self.pte if self.dof > 0 else np.nan,
                 logZ=self.logZ, logZerr=self.logZerr,
                 n_evidence_runs=max(1, len(self.logZ_runs)),
                 best=self.best)
        d.update(self.r_summary())
        return d


@dataclass
class ResidualResult:
    """Residual test of a moment group (two ML fits)."""
    group: str
    detected: bool
    best: Dict[str, float] = field(default_factory=dict)  # ML with the group
    dchi2: float = np.nan               # chi2 gain of the group
    rank: float = np.nan                # order of the candidates (lower
                                        # first): Delta AIC / BIC
    thr: float = np.nan                 # Delta chi2 needed for a detection
                                        # (aic: 2k; bic: k ln N,
                                        # k = new amplitudes)
    stage: str = ''                     # residual test used: 'aic' or 'bic'
                                        # (set by the fitter)


def lnB(a: FitResult, b: FitResult):
    """ln B_ab = lnZ_a - lnZ_b, with error."""
    return a.logZ - b.logZ, float(np.hypot(a.logZerr, b.logZerr))
