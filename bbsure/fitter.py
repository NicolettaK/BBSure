"""
High-level fit operations used by the tree and by the profile scheme: full
fit (ML + evidence run), ML fit, residual test of a moment group.
"""
import copy
import re

import numpy as np

from .models import MOMENT_GROUPS, Model
from .runner import BBCompSepRunner, NoValidStart  # noqa: F401
from .stats import FitResult, ResidualResult

# a fit of a model may not have a chi2 above that of a model it contains
# (nested: same model with some amplitudes, or r, set to zero) by more
# than this; otherwise the minimizer stopped early and the fit is redone
# from the best fit of the smaller model
NESTED_TOL = 0.1


def contains(big: Model, small: Model):
    """True if `small` is `big` with some amplitudes (and/or r) at zero."""
    return (big != small and (big.r_free or not small.r_free)
            and set(small.amplitudes()) <= set(big.amplitudes()))


class Fitter:
    """
    High-level operations used by the tree. A MockFitter with the same
    interface is used in tests/test_decision_tree.py.
    """

    def __init__(self, runner: BBCompSepRunner, residual_test='aic'):
        self.R = runner
        # residual test: 'aic' or 'bic', a group is detected if its
        # Delta chi2 > 2k / k ln N (k new amplitudes, N size of the data
        # vector), i.e. if the AIC / BIC decreases
        if residual_test not in ('aic', 'bic'):
            raise ValueError(f"residual_test {residual_test!r}: aic or bic")
        self.residual_test_kind = residual_test
        self._cache = {}

    def full_fit(self, model: Model, centers=None) -> FitResult:
        """ML (best fit, chi2) + evidence run (ln Z, posterior of r)."""
        key = ('full', model)
        if key in self._cache:
            return self._cache[key]
        res = copy.copy(self.ml_fit(model, centers=centers))
        logZ, logZerr, names, samp, m2lnl = self.R.evidence(
            model, f"{model.label}_EV", centers=res.best)
        if not np.isfinite(res.chi2):
            # the minimizer started outside the region allowed by the moment
            # constraints (lnL = -inf) and stayed there: restart from the
            # sample of the evidence run with the highest likelihood
            start = dict(zip(names, map(float, samp[int(np.argmin(m2lnl))])))
            ml = self.R.ml(model, f"{model.label}_ML2", centers=start)
            if np.isfinite(ml.chi2):
                res.best, res.chi2 = ml.best, ml.chi2
            else:
                # -2lnL of the evidence run: already without the priors
                res.best, res.chi2 = start, float(np.min(m2lnl))
        res.logZ, res.logZerr = logZ, logZerr
        res.logZ_runs, res.logZerr_runs = [logZ], [logZerr]
        res.sample_names, res.samples = names, samp
        if 'r_tensor' in names:
            res.r_samples = samp[:, names.index('r_tensor')]
        self._cache[key] = res
        return res

    def repeat_evidence(self, res: FitResult):
        """
        Another evidence run of res.model with a different seed. Updates res
        in place: logZ = mean of the runs, error = sqrt(sum err^2) / N,
        samples concatenated.
        """
        k = len(res.logZ_runs) + 1
        logZ, logZerr, names, samp, _ = self.R.evidence(
            res.model, f"{res.model.label}_EV_rep{k}", centers=res.best)
        assert names == res.sample_names
        res.logZ_runs.append(logZ)
        res.logZerr_runs.append(logZerr)
        n = len(res.logZ_runs)
        res.logZ = float(np.mean(res.logZ_runs))
        res.logZerr = float(np.sqrt(np.sum(np.square(res.logZerr_runs))) / n)
        res.samples = np.vstack([res.samples, samp])
        if 'r_tensor' in names:
            res.r_samples = res.samples[:, names.index('r_tensor')]
        return res

    def ml_start(self, model: Model, centers=None) -> FitResult:
        """
        ML fit; if it starts outside the region allowed by the moment
        constraints (lnL = -inf everywhere around), restart with all the
        amplitudes at zero except the first-order auto-spectra (w10w10,
        w01w01), which stay where they are: positivity and hierarchical
        bound are satisfied (the zero of the tophats becomes 1e-6 of the
        width, so first orders at zero would violate them too).
        Raises NoValidStart if no valid starting point is found.
        """
        res = self.ml_fit(model, centers=centers)
        if not np.isfinite(res.chi2):
            start = dict(centers or {})
            start.update({a: 0. for a in model.amplitudes()
                          if not re.match(r'A_[ds]_(w10w10|w01w01)$', a)})
            res = self.R.ml(model, f"{model.label}_ML0", centers=start)
            self._cache[('ml', model)] = res
        if not np.isfinite(res.chi2):
            raise NoValidStart(f"no valid starting point for {model.label}")
        return res

    def ml_fit(self, model: Model, centers=None) -> FitResult:
        key = ('ml', model)
        if key not in self._cache:
            res = self.R.ml(model, f"{model.label}_ML", centers=centers)
            self._cache[key] = self.nested_check(model, res)
        return self._cache[key]

    def nested_check(self, model: Model, res: FitResult) -> FitResult:
        """
        The ML fit of a model must not be worse than that of a model it
        contains, already fitted (chi2_big <= chi2_small): if it is (by more
        than NESTED_TOL), the minimizer stopped early, and the fit is redone
        from the best fit of the smaller model with the extra amplitudes
        (and r) at zero; if that start is outside the moment constraints,
        with the new first-order auto-spectra (w10w10, w01w01) where the
        first fit put them. The best of the fits is kept.
        """
        subs = [f for (k, m), f in self._cache.items()
                if k == 'ml' and contains(model, m) and np.isfinite(f.chi2)]
        if not subs:
            return res
        sub = min(subs, key=lambda f: f.chi2)
        if np.isfinite(res.chi2) and res.chi2 <= sub.chi2 + NESTED_TOL:
            return res
        new = [a for a in model.amplitudes() if a not in sub.model.amplitudes()]
        start = dict(sub.best)
        start.update({a: 0. for a in new})
        if model.r_free and not sub.model.r_free:
            start['r_tensor'] = 0.
        start2 = dict(start)
        start2.update({a: res.best[a] for a in new if a in res.best
                       and re.match(r'A_[ds]_(w10w10|w01w01)$', a)})
        for k, st in enumerate([start, start2], 1):
            try:
                alt = self.R.ml(model, f"{model.label}_MLn{k}", centers=st)
            except NoValidStart:
                continue
            if np.isfinite(alt.chi2) and not (np.isfinite(res.chi2)
                                              and alt.chi2 >= res.chi2):
                res = alt
            if np.isfinite(res.chi2) and res.chi2 <= sub.chi2 + NESTED_TOL:
                break
        return res

    def residual_test(self, base: FitResult, group) -> ResidualResult:
        """
        Test of the moment group `group` on the residuals of `base`: ML fit
        of base + group with only the spectrum of the group and its spectral
        parameters (MOMENT_GROUPS[group]['free']) free, everything else fixed
        at the best fit of base, r included (0 if base has r fixed). The
        group is detected if its chi2 gain over base exceeds the AIC / BIC
        penalty (see _residual_ic).
        """
        m = base.model.plus(group).with_r(False)
        free = set(MOMENT_GROUPS[group]['free'])
        fixed = {k: v for k, v in base.best.items() if k not in free}
        fixed.setdefault('r_tensor', 0.0)
        old = set(base.model.amplitudes())
        amps = [a for a in m.amplitudes() if a not in old]
        tag = f"resid_{base.model.label}_plus_{group}"
        return self._residual_ic(base, group, m, fixed, amps, tag)

    def ic_penalty(self, k, base):
        """
        Delta chi2 that k new amplitudes must gain: 2k (AIC) or k ln N (BIC,
        N = size of the data vector of base).
        """
        if self.residual_test_kind == 'aic':
            return 2. * k
        if not base.ndata:
            raise ValueError(f"BIC: size of the data vector unknown for "
                             f"{base.model.label}")
        return k * float(np.log(base.ndata))

    def ic_name(self):
        return 'AIC' if self.residual_test_kind == 'aic' else 'BIC'

    def _residual_ic(self, base, group, m, fixed, amps, tag):
        """
        ML fit of the group on the residuals of base (model m, parameters
        `fixed` fixed) against the best fit of base; k = number of new
        amplitudes (`amps`). Detected if Delta chi2 > 2k (AIC) or k ln N
        (BIC), i.e. if the AIC / BIC of the model with the group is lower.
        Rank of the candidates: Delta AIC / BIC = penalty - Delta chi2,
        lowest first.
        """
        res = self.R.ml(m, tag + "_ML", fixed=fixed, centers=base.best)
        if not np.isfinite(res.chi2):
            # start outside the moment constraints: amplitudes at zero
            # except the first-order auto-spectra (as in ml_start)
            start = dict(base.best)
            start.update({a: 0. for a in amps
                          if not re.match(r'A_[ds]_(w10w10|w01w01)$', a)})
            res = self.R.ml(m, tag + "_ML0", fixed=fixed, centers=start)
        if not np.isfinite(res.chi2):
            raise NoValidStart(f"no valid starting point for {tag}")
        # nested models: a negative gain is a minimizer that did not move
        dchi2 = max(base.chi2 - res.chi2, 0.)
        thr = self.ic_penalty(len(amps), base)
        return ResidualResult(group, bool(dchi2 > thr),
                              best=dict(res.best), dchi2=dchi2,
                              rank=thr - dchi2, thr=thr,
                              stage=self.residual_test_kind)
