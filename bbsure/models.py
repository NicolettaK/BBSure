"""
The models the decision tree can explore. A model is the BBPower model
without moments plus a set of moment groups, with r free or fixed to 0.
This module only defines them; config.py turns a model into the config of
a fit, tree.py and profile_scheme.py choose among them.

Moment groups (MOMENT_GROUPS). A spectral index that varies across the sky
gives, besides the amplitude map A of a component, the moment maps
w_nm = A dbeta^n dp^m (p = 1/T_d); their cross spectra, each a power law in
ell with an amplitude and a slope, add to the BB spectra. A group switches
on one of them; the tree adds one group at a time:

    d11   beta_d x beta_d            s11   beta_s x beta_s
    d01   A_d x beta_d               s01   A_s x beta_s
    d22   beta_d^2 x beta_d^2        s22   beta_s^2 x beta_s^2
    d12   beta_d x beta_d^2          s12   beta_s x beta_s^2
    d02   A_d x beta_d^2             s02   A_s x beta_s^2
    dT11  T_d x T_d                  dT01  A_d x T_d
    dbT11 beta_d x T_d
    ds01  A_d x beta_s               ds10  beta_d x A_s
    ds11  beta_d x beta_s

Requirements (requires in MOMENT_GROUPS): a cross spectrum needs its two
auto spectra (positivity; A x A is always there), a second-order auto
spectrum needs the first-order one (hierarchical bound). T_d is free only in
the models with a T_d group.

Model labels: M_<groups>_<r|0>, e.g. M_none_r (no moments, r free),
M_d11+s11_0 (two groups, r = 0).
"""
from dataclasses import dataclass
from typing import FrozenSet, List

# blocks of the BBPower config
DUST, SYNCH = 'component_1', 'component_2'

# MOMENT_GROUPS: the moment groups the tree can add to the model (one moment
# spectrum each), with their parameters and their dependencies:
#   comp      block of the BBPower config where its spectrum is
#   pref      prefix of its parameters: amplitude A_<pref>_<spectrum>,
#             slope alpha_<pref>_<spectrum>
#   spectra   its moment spectrum (w<n><m> = A dbeta^n dp^m)
#   free      spectral parameters freed with it in the residual tests
#   requires  groups that must already be in the model
MOMENT_GROUPS = {
    # dust, beta_d
    'd11':  dict(comp=DUST, pref='d', spectra=['w10w10'], free=['beta_d'], requires=[]),              # beta_d x beta_d
    'd01':  dict(comp=DUST, pref='d', spectra=['w00w10'], free=['beta_d'], requires=['d11']),         # A_d x beta_d
    'd22':  dict(comp=DUST, pref='d', spectra=['w20w20'], free=['beta_d'], requires=['d11']),         # beta_d^2 x beta_d^2
    'd12':  dict(comp=DUST, pref='d', spectra=['w10w20'], free=['beta_d'], requires=['d11', 'd22']),  # beta_d x beta_d^2
    'd02':  dict(comp=DUST, pref='d', spectra=['w00w20'], free=['beta_d'], requires=['d22']),         # A_d x beta_d^2
    # dust, T_d (p = 1/T_d)
    'dT11': dict(comp=DUST, pref='d', spectra=['w01w01'], free=['temp_d'], requires=[]),              # T_d x T_d
    'dT01': dict(comp=DUST, pref='d', spectra=['w00w01'], free=['temp_d'], requires=['dT11']),        # A_d x T_d
    # dust, beta_d x T_d
    'dbT11': dict(comp=DUST, pref='d', spectra=['w10w01'], free=['beta_d', 'temp_d'], requires=['d11', 'dT11']),  # beta_d x T_d
    # synchrotron, beta_s
    's11':  dict(comp=SYNCH, pref='s', spectra=['w10w10'], free=['beta_s'], requires=[]),             # beta_s x beta_s
    's01':  dict(comp=SYNCH, pref='s', spectra=['w00w10'], free=['beta_s'], requires=['s11']),        # A_s x beta_s
    's22':  dict(comp=SYNCH, pref='s', spectra=['w20w20'], free=['beta_s'], requires=['s11']),        # beta_s^2 x beta_s^2
    's12':  dict(comp=SYNCH, pref='s', spectra=['w10w20'], free=['beta_s'], requires=['s11', 's22']), # beta_s x beta_s^2
    's02':  dict(comp=SYNCH, pref='s', spectra=['w00w20'], free=['beta_s'], requires=['s22']),        # A_s x beta_s^2
    # dust x synchrotron (in the dust block of the config, as ..._x_component_2)
    'ds01': dict(comp=DUST, pref='ds', spectra=['w00w10'], free=['beta_d', 'beta_s'], requires=['s11']),         # A_d x beta_s
    'ds10': dict(comp=DUST, pref='ds', spectra=['w10w00'], free=['beta_d', 'beta_s'], requires=['d11']),         # beta_d x A_s
    'ds11': dict(comp=DUST, pref='ds', spectra=['w10w10'], free=['beta_d', 'beta_s'], requires=['d11', 's11']),  # beta_d x beta_s
}

# dust temperature: free only with a dT group, otherwise fixed to the
# central value of the base config
TEMP_PARAM = ('temp_d', ('dT11', 'dT01'))


def amp_name(pref, spec):
    return f'A_{pref}_{spec}'


def slope_name(pref, spec):
    return f'alpha_{pref}_{spec}'


def group_spectra(groups):
    """Spectra (component, prefix, spectrum) on for a set of groups."""
    out = []
    for g in sorted(groups):
        G = MOMENT_GROUPS[g]
        out += [(G['comp'], G['pref'], s) for s in G['spectra']]
    return out


@dataclass(frozen=True)
class Model:
    """A model of the tree: which moment groups are on, is r free?"""
    moments: FrozenSet[str] = frozenset()
    r_free: bool = True

    @property
    def label(self):
        mom = '+'.join(sorted(self.moments)) if self.moments else 'none'
        return f"M_{mom}_{'r' if self.r_free else '0'}"

    def with_r(self, r_free):
        return Model(self.moments, r_free)

    def plus(self, group):
        return Model(self.moments | {group}, self.r_free)

    def spectra(self):
        """Spectra that are on (component, prefix, spectrum)."""
        return group_spectra(self.moments)

    def amplitudes(self):
        return [amp_name(p, s) for _, p, s in self.spectra()]

    def n_moment_params(self):
        return 2 * len(self.spectra())


def model_from_label(lab):
    """M_d11+s11_r -> Model (inverse of Model.label)."""
    body, r = lab[2:].rsplit('_', 1)
    mom = frozenset() if body == 'none' else frozenset(body.split('+'))
    unknown = mom - set(MOMENT_GROUPS)
    if unknown or r not in ('r', '0'):
        raise ValueError(f"{lab}: not a single-moment model label "
                         f"(unknown groups {sorted(unknown)})")
    return Model(mom, r == 'r')


def requirements(group, extra_requires=None):
    """Groups required by `group` (MOMENT_GROUPS + extra_requires)."""
    req = MOMENT_GROUPS[group].get('requires') or []
    req = [req] if isinstance(req, str) else list(req)
    return req + list((extra_requires or {}).get(group, []))


def requirements_met(M, extra_requires=None):
    """Every group of M has the groups it requires."""
    return all(set(requirements(g, extra_requires)) <= M.moments
               for g in M.moments)


def candidate_groups(current: Model, allowed,
                     extra_requires=None) -> List[str]:
    """Groups of `allowed` not yet in the model whose required groups are
    already there."""
    return [g for g in allowed if g not in current.moments
            and set(requirements(g, extra_requires)) <= current.moments]
