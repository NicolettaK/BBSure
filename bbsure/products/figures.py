"""
Figures of the analyses of a root, from the tables of bbsure-collect
(<root>/results/), written in <root>/plots/.
"""
import csv
import json
import os
import re
import textwrap

import numpy as np
from scipy import stats

from ..models import MOMENT_GROUPS, model_from_label

INK = '#5a5a5a'
GREEN = '#3a9e6f'          # default colour of the tree histograms
SMALL = (7., 5.2)          # size of the one-panel figures (inches)


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.edgecolor': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK})
    return plt


def _table(root, name, unblind):
    """Rows of <root>/results/<name>[_unblinded].csv (concluded sets only),
    or None if the table is not there."""
    f = os.path.join(root, 'results',
                     f"{name}{'_unblinded' if unblind else ''}.csv")
    if not os.path.isfile(f):
        return None
    with open(f) as fh:
        return [r for r in csv.DictReader(fh) if r['status'] == 'done']


def _lighter(color, f=0.55):
    """color mixed with white (fraction f of white)."""
    from matplotlib.colors import to_rgb
    return tuple(c + (1 - c) * f for c in to_rgb(color))


def _of_kind(rows, kind):
    """Rows of the sets of one kind (None: all)."""
    return rows if kind is None else [r for r in rows if r['kind'] == kind]


def _floats(rows, key):
    return np.array([float(r[key]) for r in rows if r.get(key) not in
                     (None, '')])


def _save(fig, out):
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=150, bbox_inches='tight')
    print('written', out + '.png')


def plot_bias_hist(root, out_dir, kind=None, color=GREEN):
    """
    Histogram of the bias (r_med - r_true) / sigma(r): tree (bars, of
    colour color) and, if the profile scheme ran, profile scheme (black
    outline); N(0, 1) and the Gaussians with the mean and std of each.
    kind: only the sets of this kind (e.g. rnd, d9s4); None: all the sets.
    Writes bias_hist[_<kind>].png/pdf. Needs the unblinded tables.
    """
    import matplotlib.patheffects as pe
    tree = _table(root, 'tree', True)
    if tree is None:
        raise FileNotFoundError("results/tree_unblinded.csv missing: run "
                                "bbsure-collect --unblind first")
    prof = _table(root, 'profile', True)
    bt = _floats(_of_kind(tree, kind), 'pull')
    bp = _floats(_of_kind(prof, kind), 'pull') if prof else None
    if len(bt) < 2:
        print(f"bias_hist: {len(bt)} sets"
              f"{' of kind ' + kind if kind else ''}, no histogram")
        return

    plt = _style()
    fig, ax = plt.subplots(figsize=SMALL)
    bins = np.arange(-4, 4.01, 0.5)
    x = np.linspace(-4, 4, 400)
    norm = len(bt) * (bins[1] - bins[0])
    ax.hist(bt, bins=bins, color=color, edgecolor='white', lw=1.5,
            label=f'tree: mean {bt.mean():+.2f}, std {bt.std(ddof=1):.2f}')
    if bp is not None and len(bp):
        ax.hist(bp, bins=bins, histtype='step', color='#1b1b1b', lw=1.4,
                label=f'profile scheme: mean {bp.mean():+.2f}, '
                      f'std {bp.std(ddof=1):.2f}')
    ax.plot(x, norm * stats.norm.pdf(x), color='#1b1b1b', lw=2,
            label=r'$\mathcal{N}(0, 1)$')
    m, sd = bt.mean(), bt.std(ddof=1)
    # light line with a thin dark edge: visible also over the bars
    ax.plot(x, norm * stats.norm.pdf(x, m, sd), color=_lighter(color),
            lw=2.6, ls='--',
            label=rf'$\mathcal{{N}}({m:+.2f}, {sd:.2f})$ (tree)',
            path_effects=[pe.Stroke(linewidth=4, foreground='#1b1b1b'),
                          pe.Normal()])
    title = (f"{kind + ', ' if kind else ''}{len(bt)} sets — bias "
             f"{m:+.2f} $\\pm$ {sd / np.sqrt(len(bt)):.2f} (tree)")
    if bp is not None and len(bp):
        mp, sdp = bp.mean(), bp.std(ddof=1)
        ax.plot(x, len(bp) * (bins[1] - bins[0])
                * stats.norm.pdf(x, mp, sdp), color='#1b1b1b', lw=1.8,
                ls=':', label=rf'$\mathcal{{N}}({mp:+.2f}, {sdp:.2f})$ '
                              '(profile)')
        title += (f', {mp:+.2f} $\\pm$ {sdp / np.sqrt(len(bp)):.2f} '
                  '(profile)')
    ax.axvline(0, color='#bbbbbb', lw=0.8, zorder=0)
    ax.set_title(title, fontsize=10, color='#1b1b1b', loc='left')
    ax.set_xlabel(r'bias = $(r_{\rm med} - r_{\rm true})\,/\,\sigma(r)$')
    ax.set_ylabel('sets')
    ax.set_xlim(-4, 4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    _save(fig, os.path.join(out_dir,
                            f"bias_hist{'_' + kind if kind else ''}"))
    plt.close(fig)



# columns of the r estimate in the tables of the tree and of the profile
R_COLS = {'tree': dict(med='r_med', std='r_std', lo1='r_lo1', hi1='r_hi1',
                       r95='r_95', label='tree'),
          'profile': dict(med='r_med_pl', std='r_std_pl', lo1='r_lo1_pl',
                          hi1='r_hi1_pl', r95='r_95_pl0',
                          label='profile scheme')}


def plot_r_sets(root, out_dir, unblind=False, kind=None, part='tree'):
    """
    r set by set: median and 68% interval (detections filled, upper limits
    open) and the 95% upper limit (bar with a downward arrow), for the
    tree or the profile scheme (part). kind: one kind of sets; None: one
    figure per kind. Blind: only the estimates, the sets labelled set<i>.
    Unblinded: also the true r (star), the wrong conclusions (red: true r
    above r_95, or detection with true r = 0), the detections with a small
    true r (yellow: < 3e-3), coverage and bias in the title, the sky of
    each set below the axis. Writes r_sets_<part>_<kind>.png/pdf.
    """
    rows = _table(root, part, unblind)
    if rows is None:
        if part == 'tree':
            raise FileNotFoundError(
                f"results/tree{'_unblinded' if unblind else ''}.csv "
                f"missing: run bbsure-collect{' --unblind' if unblind else ''}"
                " first")
        return                          # no profile scheme
    kinds = [kind] if kind else sorted({r['kind'] for r in rows})
    for k in kinds:
        _r_sets(_of_kind(rows, k), out_dir, unblind, k, part)


def _r_sets(rows, out_dir, unblind, kind, part):
    c = R_COLS[part]
    rows = sorted(rows, key=lambda r: r['name'])
    if not rows:
        return

    def col(key, scale=1e3):
        return np.array([float(r[key]) * scale if r.get(key) not in
                         (None, '') else np.nan for r in rows])
    # set number from the name (set007_rnd -> 7), else the order
    try:
        i = np.array([int(r['name'].split('_')[0][3:]) for r in rows])
    except ValueError:
        i = np.arange(len(rows))
    rm, sd = col(c['med']), col(c['std'])
    lo, hi, r95 = col(c['lo1']), col(c['hi1']), col(c['r95'])
    det = np.array([r['conclusion'] == 'r_detection' for r in rows])
    ul = ~det

    C_DET, C_UL, C_TRUE = '#2a6fdb', '#d9822b', '#1b1b1b'
    plt = _style()
    fig, ax = plt.subplots(figsize=(max(15, 0.11 * len(rows)), 5.2))
    ax.axhline(0, color='#bbbbbb', lw=0.8, zorder=0)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6, zorder=0)
    ax.errorbar(i[det], rm[det], yerr=[rm[det] - lo[det], hi[det] - rm[det]],
                fmt='o', ms=4, color=C_DET, ecolor=C_DET, elinewidth=1.2,
                capsize=0, zorder=3,
                label='r detection: median, 68% interval')
    ax.errorbar(i[ul], rm[ul], yerr=[rm[ul] - lo[ul], hi[ul] - rm[ul]],
                fmt='o', ms=4, mfc='white', color=C_UL, ecolor=C_UL,
                elinewidth=1.2, capsize=0, zorder=3,
                label='upper limit: median, 68% interval')
    ax.scatter(i[ul], r95[ul], marker='_', s=110, lw=1.8, color=C_UL,
               zorder=3, label='upper limit: $r_{95}$')
    for x, y in zip(i[ul], r95[ul]):
        ax.annotate('', xy=(x, y - 1.6), xytext=(x, y),
                    arrowprops=dict(arrowstyle='-|>', color=C_UL, lw=1.0,
                                    mutation_scale=7), zorder=3)

    head = f"{kind}, {c['label']}"
    if unblind:
        rt = col('r_true')
        ax.scatter(i, rt, marker='*', s=70, color=C_TRUE, edgecolor='white',
                   lw=0.4, zorder=4, label='true r')
        bad = (ul & (rt > r95)) | (det & (rt == 0))
        if bad.any():
            ax.scatter(i[bad], rt[bad], marker='o', s=230, facecolor='none',
                       edgecolor='#d62728', lw=1.6, zorder=5,
                       label='wrong: true r above $r_{95}$, or detection '
                             'with r = 0')
            for x in i[bad]:
                ax.axvspan(x - 0.5, x + 0.5, color='#d62728', alpha=0.08,
                           zorder=0)
        low = det & (rt < 3) & ~bad
        if low.any():
            ax.scatter(i[low], rt[low], marker='o', s=230, facecolor='none',
                       edgecolor='#d4a106', lw=1.6, zorder=5,
                       label=r'detection with true r < $3\times10^{-3}$')
            for x in i[low]:
                ax.axvspan(x - 0.5, x + 0.5, color='#f2c94c', alpha=0.18,
                           zorder=0)
        # sky of each set below the axis (if it changes from set to set)
        skies = [r.get('sky', '') for r in rows]
        if len(set(skies)) > 1:
            for x, sk in zip(i, skies):
                ax.text(x, -0.02, sk, rotation=90, ha='center', va='top',
                        fontsize=6, color=INK,
                        transform=ax.get_xaxis_transform())
            ax.tick_params(axis='x', pad=26)
        ax.set_xlabel('set')
        pull = (rm - rt) / sd
        cov = (np.sum(det & (rt >= lo) & (rt <= hi)),
               np.sum(ul & (rt <= r95)))
        title = (f"{head}: {len(rows)} sets — {det.sum()} detections "
                 f"(true r in 68%: {cov[0]}/{det.sum()}), {ul.sum()} upper "
                 f"limits (true r < r$_{{95}}$: {cov[1]}/{ul.sum()}) — "
                 f"bias {np.nanmean(pull):+.2f} $\\pm$ "
                 f"{np.nanstd(pull):.2f}")
    else:
        # blind: only the set labels
        ax.set_xticks(i)
        ax.set_xticklabels([f'set{x}' for x in i], rotation=90,
                           fontsize=6)
        title = (f"{head}, blind: {len(rows)} sets — {det.sum()} "
                 f"detections, {ul.sum()} upper limits")
    ax.set_xlim(i.min() - 1, i.max() + 1)
    ax.set_ylabel(r'$r \times 10^{3}$')
    ax.set_title(title, fontsize=11, color='#1b1b1b', loc='left', pad=48)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    # legend: true r, the estimates, then the flags
    h, lab = ax.get_legend_handles_labels()
    first = ['true r', 'r detection: median, 68% interval',
             'upper limit: median, 68% interval', 'upper limit: $r_{95}$']
    order = ([lab.index(x) for x in first if x in lab]
             + [k for k, x in enumerate(lab) if x not in first])
    ax.legend([h[k] for k in order], [lab[k] for k in order],
              loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False,
              ncol=4, fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, f'r_sets_{part}_{kind}'))
    plt.close(fig)


def plot_r_vs_true(root, out_dir, kind=None, part='tree'):
    """
    Estimated r (median +- sigma) vs true r, one panel: the sets of one
    kind (None: all), tree or profile scheme (part; the profile only if it
    ran). Colour = conclusion (detection / upper limit); the line
    estimated = true and a fit weighted with 1/sigma^2, r_est = a + b
    r_true. Writes r_vs_true_<part>[_<kind>].png/pdf. Needs the unblinded
    tables.
    """
    rows = _table(root, part, True)
    if rows is None:
        if part == 'tree':
            raise FileNotFoundError("results/tree_unblinded.csv missing: run "
                                    "bbsure-collect --unblind first")
        return
    c = R_COLS[part]
    sel = [r for r in _of_kind(rows, kind)
           if r.get(c['med']) not in (None, '')
           and r.get(c['std']) not in (None, '')]
    if len(sel) < 2:
        print(f"r_vs_true: {len(sel)} sets, no figure")
        return
    t = 1e3 * np.array([float(r['r_true']) for r in sel])
    m = 1e3 * np.array([float(r[c['med']]) for r in sel])
    s = 1e3 * np.array([float(r[c['std']]) for r in sel])
    det = np.array([r['conclusion'] == 'r_detection' for r in sel])

    C_DET, C_UL = '#2a6fdb', '#d9822b'
    plt = _style()
    fig, ax = plt.subplots(figsize=SMALL)
    xmax = t.max() * 1.05 + 1
    ymin = min(-2., (m - s).min() - 1)
    ymax = (m + s).max() * 1.03 + 1
    lim = max(xmax, ymax)
    for mask, col, name in ((det, C_DET, 'r detection'),
                            (~det, C_UL, 'upper limit')):
        ax.errorbar(t[mask], m[mask], yerr=s[mask], fmt='o', ms=4,
                    color=col, ecolor=col, elinewidth=0.8, alpha=0.8,
                    label=f'{name} ({mask.sum()})')
    ax.plot([-5, lim], [-5, lim], color='#1b1b1b', lw=1, zorder=0,
            label='estimated = true')
    # weighted fit m = a + b t
    w = 1 / s ** 2
    A = np.vstack([np.ones_like(t), t]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a0, b0 = cov @ (A.T @ (w * m))
    xx = np.linspace(0, lim, 50)
    ax.plot(xx, a0 + b0 * xx, color='#c0392b', lw=1.5, ls='--',
            label=f'fit: a = {a0:+.2f} ± {np.sqrt(cov[0, 0]):.2f}, '
                  f'b = {b0:.2f} ± {np.sqrt(cov[1, 1]):.2f}')
    bias = (m - t) / s
    ax.set_title(f"{kind + ', ' if kind else ''}{c['label']}: {len(sel)} "
                 f"sets — bias {bias.mean():+.2f} ± "
                 f"{bias.std(ddof=1) / np.sqrt(len(bias)):.2f}",
                 fontsize=10.5, color='#1b1b1b', loc='left')
    ax.set_xlim(-1, xmax)
    ax.set_ylim(ymin, ymax)
    ax.grid(color='#e6e6e6', lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.set_xlabel(r'$r_{\rm true}\ [10^{-3}]$')
    ax.set_ylabel(r'$r$ estimated (median $\pm\,\sigma$) $[10^{-3}]$')
    fig.text(0.99, 0.005, 'colour: conclusion; fit weighted with 1/σ²',
             ha='right', fontsize=8, color=INK)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, f"r_vs_true_{part}"
                            f"{'_' + kind if kind else ''}"))
    plt.close(fig)


# r = 0 flag: grades of ln B(model with r = 0 vs M_0,r)
GRADES = ('✓✓', '✓', '✗', '✗✗')
GRADE_RANK = {'': 0, '✗✗': 0.5, '✗': 1, '✓': 2, '✓✓': 3}
GRADE_COL = {'✓✓': '#2c5f8e', '✓': '#86afd6', '✗': '#f1a7c5',
             '✗✗': '#c42a6e'}
GRADE_LAB = {'✓✓': 'r = 0 preferred by a lot  (✓✓)',
             '✓': 'r = 0 preferred by a little  (✓)',
             '✗': 'r = 0 disfavoured by a little  (✗)',
             '✗✗': 'r = 0 disfavoured by a lot  (✗✗)'}


def r0_grade(lnb, err):
    """Grade of x = ln B(model with r = 0 vs model with r free): by a lot
    if |x| >= max(1, 2 sigma) (beyond the inconclusive range of the
    Jeffreys scale and the numerical error), else by a little."""
    if lnb is None or lnb != lnb:
        return ''
    b = max(1., 2 * err if err is not None and err == err else 0.)
    if lnb > 0:
        return '✓✓' if lnb >= b else '✓'
    return '✗' if lnb > -b else '✗✗'


def r0_comparisons(tree_dir):
    """The comparisons with r = 0 of a set that enter its r = 0 flag:
    [{what, lnB, lnB_err, grade}] for the evidence comparisons M_1,0 vs
    M_0,r of the tree (decision log, nodes pref) and the final model with
    r = 0 vs r free (conclusion, -lnB_rfree_vs_r0); lnB > 0: r = 0
    preferred."""
    import json
    with open(os.path.join(tree_dir, 'decision_log.json')) as f:
        log = json.load(f)
    with open(os.path.join(tree_dir, 'conclusion.json')) as f:
        c = json.load(f)
    out = [dict(what=e['question'], lnB=e['lnB'], lnB_err=e.get('lnB_err'),
                grade=r0_grade(e['lnB'], e.get('lnB_err')))
           for e in log if e.get('node') == 'pref'
           and e.get('question', '').startswith('Is M_1,0 (')
           and 'lnB' in e and not e.get('method')]
    if c.get('lnB_rfree_vs_r0') is not None:
        x = -c['lnB_rfree_vs_r0']
        out.append(dict(what=f"final model {c.get('model')} with r = 0 vs "
                             "r free", lnB=x, lnB_err=c.get('lnB_err'),
                        grade=r0_grade(x, c.get('lnB_err'))))
    return out


def set_r0_flag(tree_dir):
    """r = 0 flag of a set: the highest grade among its comparisons with
    r = 0 (r0_comparisons)."""
    return max((x['grade'] for x in r0_comparisons(tree_dir)),
               key=lambda g: GRADE_RANK[g], default='')


def plot_r0flag(root, out_dir, unblind=False, kind=None, part='tree'):
    """
    Sets in increasing estimated r (median of the tree, or r* of the
    profile scheme: part; with the 68% interval), coloured by the r = 0
    flag (set_r0_flag, from the tree); circle: r detection, triangle: upper
    limit; the set number above each. kind: one kind of sets; None: one
    figure per kind. Unblinded: also the true r (star) and the sky of each
    set under the axis. Writes r0flag_<part>_<kind>.png/pdf.
    """
    rows = _table(root, part, unblind)
    if rows is None:
        if part == 'tree':
            raise FileNotFoundError(
                f"results/tree{'_unblinded' if unblind else ''}.csv "
                f"missing: run bbsure-collect{' --unblind' if unblind else ''}"
                " first")
        return
    kinds = [kind] if kind else sorted({r['kind'] for r in rows})
    for k in kinds:
        _r0flag(root, _of_kind(rows, k), out_dir, unblind, k, part)


def _r0flag(root, rows, out_dir, unblind, kind, part):
    from matplotlib.lines import Line2D
    est = 'r_star_final' if part == 'profile' else 'r_med'
    c = R_COLS[part]

    def f(r, k):
        return (1e3 * float(r[k]) if r.get(k) not in (None, '')
                else float('nan'))
    d = []
    for r in rows:
        try:
            num = int(r['name'].split('_')[0][3:])
        except ValueError:
            num = None
        d.append(dict(name=r['name'], num=num, rs=f(r, est),
                      lo=f(r, c['lo1']), hi=f(r, c['hi1']),
                      c=r['conclusion'], rt=f(r, 'r_true'),
                      sky=r.get('sky', ''),
                      g=set_r0_flag(os.path.join(root, 'runs', r['name'],
                                                 'tree'))))
    d = sorted(d, key=lambda r: (r['rs'], r['name']))
    if not d:
        return

    ink, soft, edge = '#2f3640', '#8a919c', '#4a4a4a'
    plt = _style()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right':
                         False, 'axes.spines.left': False,
                         'axes.edgecolor': soft, 'xtick.color': soft,
                         'ytick.color': soft, 'axes.labelcolor': ink,
                         'ytick.left': False})
    fig, ax = plt.subplots(figsize=(max(15, 0.12 * len(d)), 5.4))
    ax.set_facecolor('#f7f7f5')
    col = dict(GRADE_COL, **{'': '#c4c8ce'})
    for j, r in enumerate(d):
        ax.plot([j, j], [r['lo'], r['hi']], color=col[r['g']], lw=1.6,
                alpha=0.8, solid_capstyle='round', zorder=1)
    for g in col:
        for conc, mk, sz in (('r_detection', 'o', 85),
                             ('upper_limit', 'v', 95)):
            jj = [j for j, r in enumerate(d)
                  if r['g'] == g and r['c'] == conc]
            ax.scatter(jj, [d[j]['rs'] for j in jj], s=sz, marker=mk,
                       c=col[g], edgecolors=edge, linewidths=0.8, zorder=3)
    if unblind:
        ax.scatter(range(len(d)), [r['rt'] for r in d], marker='*', s=70,
                   color='#1b1b1b', edgecolor='white', lw=0.4, zorder=4)
    for j, r in enumerate(d):
        top = np.nanmax([r['hi'], r['rs'], r['rt'] if unblind else np.nan])
        ax.text(j, top + 0.6, str(r['num'] if r['num'] is not None
                                  else r['name']),
                rotation=90, ha='center', va='bottom', fontsize=6.5,
                color=ink)
    ax.axhline(0, color=soft, lw=0.8, zorder=0)
    ax.grid(axis='y', color='white', lw=1.4)
    ax.set_axisbelow(True)
    ax.set_xlim(-2, len(d) + 1)
    ax.set_ylabel('r  [10$^{-3}$]', fontsize=11)
    ax.set_xticks([])
    if unblind:
        for j, r in enumerate(d):
            ax.text(j, -0.015, r['sky'], rotation=90, ha='center',
                    va='top', fontsize=6.5, color=ink,
                    transform=ax.get_xaxis_transform())
        ax.set_xlabel('sets, in increasing estimated r (sky under each '
                      'set)', fontsize=11, labelpad=34)
    else:
        ax.set_xlabel('sets, in increasing estimated r', fontsize=11)
    what = ('best fit r* of the chosen model (profile scheme)'
            if part == 'profile' else 'median of r (tree)')
    ax.text(0, 1.03, f'{kind}: r = 0 flag', transform=ax.transAxes,
            fontsize=13, fontweight='bold', color=ink, va='bottom')
    ax.text(0.16, 1.03, f'{what} and its 68% interval; conclusion of the '
            f"{c['label']}{'' if unblind else '; blind'}",
            transform=ax.transAxes, fontsize=10.5, color=soft, va='bottom')
    n = {g: sum(r['g'] == g for r in d) for g in GRADES}
    sym = [Line2D([], [], marker='o', ls='', mfc='#c4c8ce', mec=edge,
                  mew=0.8, ms=10, label='circle: r detection'),
           Line2D([], [], marker='v', ls='', mfc='#c4c8ce', mec=edge,
                  mew=0.8, ms=10, label='triangle: upper limit')]
    if unblind:
        sym.append(Line2D([], [], marker='*', ls='', color='#1b1b1b',
                          mec='white', mew=0.4, ms=11, label='star: true r'))
    cs = [Line2D([], [], marker='o', ls='', mfc=GRADE_COL[g], mec=edge,
                 mew=0.8, ms=11, label=f'{GRADE_LAB[g]}: {n[g]}')
          for g in GRADES]
    fig.legend(handles=sym + cs, loc='upper center',
               ncol=4 if unblind else 3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.0), columnspacing=2.4,
               handletextpad=0.6, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, os.path.join(out_dir, f'r0flag_{part}_{kind}'))
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Path of one set through the tree and the profile scheme
# ═══════════════════════════════════════════════════════════════════════════

# path of a set through the tree (plot_tree_path): blue boxes = fits and
# actions of the tree, cream = questions, violet = profile scheme, green =
# upper limit, red = r detection
TP_COLORS = {'box': ('#2a6fdb', '#eaf1fc'), 'dia': ('#d9822b', '#fff4e0'),
          'pbox': ('#7b4fd6', '#f1eafc'), 'ul': ('#2f9e44', '#e6f4ea'),
          'det': ('#d9534f', '#fbe9e7'), 'grey': ('#868e96', '#f1f3f5')}
QUESTION = ('chi2', 'r1sigma', 'resid', 'pref', 'r3sigma')
LABEL = re.compile(r'M_[A-Za-z0-9+\-_]+?_(?:r|0)\b')
WRAP = 140          # characters per line (of the mathtext source)
LH = 1.0            # line height (data units)
PAD = 0.6           # vertical padding inside a box
GAP = 1.4           # vertical gap between boxes (arrow)
WIDTH = 36.         # box width (data units)


# order (beta, T) of a moment map -> name, for the component of the prefix
TERM = {'00': 'A', '10': r'\beta', '20': r'\beta^2', '01': 'T'}

# plain text of the logs -> mathtext (applied outside $...$ only)
TEX = [(r'M_(\d),(r|0)', r'$M_{\1,\2}$'), (r'M\*', r'$M^*$'),
       (r'\bchi2\b', r'$\\chi^2$'), (r'\bln ([ZB])\b', r'$\\ln \1$'),
       (r'\bRes_wr\b', r'Res$_{\\rm wr}$'),
       (r'\bRes_r0\b', r'Res$_{\\rm r0}$'), (r'\br_min\b', r'$r_{\\rm min}$'),
       (r'\bM_1\b', r'$M_1$'), (r'\bDelta (AIC|BIC)\b', r'$\\Delta$\1'),
       (r'\bsigma\b', r'$\\sigma$'), (r'(?<![\w$])r(?![\w$])', r'$r$'),
       (r'<- ', '← '), (r'-> ', '→ ')]


def tex(s):
    """Apply TEX to the parts of s outside $...$."""
    for pat, rep in TEX:
        seg = s.split('$')
        s = '$'.join(re.sub(pat, rep, x) if i % 2 == 0 else x
                     for i, x in enumerate(seg))
    return s


def spec_name(pref, spec):
    """w10w10 of d -> beta_d x beta_d; w00w10 of ds -> A_d x beta_s (dust x
    synch cross terms: the first map is the dust one, the second the synch
    one), in mathtext."""
    a, b = spec[1:3], spec[4:6]
    ca, cb = ('d', 's') if pref == 'ds' else (pref, pref)
    return f"${TERM.get(a, a)}_{ca}\\times {TERM.get(b, b)}_{cb}$"


def fam_tex(g):
    """Moment group -> its spectrum (mathtext)."""
    G = MOMENT_GROUPS.get(g)
    if G is None:
        return g
    return ', '.join(spec_name(G['pref'], x) for x in G['spectra'])


def short(lab):
    """M_d11+s11_r -> the moment spectra of the model in mathtext
    ('beta_d x beta_d, beta_s x beta_s'), as in the results table; ', r = 0'
    if r is fixed."""
    if not lab or not LABEL.fullmatch(lab):
        return str(lab)
    try:
        M = model_from_label(lab)
    except ValueError:              # not a model label of this version
        return str(lab)
    parts = []
    for g in sorted(M.moments):
        G = MOMENT_GROUPS[g]
        parts += [spec_name(G['pref'], x) for x in G['spectra']]
    s = ', '.join(parts) or 'no moments'
    return s + (', $r = 0$' if not M.r_free else '')


def shorten(text):
    # logs written before the wording was unified ('not disfavoured w.r.t.')
    text = text.replace('not disfavoured w.r.t.', 'preferred over')
    return LABEL.sub(lambda m: short(m.group(0)), text)


def pm(e, k, err, f='.4f'):
    return f"{e[k]:{f}} ± {e[err]:{f}}"


def tree_step(e, phase, early):
    """Step of the flowchart of a node of the tree; phase = 'wr' or 'r0'
    (search in progress) or None; early = r compatible with 0 at 1 sigma."""
    n, q = e['node'], e['question']
    wr = phase != 'r0'
    if n == 'fit':
        return '1'
    if n in ('chi2', 'r1sigma'):
        return {'chi2': '2', 'r1sigma': '3'}[n]
    if n == 'resid':
        return '4–5' if q.startswith('Res_wr') else '13–14'
    if n == 'pref':
        if q.startswith('Is M_1,0'):
            return '17'
        return ('8' if e.get('method') else '10') if wr else '16'
    if n == 'replace':
        return '11'
    if n == 'r0order':
        return '15'
    if n == 'r0chain':
        return '17' if e['answer'] == 'Yes' else '18'
    if n == 'm10':
        return '17'
    if n == 'unfittable':
        return '7' if wr else '16'
    if n in ('r3sigma',):
        return '19'
    if n == 'END':
        return '3' if early else '19'
    return ''


def letters(items):
    """Steps met more than once: a, b, c, ... for each visit (consecutive
    boxes of the same step are one visit and share the label)."""
    visit, prev = [], None
    for it in items:
        st = it[4]
        visit.append(st if st != prev else None)
        prev = st
    count = {}
    for st in visit:
        if st:
            count[st] = count.get(st, 0) + 1
    out, seen, lab = [], {}, ''
    for it, v in zip(items, visit):
        st = it[4]
        if v is not None or not st:
            lab = st
            if st and count.get(st, 0) > 1:
                seen[st] = seen.get(st, 0) + 1
                lab = st + 'abcdefghijklmnopqrstuvwxyz'[seen[st] - 1]
        out.append(it[:4] + (lab,))
    return out


def tree_items(ev):
    """(colour, [lines], answer, flags, step) for the nodes of the tree."""
    items, pending = [], []
    phase, early = None, False
    for e in ev:
        before = len(items)
        n, q, a = e['node'], e['question'], e['answer']
        if n == 'fit' and q == f"fit of {e.get('model')}":
            phase = None
        if n == 'resid':
            phase = 'wr' if q.startswith('Res_wr') else 'r0'
        if n == 'r1sigma':
            early = a == 'Yes'
        if n == 'r3sigma':
            early = False
        if n == 'fit':
            # a new M_0,r: the first fit of each iteration
            if q == f"fit of {e.get('model')}":
                nums = (f"r = {pm(e, 'r_med', 'r_std')},  "
                        f"ln Z = {e['logZ']:.1f}")
                if items and items[-1][1][0].startswith('M_0,r = M_1,r'):
                    # the new M_0,r just adopted: its numbers in that box
                    items[-1][1][1:] = [nums]
                else:
                    items.append(('green', [f"M_0,r = {short(e['model'])}",
                                            nums], None))
        elif n == 'chi2':
            items.append(('yellow', ['is chi2 good?',
                                     f"chi2 = {e['chi2']:.1f} / {e['dof']},"
                                     f"  PTE = {e['pte']:.3g}"], a))
        elif n == 'r1sigma':
            items.append(('yellow', ['is r compatible with zero at 1 sigma?',
                                     f"68%: [{e['r_lo1']:.4f}, "
                                     f"{e['r_hi1']:.4f}]"], a))
        elif n == 'resid_fit':
            pending.append(e)
        elif n == 'resid':
            name = q.split(':')[0]
            head = f"{name}: residuals of {short(e['base'])}" \
                if e.get('base') else name
            lines = [head]
            for p in pending:
                g = re.search(r'moment (\S+) on', p['question'])
                g = g.group(1) if g else '?'
                s = f"  {fam_tex(g)}: {p['answer']}"
                if p.get('dchi2') is not None:
                    # residual test: Delta chi2 against the threshold of
                    # the stage (aic: 2k, bic: k ln N)
                    thr = p.get('dchi2_thr')
                    s += (f"  (Δχ² = {p['dchi2']:.1f}"
                          + (f" vs {thr:.1f}" if thr is not None
                             and thr == thr else '')
                          + (f", {p['stage'].upper()}" if p.get('stage')
                             else '') + ')')
                lines.append(s)
            pending = []
            items.append(('purple', lines + ['moment detected?'], a))
        elif n == 'pref':
            lines = [shorten(q)]
            flags = node_flags(e)
            if e.get('method'):
                lines.append(f"ln B ≈ {e['lnB']:.1f} from the ML fits: "
                             "clearly rejected, no evidence run")
            elif 'lnB' in e:
                s = f"ln B = {e['lnB']:.2f} ± {e['lnB_err']:.2f}"
                if max(e.get('evidence_runs', [1])) > 1:
                    s += f"  (evidence runs {e['evidence_runs']})"
                lines.append(s)
            items.append(('red', lines, a, flags))
        elif n == 'replace':
            src = q[q.find('(') + 1:q.rfind(')')] if '(' in q else ''
            items.append(('green', [f"M_0,r = M_1,r = {short(a)}"
                                    + (f"  (from {src[5:]})" if src else ''),
                                    ''], None))
        elif n == 'r3sigma':
            items.append(('yellow', ['is r compatible with zero at 3 sigma?',
                                     f"99.7%: [{e['r_lo3']:.4f}, "
                                     f"{e['r_hi3']:.4f}]"], a))
        elif n == 'END':
            fit = [f for f in ev if f['node'] == 'fit'
                   and f.get('model') == e.get('model') and 'chi2' in f]
            chi = (fit[-1]['chi2'], fit[-1]['dof']) if fit else None
            items.append(end_item(e, short(e.get('model')), chi))
        else:
            items.append(('grey', [shorten(q)], a))
        st = tree_step(e, phase, early)
        for k in range(before, len(items)):
            col, lines, ans = items[k][:3]
            fl = items[k][3] if len(items[k]) > 3 else []
            if col in ('blue', 'orange'):
                col = 'ul' if col == 'blue' else 'det'
            elif n in QUESTION:
                col = 'dia'
            else:
                col = 'box'
            items[k] = (col, lines, ans, fl, st)
    return letters(items)


# flags as in the results page: PTE < pte_flag; '≈' a decision taken on a
# borderline evidence comparison (|ln B - threshold| < 2 errors after the
# reruns); 'r=0' a model with r = 0 against M_0,r: preferred by a lot (✓✓),
# by a little (✓, |ln B| < max(LNB_FLAG, 2 errors)), not preferred by a
# little (✗); ≈ = choice with |ln B - threshold| < max(LNB_FLAG, 2 errors)
# (LNB_FLAG = 1: inconclusive on the Jeffreys scale of Trotta 2008, the
# lnB_flag of the tree)
UND_BAND = 2.
LNB_FLAG = 1.


def band(err):
    """Half width of the 'by a little' band around a threshold."""
    return max(LNB_FLAG, UND_BAND * (err if err == err else 0.))


def r0_flag(x, err):
    """x = ln B(model with r = 0 vs M_0,r)."""
    if x > 0:
        return 'r=0 ✓✓' if x >= band(err) else 'r=0 ✓'
    return 'r=0 ✗' if x > -band(err) else None


def node_flags(e):
    """Flags of a comparison node ('pref')."""
    if 'lnB' not in e or e.get('method'):
        return []
    thr = e.get('lnB_preferred', 0.)
    out = ['≈'] if abs(e['lnB'] - thr) < band(e['lnB_err']) else []
    if e['node'] == 'pref' and e['question'].startswith('Is M_1,0'):
        f = r0_flag(e['lnB'], e['lnB_err'])
        out += [f] if f else []
    return out


def end_item(e, model, chi=None, where=''):
    """Conclusion box; chi = (chi2, dof) of the final model."""
    extra = [] if chi is None else \
        [f"chi2{where} = {chi[0]:.1f} / {chi[1]},  "
         f"PTE = {stats.chi2.sf(chi[0], chi[1]):.3g}"]
    if e.get('low_pte'):
        extra.append("low PTE: the model does not describe the data well")
    if e.get('lnB_rfree_vs_r0') is not None:
        extra.append(f"ln B(r free vs r = 0) = {e['lnB_rfree_vs_r0']:.2f} ± "
                     f"{e['lnB_err']:.2f}  (same model with r = 0; not used "
                     "for the decision)")
    # choices taken with |ln B| < max(1, 2 errors) (also after the
    # repetitions)
    for c in e.get('undecided_choices') or []:
        extra.append(f"undecided: {short(c['chosen'])} over "
                     f"{short(c['other'])} (ln B = {c['lnB']:.2f} ± "
                     f"{c['lnB_err']:.2f})")
    flags = []
    if e.get('low_pte'):           # PTE < pte_flag of the tree config
        flags.append('PTE')
    if e.get('lnB_rfree_vs_r0') is not None:
        f = r0_flag(-e['lnB_rfree_vs_r0'], e['lnB_err'])
        flags += [f] if f else []
    if e.get('conclusion') == 'upper_limit':
        r95 = e.get('r_95', e.get('r_95_pl0'))
        return ('blue', ['UPPER LIMIT', model, f"r < {r95:.4f} (95%)"]
                + extra, None, flags)
    if e.get('conclusion') == 'r_detection':
        med = e.get('r_med', e.get('r_med_pl'))
        lo = e.get('r_lo1', e.get('r_lo1_pl'))
        hi = e.get('r_hi1', e.get('r_hi1_pl'))
        return ('orange', ['r DETECTION', model,
                           f"r = {med:.4f} [{lo:.4f}, {hi:.4f}] (68%)"]
                + extra, None, flags)
    return ('grey', [shorten(e['question'])], e['answer'], flags)


def profile_items(ev, res, ndata=None, tree_ev=()):
    """(colour, [lines], answer) for the nodes of the profile scheme;
    ndata: size of the data vector (for the dof at r = r_min); tree_ev: log
    of the tree (groups of the Res_r0 chain)."""
    comp = (res or {}).get('comparison') or {}
    items = []
    if res:
        from ..profile_scheme import chain_candidates
        cands = '; '.join(' + '.join(fam_tex(g) for g in lab.split('+'))
                          for lab in chain_candidates(list(tree_ev))) \
            or 'none'
        items.append(('pbox', [f"M* = {short(res['model_tree'])}",
                               f"candidates from the last Res_r0: {cands}"],
                      None, [], '20'))
    rows = [e for e in ev if e['node'] == 'compare']
    if rows:
        best = max((e for e in rows if 'logZ' in e),
                   key=lambda e: comp.get(e['question'].split()[0], e)
                   ['logZ'], default=None)
        lines = ['profile in r of each model, then compare each model at its '
                 'own r* (local evidence)']
        for e in rows:
            lab = e['question'].split()[0]
            if 'logZ' not in e:
                lines.append(f"  {short(lab)}: {e['answer']}")
                continue
            c = comp.get(lab, e)
            s = f"  {short(lab)}: r = {e['r_min']:.4f}, " \
                f"ln Z = {c['logZ']:.2f} ± {c['logZerr']:.2f}"
            if len(c.get('logZ_runs') or []) > 1:
                s += f" ({len(c['logZ_runs'])} runs)"
            lines.append(s + ('  <- best' if e is best else ''))
        items.append(('pbox', lines, None,
                      ['≈'] if (res or {}).get('undecided') else [],
                      '21–22'))
    for e in ev:
        n, q, a = e['node'], e['question'], e['answer']
        if n == 'final':
            items.append(('pbox', ['winning model: ' + short(a)], None, [],
                          '22'))
        elif n == 'post':
            items.append(('pbox', ['posterior of r from the profile; other '
                                   'parameters from P(θ | r = r*, data), '
                                   'emcee with r fixed at r*'], None, [],
                          '23'))
        elif n == 'r3sigma':
            items.append(('dia', ['is 0 within the central 3 sigma of P(r)?',
                                  '(posterior from the profile)',
                                  f"99.7%: [{e['r_lo3']:.4f}, "
                                  f"{e['r_hi3']:.4f}]"], a, [], '24'))
        elif n == 'END':
            # chi2 of the final model at the minimum of its profile; free
            # parameters = those of the posterior at fixed r ('post' node)
            post = [p for p in ev if p['node'] == 'post']
            npar = len([k for k in post[-1] if k.endswith('_med')]) \
                if post else None
            chi = (e['chi2_at_rstar'], ndata - npar) \
                if ndata and npar and 'chi2_at_rstar' in e else None
            col, lines, ans, fl = end_item(e, short(e.get('model_final')),
                                           chi, ' at r_min')
            items.append(({'blue': 'ul', 'orange': 'det'}.get(col, col),
                          lines, ans, fl, '24'))
        elif n != 'compare':
            items.append(('grey', [shorten(q)], a, [], ''))
    return letters(items)


def wrap(lines):
    """Lines in mathtext, wrapped (never inside $...$); the first bold."""
    out = []
    for i, s in enumerate(lines):
        seg = tex(s).split('$')
        s = '$'.join(x.replace(' ', '\0') if k % 2 else x
                     for k, x in enumerate(seg))
        w = textwrap.wrap(s, WRAP, subsequent_indent='    ') or ['']
        out += [(t.replace('\0', ' '), i == 0) for t in w]
    return out


FLAG_COLORS = {'≈': ('#f2c94c', '#b8901a'), 'PTE': ('#7b4fd6', '#5a34a8'),
               'r=0': ('#b4a7d6', '#674ea7')}


def draw_column(ax, items, x0, title, num_color='#2a6fdb'):
    """Boxes from the top (y = 0) downwards; returns the boxes (x, y, h)."""
    from matplotlib.patches import FancyBboxPatch
    ax.text(x0 + WIDTH / 2, 1.2, title, ha='center', va='bottom',
            fontsize=11, fontweight='bold')
    y, boxes = 0., []
    for item in items:
        col, lines, ans = item[:3]
        flags = item[3] if len(item) > 3 else []
        wl = wrap(lines)
        if ans is not None:
            wl += [(t, True) for t, _ in wrap([f"→ {shorten(str(ans))}"])]
        h = len(wl) * LH + 2 * PAD
        edge, face = TP_COLORS[col]
        ax.add_patch(FancyBboxPatch((x0, y - h), WIDTH, h,
                                    boxstyle='round,pad=0,rounding_size=0.5',
                                    ec=edge, fc=face, lw=1.3))
        for k, (t, bold) in enumerate(wl):
            ax.text(x0 + 0.8, y - PAD - (k + 0.5) * LH, t, va='center',
                    ha='left', fontsize=8,
                    fontweight='bold' if bold else 'normal')
        if boxes:
            ax.annotate('', xy=(x0 + WIDTH / 2, y),
                        xytext=(x0 + WIDTH / 2, y + GAP),
                        arrowprops=dict(arrowstyle='->', lw=1.1))
        step = item[4] if len(item) > 4 else ''
        if step:
            ax.text(x0, y, step, ha='center', va='center', fontsize=8,
                    fontweight='bold', color='white', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.3,rounding_size=0.8',
                              fc=num_color, ec='none'))
        xb = x0 + WIDTH - 0.6
        for fl in reversed(flags):
            fc, ec = FLAG_COLORS.get(fl.split()[0], FLAG_COLORS['≈'])
            t = ax.text(xb, y, fl, ha='right', va='center', fontsize=8.5,
                        fontweight='bold', zorder=5,
                        color='#fff' if fl == 'PTE' else '#1b1b1b',
                        bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.6',
                                  fc=fc, ec=ec, lw=0.8))
            # next badge to the left of this one (its width from the renderer)
            bb = t.get_window_extent(ax.figure.canvas.get_renderer())
            x_left = ax.transData.inverted().transform((bb.x0, bb.y0))[0]
            xb = x_left - 0.7
        boxes.append((x0, y, h))
        y -= h + GAP
    return boxes


def plot_tree_path(root, out_dir, name, title=None):
    """
    Path of the set name through the tree: one box per node of its
    decision_log.json (question, answer, key numbers), the tree on the left
    and the profile scheme on the right (if it ran); the step of each box,
    the flags (PTE, undecided choices, r = 0) as badges. Reads
    <root>/runs/<name>/tree and profile; writes tree_path.png/pdf in
    out_dir.
    """
    plt = _style()
    run = os.path.join(root, 'runs', name)
    with open(os.path.join(run, 'tree', 'decision_log.json')) as fh:
        ev = json.load(fh)
    columns = [(tree_items(ev), 'tree (Bayesian)')]
    pdir = os.path.join(run, 'profile')
    if os.path.isfile(os.path.join(pdir, 'decision_log.json')):
        with open(os.path.join(pdir, 'decision_log.json')) as fh:
            pev = json.load(fh)
        rf = os.path.join(pdir, 'conclusion.json')
        res = None
        if os.path.isfile(rf):
            with open(rf) as fh:
                res = json.load(fh)
        fits = [f for f in ev if f['node'] == 'fit' and 'nfree' in f]
        ndata = fits[0]['dof'] + fits[0]['nfree'] if fits else None
        columns.append((profile_items(pev, res, ndata, ev),
                        'profile scheme'))

    def height(items):
        return sum(len(wrap(it[1])) + (it[2] is not None) for it in items) \
            * LH + len(items) * (2 * PAD + GAP)

    H = max(height(it) for it, _ in columns) + 4
    W = len(columns) * (WIDTH + 6)
    fig = plt.figure(figsize=(W * 0.24, H * 0.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-2, W - 2)
    ax.set_ylim(-H + 3, 4)
    ax.axis('off')
    cols = [draw_column(ax, it, i * (WIDTH + 6), t,
                        '#2a6fdb' if i == 0 else '#7b4fd6')
            for i, (it, t) in enumerate(columns)]
    if len(cols) == 2:
        # from the conclusion of the tree to the profile scheme
        (x, y, h), (x2, y2, h2) = cols[0][-1], cols[1][0]
        xm, ya, yb = (x + WIDTH + x2) / 2, y - h / 2, y2 - h2 / 2
        ax.plot([x + WIDTH, xm, xm], [ya, ya, yb], color='#0b7285', lw=1.1)
        ax.annotate('', xy=(x2, yb), xytext=(xm, yb),
                    arrowprops=dict(arrowstyle='->', lw=1.1,
                                    color='#0b7285'))
    ax.text(-1, 3.4, title or name, fontsize=9, color='#495057', va='top')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'tree_path')
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=130)
    print('written', out + '.png')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Corner plot of one set
# ═══════════════════════════════════════════════════════════════════════════

def param_label(n):
    """Name of a BBPower parameter in LaTeX."""
    if n == 'r_tensor':
        return '$r$'
    m = re.match(r'(A|alpha)_(d|s|ds)_w(\d)(\d)w(\d)(\d)$', n)
    if m:
        sym = 'A' if m[1] == 'A' else r'\alpha'
        return f'${sym}^{{{m[2]}}}_{{{m[3]}{m[4]},{m[5]}{m[6]}}}$'
    fixed = {'beta_d': r'$\beta_d$', 'beta_s': r'$\beta_s$',
             'temp_d': r'$T_d$', 'epsilon_ds': r'$\epsilon_{ds}$',
             'amp_d_bb': r'$A_d$', 'amp_s_bb': r'$A_s$',
             'alpha_d_bb': r'$\alpha_d$', 'alpha_s_bb': r'$\alpha_s$',
             'A_lens': r'$A_{\rm lens}$'}
    return fixed.get(n, n.replace('_', r'\_'))


def plot_corner(root, out_dir, name, r_true=None, title=None):
    """
    Corner plot of the set name: posterior of the tree (evidence run of
    the final model, all the parameters, r included) and, if the profile
    scheme ran, its posterior (emcee of the final model with r fixed at
    r*; for r, the posterior from the profile) overlaid; only the tree
    otherwise. r_true: true r (black line), if known. Writes
    corner.png/pdf in out_dir.
    """
    import corner
    import yaml
    from ..config import free_param_names
    from ..runner import equal_weights_file, evidence_run_dir
    plt = _style()
    plt.rcParams.update({'font.size': 9})
    C_B, C_P = '#2a6fdb', '#e8590c'
    run = os.path.join(root, 'runs', name)
    tree = os.path.join(run, 'tree')

    # ── posterior of the tree ─────────────────────────────────────────────
    with open(os.path.join(tree, 'conclusion.json')) as fh:
        M0 = json.load(fh)['model']
    ev = evidence_run_dir(tree, M0)
    with open(os.path.join(ev, 'config.yml')) as fh:
        names_b = free_param_names(yaml.safe_load(fh)['BBCompSep'])
    samp_b = np.loadtxt(equal_weights_file(ev), ndmin=2)[:, 2:]
    SETS = [('tree', C_B, names_b, samp_b)]

    # ── profile scheme, if it ran: emcee at r = r*, profile of r ──────────
    prof = os.path.join(run, 'profile')
    res = fine = post_r = None
    if os.path.isfile(os.path.join(prof, 'conclusion.json')):
        with open(os.path.join(prof, 'conclusion.json')) as fh:
            res = json.load(fh)
        M1 = res['model_final']
        z = np.load(os.path.join(prof, f'post_{M1}_rstar', 'emcee.npz'))
        chain = z['chain']
        names_p = [str(n) for n in z['names']]
        samp_p = chain[:, chain.shape[1] // 2:, :].reshape(
            -1, chain.shape[-1])
        pz = np.load(os.path.join(prof, f'profile_{M1}.npz'))
        fine = np.linspace(pz['r'][0], pz['r'][-1], 2001)
        d = np.interp(fine, pz['r'], pz['chi2'])
        post_r = np.exp(-(d - d.min()) / 2)
        SETS.append(('profile', C_P, names_p, samp_p))

    def get(S, p):
        return S[3][:, S[2].index(p)] if p in S[2] else None

    # parameters: r, then those of the tree, then the other ones
    params = ['r_tensor'] + [n for n in names_b if n != 'r_tensor']
    for S in SETS[1:]:
        params += [n for n in S[2] if n not in params]
    n = len(params)
    rng = {}
    for p in params:
        v = np.concatenate([x for x in (get(S, p) for S in SETS)
                            if x is not None])
        lo, hi = np.percentile(v, [0.5, 99.5])
        if p == 'r_tensor':
            if post_r is not None:
                lo = min(lo, fine[post_r > 1e-3].min())
                hi = max(hi, fine[post_r > 1e-3].max())
            if r_true is not None:
                lo, hi = min(lo, r_true), max(hi, r_true)
        pad = 0.05 * (hi - lo)
        rng[p] = (lo - pad, hi + pad)

    fig, axes = plt.subplots(n, n, figsize=(1.55 * n + 1, 1.55 * n + 1),
                             squeeze=False)
    kw = dict(bins=30, plot_datapoints=False, plot_density=False,
              levels=(0.393, 0.865), smooth=1.0)
    for i, pi in enumerate(params):
        for j, pj in enumerate(params):
            ax = axes[i, j]
            if j > i:
                ax.axis('off')
                continue
            rj, ri = rng[pj], rng[pi]
            if i == j:
                for S in SETS:
                    if S[0] == 'profile' and pj == 'r_tensor':
                        ax.plot(fine, post_r / np.trapezoid(post_r, fine),
                                color=C_P, lw=1.3)
                    elif get(S, pj) is not None:
                        ax.hist(get(S, pj), bins=40, range=rj, density=True,
                                histtype='step', color=S[1], lw=1.3)
                ax.set_yticks([])
            else:
                for S in SETS:
                    xj, xi = get(S, pj), get(S, pi)
                    if xj is not None and xi is not None:
                        corner.hist2d(xj, xi, ax=ax, range=[rj, ri],
                                      color=S[1], **kw)
                if pj == 'r_tensor' and res is not None:
                    ax.axvline(res['r_star_final'], color=C_P, lw=1,
                               ls='--')
                ax.set_ylim(ri)
            if pj == 'r_tensor' and r_true is not None:
                ax.axvline(r_true, color='k', lw=1)
            ax.set_xlim(rj)
            ax.tick_params(labelsize=7)
            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(param_label(pj), fontsize=11)
                for t in ax.get_xticklabels():
                    t.set_rotation(45)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(param_label(pi), fontsize=11)
    fig.subplots_adjust(hspace=0.06, wspace=0.06, left=0.07, bottom=0.07,
                        right=0.98, top=0.95)
    rb = samp_b[:, names_b.index('r_tensor')]
    lines = [(f'tree: {M0}  —  r = {np.median(rb) * 1e3:.1f} ± '
              f'{rb.std() * 1e3:.1f} e-3', C_B)]
    if res is not None:
        lines.append((f"profile scheme: {res['model_final']}  —  r* = "
                      f"{res['r_star_final'] * 1e3:.1f} e-3, r = "
                      f"{res['r_med_pl'] * 1e3:.1f} ± "
                      f"{res['r_std_pl'] * 1e3:.1f} e-3 (other parameters: "
                      'emcee at r = r*)', C_P))
    if r_true is not None:
        lines.append((f'true r = {r_true * 1e3:.1f} e-3 (black line)', 'k'))
    lines.append(('contours: 68% and 95%'
                  + ('; dashed orange: r = r*' if res is not None else ''),
                  '#555'))
    fig.text(0.42, 0.93, title or name, fontsize=14, weight='bold')
    for k, (t, c) in enumerate(lines):
        fig.text(0.42, 0.90 - 0.025 * k, t, fontsize=10, color=c)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'corner')
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=90)
    print('written', out + '.png')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# All the figures of a root (bbsure-plot)
# ═══════════════════════════════════════════════════════════════════════════

def make_plots(root, unblind=False, kind=None, color=GREEN, name=None):
    """
    Figures of root in <root>/plots/ (from the tables of bbsure-collect):
      r_sets, r0flag (tree, and profile scheme if it ran), blind or
      unblinded; with unblind also bias_hist and r_vs_true;
      kind: only the sets of this kind (None: all / one figure per kind);
      color: colour of the tree histogram.
    name: the figures of one set instead, in <root>/plots/<name>/:
      tree_path and corner (with the true r if unblind).
    """
    root = os.path.abspath(os.path.expanduser(root))
    out = os.path.join(root, 'plots')
    if name:
        out = os.path.join(out, name)
        os.makedirs(out, exist_ok=True)
        r_true = None
        if unblind:
            rows = _table(root, 'tree', True) or []
            r_true = next((float(r['r_true']) for r in rows
                           if r['name'] == name
                           and r.get('r_true') not in (None, '')), None)
        for fig, kw in ((plot_tree_path, {}), (plot_corner,
                                               dict(r_true=r_true))):
            try:
                fig(root, out, name, **kw)
            except FileNotFoundError as err:
                # e.g. the evidence run of the final model not kept
                print(f"{fig.__name__}: skipped, file missing: "
                      f"{err.filename}")
        return
    os.makedirs(out, exist_ok=True)
    parts = ['tree'] + (['profile'] if _table(root, 'profile', unblind)
                        is not None else [])
    for part in parts:
        plot_r_sets(root, out, unblind, kind, part)
        plot_r0flag(root, out, unblind, kind, part)
        if unblind:
            plot_r_vs_true(root, out, kind, part)
    if unblind:
        plot_bias_hist(root, out, kind, color)
