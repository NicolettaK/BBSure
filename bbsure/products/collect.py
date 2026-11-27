"""
Tables of the results of all the analyses of a root (one data set or the
many sets of a validation):

    bbsure-collect --root <root> [--unblind]
or from Python:
    from bbsure.products import collect
    collect('<root>')

Reads <root>/runs/<name>/ (tree/, profile/, split/: their conclusion.json
and decision_log.json) and writes in <root>/results/:
    tree.csv     one row per data set: conclusion, model and r of the tree,
                 chi2, PTE, flags
    profile.csv  the same for the profile scheme (if it ran)
    split.csv    the frequency split (if it ran)
The kind of a set is the end of its name (set007_rnd -> rnd, set007_d9s4 ->
d9s4); its sky is the kind, or hidden for the random skies of a blind plan.

unblind (only at the end of a blind validation): the true r and sky from
<root>/truth/plan.csv are added (r_true, sky, and pull, in_1sigma, in_95),
the tables are written as *_unblinded.csv and a summary per kind is printed.
"""
import csv
import json
import os

import numpy as np

TREE_COLS = ['name', 'kind', 'sky', 'status', 'conclusion', 'model',
             'r_med', 'r_std', 'r_lo1', 'r_hi1', 'r_95', 'lnB_rfree_vs_r0',
             'chi2', 'ndata', 'pte', 'low_pte', 'undecided',
             'undecided_choices']
PROFILE_COLS = ['name', 'kind', 'sky', 'status', 'conclusion', 'model_tree',
                'model_final', 'start', 'rejected', 'r_bayes_tree',
                'sigma_bayes_tree', 'r_star_final', 'r_med_pl', 'r_lo1_pl',
                'r_hi1_pl', 'r_std_pl', 'r_lo3_pl', 'r_hi3_pl', 'r_95_pl0',
                'dchi2_r0', 'chi2_at_rstar', 'dof_rstar', 'pte_at_rstar',
                'low_pte', 'undecided', 'undecided_choices']
SPLIT_COLS = ['name', 'kind', 'sky', 'status', 'start', 'model_A',
              'extra_groups', 'run_b', 'model_B', 'conclusion_B',
              'model_differs', 'conclusion_changed']
UNBLIND_COLS = ['r_true', 'pull', 'in_1sigma', 'in_95']


def _json(fname):
    if not os.path.isfile(fname):
        return None
    with open(fname) as f:
        return json.load(f)


def choices_text(choices):
    """Undecided choices in one csv cell: 'chosen>other (lnB+-err); ...'."""
    return '; '.join(f"{c['chosen']}>{c['other']} ({c['lnB']:.2f}+-"
                     f"{c['lnB_err']:.2f})" for c in choices or [])


def _flags(c):
    return dict(undecided=int(bool(c.get('undecided'))),
                low_pte=int(bool(c.get('low_pte'))),
                undecided_choices=choices_text(c.get('undecided_choices')))


def _tree_row(d, row):
    c = _json(os.path.join(d, 'tree', 'conclusion.json'))
    if c is None:
        return dict(row, status='missing')
    row = dict(row, status='done')
    row.update({k: c[k] for k in TREE_COLS if k in c and k != 'name'})
    row.update(_flags(c))
    # sigma of r: from the evidence fit of the final model in the log
    log = _json(os.path.join(d, 'tree', 'decision_log.json')) or []
    fits = [e for e in log if e.get('node') == 'fit'
            and e.get('model') == c['model'] and 'r_std' in e]
    if fits:
        row['r_std'] = fits[-1]['r_std']
    return row


def _profile_row(d, row, ndata):
    c = _json(os.path.join(d, 'profile', 'conclusion.json'))
    if c is None:
        return dict(row, status='missing')
    row = dict(row, status='done')
    row.update({k: c[k] for k in PROFILE_COLS if k in c and k != 'name'})
    row.update(_flags(c))
    row['rejected'] = '+'.join(c.get('rejected', []))
    # degrees of freedom at r*: data points - free parameters (r excluded)
    if ndata and c.get('best_fit_at_rstar'):
        row['dof_rstar'] = int(ndata) - (len(c['best_fit_at_rstar']) - 1)
    return row


def _split_row(d, row):
    c = _json(os.path.join(d, 'split', 'conclusion.json'))
    if c is None:
        return dict(row, status='missing')
    row = dict(row, status='done')
    row.update({k: c[k] for k in SPLIT_COLS if k in c and k != 'name'})
    row['extra_groups'] = '+'.join(c.get('extra_groups', []))
    return row


def _unblind(rows, truth, med, std, lo1, hi1, r95):
    """True r and sky, pull and coverage, in place."""
    for r in rows:
        t = truth.get(r['name'])
        if t is None:
            continue
        rt = t['r']
        r.update(r_true=rt, sky=t['pysm'])
        if r['status'] != 'done':
            continue
        if r.get(std) and r.get(med) is not None:
            r['pull'] = (r[med] - rt) / r[std]
        if r.get(lo1) is not None and r.get(hi1) is not None:
            r['in_1sigma'] = int(r[lo1] <= rt <= r[hi1])
        if r.get(r95) is not None:
            r['in_95'] = int(rt <= r[r95])


def _summary(rows, label):
    done = [r for r in rows if r['status'] == 'done']
    for kind in sorted({r['kind'] for r in done}):
        sel = [r for r in done if r['kind'] == kind]
        pulls = np.array([r['pull'] for r in sel if r.get('pull') is not None])
        r0 = [r for r in sel if r.get('r_true') == 0.]
        false_det = [r for r in r0 if r.get('conclusion') == 'r_detection']
        print(f"  {label} {kind}: {len(sel)} sets"
              + (f", pull mean {pulls.mean():+.2f} std {pulls.std():.2f}"
                 if len(pulls) else '')
              + f", false detections at r = 0: {len(false_det)}/{len(r0)}")


def _write(rows, cols, fname):
    with open(fname, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore',
                           lineterminator='\n')
        w.writeheader()
        w.writerows({k: ('' if v is None else v) for k, v in r.items()}
                    for r in rows)
    print('written', fname)


def collect(root, unblind=False):
    """Writes the tables of root (see above); returns {table: path}."""
    root = os.path.abspath(os.path.expanduser(root))
    runs = os.path.join(root, 'runs')
    if not os.path.isdir(runs):
        raise FileNotFoundError(f"{runs}: no analyses")
    names = sorted(n for n in os.listdir(runs)
                   if os.path.isdir(os.path.join(runs, n)))
    # the plan: blind in truth/ (read only with unblind), visible in plan/
    truth = {}
    plan = os.path.join(root, 'truth', 'plan.csv')
    open_plan = os.path.join(root, 'plan', 'plan.csv')
    if unblind:
        f_plan = plan if os.path.isfile(plan) else open_plan
        if not os.path.isfile(f_plan):
            raise FileNotFoundError(f"{plan}: nothing to unblind")
        with open(f_plan) as f:
            truth = {r['name']: dict(r=float(r['r']), pysm=r['pysm'])
                     for r in csv.DictReader(f)}
    blind_rnd = os.path.isfile(plan)

    tree, prof, split = [], [], []
    for n in names:
        d = os.path.join(runs, n)
        kind = n.rsplit('_', 1)[1] if '_' in n else ''
        base = dict(name=n, kind=kind,
                    sky='hidden' if kind == 'rnd' and blind_rnd else kind)
        t = _tree_row(d, base)
        tree.append(t)
        if os.path.isdir(os.path.join(d, 'profile')):
            prof.append(_profile_row(d, base, t.get('ndata')))
        if os.path.isdir(os.path.join(d, 'split')):
            split.append(_split_row(d, base))

    done = [r for r in tree if r['status'] == 'done']
    print(f"{len(done)}/{len(tree)} trees concluded: "
          f"{sum(r['conclusion'] == 'r_detection' for r in done)} r "
          f"detections, {sum(r['conclusion'] == 'upper_limit' for r in done)}"
          " upper limits")
    if prof:
        print(f"{sum(r['status'] == 'done' for r in prof)}/{len(prof)} "
              "profile schemes concluded")

    tcols, pcols, scols = TREE_COLS, PROFILE_COLS, SPLIT_COLS
    if unblind:
        _unblind(tree, truth, 'r_med', 'r_std', 'r_lo1', 'r_hi1', 'r_95')
        _unblind(prof, truth, 'r_med_pl', 'r_std_pl', 'r_lo1_pl',
                 'r_hi1_pl', 'r_95_pl0')
        _unblind(split, truth, '', '', '', '', '')
        tcols, pcols = TREE_COLS + UNBLIND_COLS, PROFILE_COLS + UNBLIND_COLS
        scols = SPLIT_COLS + ['r_true']
        _summary(tree, 'tree')
        if prof:
            _summary(prof, 'profile')

    out = os.path.join(root, 'results')
    os.makedirs(out, exist_ok=True)
    sfx = '_unblinded' if unblind else ''
    written = {}
    for key, rows, cols in (('tree', tree, tcols), ('profile', prof, pcols),
                            ('split', split, scols)):
        if rows:
            written[key] = os.path.join(out, f'{key}{sfx}.csv')
            _write(rows, cols, written[key])
    return written
