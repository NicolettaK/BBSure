"""
Summary page of the analyses of a root (one data set or the many sets of a
validation), built only from what is in the root:

    bbsure-page --config run.yml [--unblind] [--title "..."]
                [--notes notes.html]
or from Python:
    from bbsure.products import make_page
    make_page('<root>')

Writes <root>/page/: index.html, figures/ and sets/<name>/ (a folder that
can go as it is on a web server). Sections:
  - header: title, date, number of sets and kinds, blind or unblinded, the
    versions of the code that made the results;
  - setup: the parameters of the simulations (<root>/sims/sims_config.yml)
    and of the plan (r and skies hidden if blind);
  - the decision tree (image of docs/flowcharts/tree_steps.html);
  - priors of the model (the BBPower model of the section tree of the
    run config: base parameters and moment spectra, with the groups each
    needs);
  - summary per kind of set, tree and profile scheme (if it ran):
    detections, upper limits, low PTE, undecided choices, r = 0 flags,
    frequency split flags (if it ran); when unblinded also mean bias,
    coverage and false detections at r = 0;
  - notes (--notes: an html fragment, e.g. the conclusions of the run);
  - the figures of bbsure-plot (made here);
  - the table of all the sets, with filters and flags (split LF / HF, at
    the end of the flags of the final model: that half of the frequency
    split keeps a moment that is not in the final model; B≠A: analysis B
    changes the conclusion); clicking a row shows the results
    (also of the frequency split), the path of the set through the tree
    and its corner plot (if the posterior samples are there).
The tables of bbsure-collect are made here if missing.
"""
import html
import json
import os
import shutil
import time

import numpy as np

from .collect import collect
from .figures import (GRADE_COL, GRADE_RANK, make_plots, r0_comparisons,
                      set_r0_flag, _table)
from ..models import MOMENT_GROUPS, model_from_label
from ..version import version_text



def _f(r, k):
    v = r.get(k) if r else None
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _num(x, fmt='.4f'):
    return '—' if x != x else format(x, fmt)


def _e(s):
    return html.escape(str(s))


def ae(med, lo, hi, fmt=lambda x: f'{x:.4f}'):
    """median with the errors up to hi (+, above) and down to lo (−,
    below), in html."""
    return (f'{fmt(med)}<span class="ae"><sup>+{fmt(hi - med)}</sup>'
            f'<sub>−{fmt(med - lo)}</sub></span>')


# labels in TeX, rendered as MathML by KaTeX in the page (as in the old
# page): order (beta, T) of a moment map -> symbol
TERM = {'00': 'A', '10': r'\beta', '20': r'\beta^2', '01': 'T'}


def spec_tex(pref, spec):
    """w10w10 of d -> \beta_d\times\beta_d (ds: first map dust, second
    synchrotron)."""
    a, b = spec[1:3], spec[4:6]
    ca, cb = ('d', 's') if pref == 'ds' else (pref, pref)
    return f"{TERM.get(a, a)}_{ca}\\times {TERM.get(b, b)}_{cb}"


def model_tex(lab):
    """Moment spectra of a model label in TeX ('' = no moments), with
    r = 0 if r is fixed."""
    from ..models import model_from_label
    try:
        M = model_from_label(lab)
    except (ValueError, TypeError):
        return None
    out = []
    for g in sorted(M.moments):
        G = MOMENT_GROUPS[g]
        out += [spec_tex(G['pref'], x) for x in G['spectra']]
    t = ',\; '.join(out)
    if not M.r_free:
        t = (t + ',\; ' if t else r'\text{no moments},\; ') + 'r = 0'
    return t


def param_tex(n):
    """BBPower parameter name -> TeX."""
    fixed = {'r_tensor': 'r', 'beta_d': r'\beta_d', 'beta_s': r'\beta_s',
             'temp_d': 'T_d', 'epsilon_ds': r'\varepsilon_{ds}',
             'A_lens': r'A_{\rm lens}'}
    if n in fixed:
        return fixed[n]
    m = n.split('_')
    if len(m) == 3 and m[2] == 'bb' and m[0] in ('amp', 'alpha'):
        return ('A' if m[0] == 'amp' else r'\alpha') + f'_{m[1]}^{{BB}}'
    if len(m) == 3 and m[0] in ('A', 'alpha') and m[2].startswith('w'):
        return (('A' if m[0] == 'A' else r'\alpha') + r'\,['
                + spec_tex(m[1], m[2]) + ']')
    return n.replace('_', r'\_')


def _tx(tex):
    """A TeX formula, rendered by the script of the page."""
    return f'<span class="tx" data-t="{_e(tex)}"></span>'


def _m(label):
    """A model label (M_d11+s11_r) as its moment spectra."""
    if not label:
        return '—'
    t = model_tex(label)
    if t is None:
        return _e(label)
    return _tx(t) if t else 'no moments'


def _t(text):
    """Text with model labels: each label as its moment spectra."""
    import re
    from .figures import LABEL
    out, k = [], 0
    for mt in LABEL.finditer(str(text)):
        out += [_e(text[k:mt.start()]), _m(mt.group(0))]
        k = mt.end()
    return ''.join(out + [_e(str(text)[k:])])


# ── priors ────────────────────────────────────────────────────────────────

def _prior_text(entry):
    """[label, prior, values] of the BBPower config -> text."""
    kind, v = str(entry[1]).lower(), entry[2]
    if kind == 'fixed':
        return f'fixed {v[0]:g}'
    if kind == 'tophat':
        return f'flat [{v[0]:g}, {v[-1]:g}]'
    if kind == 'gaussian':
        return f'Gaussian {v[0]:g} ± {v[1]:g}'
    return f'{entry[1]} {v}'


def prior_tables(config):
    """Two html tables: base parameters, moment spectra (amplitude prior
    and the groups each needs), from the BBPower model of the tree (run
    config, or tree config); None if there is none."""
    from ..config import iter_param_entries
    from ..paths import load_yaml
    from ..pipeline import load_config
    try:
        tc = load_config(config)
        base = load_yaml(tc['paths']['base_config'])
    except KeyError:                    # no section tree / no base_config
        return None
    entries = iter_param_entries(base['BBCompSep'])
    # moment amplitude -> (group, groups it needs)
    amp = {f"A_{G['pref']}_{s}": (g, G['requires'])
           for g, G in MOMENT_GROUPS.items() for s in G['spectra']}
    rows_b, rows_m = [], []
    for name, e in entries.items():
        if name.startswith('alpha_') and '_w' in name:
            continue                    # slopes of the moments: with A
        if name in amp:
            g, req = amp[name]
            slope = entries.get('alpha_' + name[2:])
            rows_m.append(
                f"<tr><td>{_e(g)}</td><td>{_tx(param_tex(name))}</td>"
                f"<td>{_e(_prior_text(e))}</td><td>"
                f"{_e(_prior_text(slope)) if slope else ''}</td>"
                f"<td>{_e(', '.join(req) or '—')}</td></tr>")
        elif str(e[1]).lower() != 'fixed' or not name.startswith(
                ('nu0', 'l0')):
            rows_b.append(f"<tr><td>{_tx(param_tex(name))}</td>"
                          f"<td><code>{_e(name)}</code></td>"
                          f"<td>{_e(_prior_text(e))}</td></tr>")
    tb = ('<div class="scroll"><table><thead><tr><th>parameter</th>'
          '<th>name</th><th>prior</th></tr></thead><tbody>'
          + ''.join(rows_b) + '</tbody></table></div>')
    tm = ('<div class="scroll"><table><thead><tr><th>group</th>'
          '<th>amplitude</th><th>prior</th><th>slope prior</th>'
          '<th>needs</th></tr></thead><tbody>' + ''.join(rows_m)
          + '</tbody></table></div>')
    return tb, tm


# ── summary ───────────────────────────────────────────────────────────────

def _summary_rows(rows, unblind, med, std, lo1, hi1, r95, split=None):
    """One row per kind (and all): counts, and the unblinded metrics.
    split: (labels, {set name: labels of its split flags}) of the frequency
    split (None: no frequency split ran, no columns), one column per label."""
    kinds = sorted({r['kind'] for r in rows})
    groups = [(k, [r for r in rows if r['kind'] == k]) for k in kinds]
    if len(kinds) > 1:
        groups.append(('all', rows))
    out = []
    for k, sel in groups:
        n = len(sel)
        det = sum(r['conclusion'] == 'r_detection' for r in sel)
        # low PTE: flagged by the tree / profile scheme (PTE of the final
        # model < pte_flag of the tree config)
        low = sum(str(r.get('low_pte')) == '1' for r in sel)
        und = sum(str(r.get('undecided')) == '1' for r in sel)
        cells = [k, n, det, n - det, low, und]
        if split is not None:
            labels, flagged = split
            cells += [sum(lab in flagged.get(r['name'], ()) for r in sel)
                      for lab in labels]
        if unblind:
            rt = np.array([_f(r, 'r_true') for r in sel])
            m = np.array([_f(r, med) for r in sel])
            s = np.array([_f(r, std) for r in sel])
            lo = np.array([_f(r, lo1) for r in sel])
            hi = np.array([_f(r, hi1) for r in sel])
            u = np.array([_f(r, r95) for r in sel])
            isd = np.array([r['conclusion'] == 'r_detection' for r in sel])
            pull = (m - rt) / s
            ok = np.isfinite(pull)
            err = (pull[ok].std(ddof=1) / np.sqrt(ok.sum())
                   if ok.sum() > 1 else float('nan'))
            cov1 = np.sum(isd & (rt >= lo) & (rt <= hi))
            cov95 = np.sum(~isd & (rt <= u))
            r0 = rt == 0
            cells += [f"{np.nanmean(pull):+.2f} ± {err:.2f}",
                      f"{cov1}/{isd.sum()}", f"{cov95}/{(~isd).sum()}",
                      f"{np.sum(r0 & isd)}/{r0.sum()}"]
        out.append(cells)
    return out


def _summary_table(rows, unblind, part, split=None):
    from .figures import R_COLS
    c = R_COLS[part]
    head = ['kind', 'sets', 'detections', 'upper limits',
            'low PTE', 'undecided']
    if split is not None:
        head += [f'split {lab}' for lab in split[0]]
    if unblind:
        head += ['bias (r−r<sub>true</sub>)/σ', 'true r in 68% (det.)',
                 'true r < r<sub>95</sub> (UL)', 'false det. at r = 0']
    body = _summary_rows(rows, unblind, c['med'], c['std'], c['lo1'],
                         c['hi1'], c['r95'], split)
    return ('<div class="scroll"><table class="sum"><thead><tr>'
            + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(
                f'<td class="{"n" if i else ""}">{_e(x)}</td>'
                for i, x in enumerate(r)) + '</tr>' for r in body)
            + '</tbody></table></div>')


# ── the page ──────────────────────────────────────────────────────────────

# fonts of the page (Google Fonts) and KaTeX (formulas, written as MathML:
# no KaTeX stylesheet needed), from the web
FONTS = ('<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/'
         'katex.min.js"></script>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
         'family=IBM+Plex+Sans+Condensed:wght@400;500;600&family=IBM+Plex+'
         'Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,600&'
         'display=swap">')

CSS = """
:root { --bg:#f6f7f8; --surface:#fff; --fg:#1d2329; --muted:#5d6873;
  --line:#d9dee3; --accent:#1f6f78; --accent-soft:#e2f0f1; --warn:#9a6a00;
  --warn-soft:#fbf0d4; --bad:#b3261e; --bad-soft:#fbe3e1;
  --display: "Fraunces", Georgia, serif;
  --body: "IBM Plex Sans Condensed", "Arial Narrow", system-ui, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace; }
@media (prefers-color-scheme: dark) { :root { --bg:#12161a; --surface:#1a2026;
  --fg:#e3e8ec; --muted:#9aa6b1; --line:#2c353d; --accent:#6cc3cb;
  --accent-soft:#173238; --warn:#e3b54a; --warn-soft:#3a2f12; --bad:#f08a80;
  --bad-soft:#3d1d1b; color-scheme: dark } }
body { background:var(--bg); color:var(--fg); font-family:var(--body);
  font-size:15px; line-height:1.45; margin:0 }
.wrap { max-width:1320px; margin:0 auto; padding:28px 16px 48px;
  display:grid; gap:28px }
.wrap > * { min-width:0 }
h1 { font-family:var(--display); font-weight:600; font-size:2rem;
  margin:0 }
h2.title { font-family:var(--display); font-weight:600; font-size:1.5rem;
  text-transform:none; letter-spacing:0; color:var(--fg); margin:12px 0 -12px;
  padding-top:12px; border-top:1px solid var(--line) }
h2 { font-size:.8rem; text-transform:uppercase; letter-spacing:.08em;
  color:var(--muted); margin:0 0 10px }
.lede { color:var(--muted); margin:8px 0 0 }
.n { text-align:right; font-family:var(--mono);
  font-variant-numeric:tabular-nums }
.scroll { overflow-x:auto; background:var(--surface);
  border:1px solid var(--line); border-radius:8px }
table { border-collapse:collapse; width:100% ; font-size:.9rem }
th, td { padding:6px 10px; border-bottom:1px solid var(--line);
  text-align:left; white-space:nowrap }
thead th { color:var(--muted); font-size:.8rem; font-weight:600;
  letter-spacing:.04em; position:sticky; top:0; background:var(--surface) }
table.sum th, table.sum td { text-align:center; vertical-align:middle }
table.sum th:first-child, table.sum td:first-child { text-align:left }
.stack { display:grid; gap:20px }
.grid2 { display:grid; gap:20px;
  grid-template-columns:repeat(auto-fit, minmax(min(100%, 520px), 1fr)) }
.figs { display:grid; gap:16px;
  grid-template-columns:repeat(auto-fill, minmax(min(100%, 420px), 1fr)) }
.figs figure.wide { grid-column:1 / -1 }
.figs figure.small img { aspect-ratio:7 / 5.2; object-fit:contain }
.figs figure { margin:0; background:var(--surface);
  border:1px solid var(--line); border-radius:8px; padding:8px }
.figs img, .detail img { width:100%; height:auto; display:block }
.figs figcaption { color:var(--muted); font-size:.8rem; margin-top:4px }
.filters { display:flex; flex-wrap:wrap; gap:12px; align-items:center;
  margin-bottom:10px }
.filters select, .filters input { font:inherit; padding:3px 6px }
#sets tbody tr.row { cursor:pointer }
#sets tbody tr.row:hover td { background:var(--accent-soft) }
td.low { background:var(--warn-soft) } td.bad { background:var(--bad-soft) }
td.id.bad { color:var(--bad); font-weight:700 }
thead tr.grp th { text-transform:none; letter-spacing:0; color:var(--fg);
  font-size:.85rem; border-bottom:2px solid var(--accent) }
#sets thead th[data-k] { cursor:pointer; user-select:none }
#sets thead th[data-k]:hover { color:var(--accent) }
.ul { color:var(--muted) }
.ae { display:inline-flex; flex-direction:column; vertical-align:middle;
  font-size:.72em; line-height:1.05; margin-left:2px; text-align:left;
  color:var(--muted) }
.ae sup, .ae sub { font-size:1em; vertical-align:baseline; position:static }
.wrong { color:var(--bad); font-weight:700; background:var(--bad-soft);
  padding:1px 5px; border-radius:4px }
.p1 { color:var(--warn); font-weight:600 }
math { font-size:1.08em }
details.fig { margin:8px 0 } details.fig summary { cursor:pointer;
  color:var(--accent) } details.fig img { width:100%; height:auto }
.flag { display:inline-block; padding:0 6px; border-radius:9px;
  font-size:.78rem; margin-right:3px; border:1px solid var(--line) }
/* same colours as the badges of the tree path (figures.FLAG_COLORS) */
.flag.pte { background:#7b4fd6; border-color:#5a34a8; color:#fff }
.flag.und { background:#f2c94c; border-color:#b8901a; color:#1b1b1b }
.flag.split { background:#1f8a70; border-color:#146b56; color:#fff }
.flag.split.chg { background:#b3261e; border-color:#7f1a15 }
tr.detail td { white-space:normal; background:var(--bg) }
.detail .imgs { display:grid; gap:12px; grid-template-columns:1fr }
.detail figure { margin:0 } .detail figcaption { color:var(--muted);
  font-size:.8rem }
.dl { display:grid; grid-template-columns:minmax(140px, 200px) 1fr;
  gap:6px 16px; margin:0 0 12px }
.dl dt { color:var(--muted); font-size:.82rem;
  letter-spacing:.04em } .dl dd { margin:0 }
.notes { background:var(--surface); border:1px solid var(--line);
  border-radius:8px; padding:12px 16px }
code { font-family:var(--mono); font-size:.85em }
"""

JS = """
const $ = id => document.getElementById(id);
// TeX of the labels -> MathML (KaTeX), as in the old page
function tx(root) {
  for (const el of root.querySelectorAll('.tx[data-t]')) {
    try { el.innerHTML = katex.renderToString(el.dataset.t,
            {output: 'mathml', throwOnError: false}); }
    catch (e) { el.textContent = el.dataset.t; }
    el.removeAttribute('data-t');
  }
}
// bias: yellow if |bias| > 3
const pv = p => p == null || isNaN(p) ? '–' : `<span class="${Math.abs(p) > 3
  ? 'p1' : ''}">${p > 0 ? '+' : ''}${p.toFixed(2)}</span>`;
const fx = (x, k = 1) => x == null || isNaN(x) ? '–' : x.toFixed(k);
const sg = (x, k = 2) => x == null || isNaN(x) ? '–' :
  (x >= 0 ? '+' : '') + x.toFixed(k);
function badges(r, pre) {
  let b = (r[pre + 'f'] || []).map(f => f === 'pte' ?
    '<span class="flag pte">PTE</span>' : '<span class="flag und">≈</span>');
  if (pre === 't' && r.r0) b.push(`<span class="flag" style="background:` +
    `${GCOL[r.r0]};color:#fff">r=0 ${r.r0}</span>`);
  // frequency split: at the end of the flags of the final model (profile
  // scheme if it ran), one flag per half (LF, HF) that keeps a moment not
  // in the final model; B≠A: analysis B changes the conclusion
  if (r.sp && pre === (PROF ? 'p' : 't')) {
    for (const [lab, g] of r.sp.w)
      b.push(`<span class="flag split" title="frequency split ${lab}: ` +
             `${g.join(', ')} not in the final model">split ${lab}</span>`);
    if (r.sp.chg)
      b.push(`<span class="flag split chg" title="analysis B: ${r.sp.b}, ` +
             `${r.sp.cb}">B≠A</span>`);
  }
  return b.join('');
}
function flags(r) {
  return [...(r.tf || []), ...(r.pf || []), r.r0 ? 'r0' + r.r0 : '',
          r.tw || r.pw ? 'wrong' : '', r.tl || r.pl ? 'low' : '',
          ...(r.sp ? r.sp.w.map(([lab]) => 'split' + lab) : []),
          r.sp && r.sp.chg ? 'splitchg' : ''];
}
const cols = [['s', 'set'],
  ...(UNBLIND ? [['sky', 'sky'], ['rt', 'true r', 1]] : []),
  ['tm', 'model'], ['tc', 'conclusion'], ['trs', 'r(median)', 1],
  ['tb', 'r<sup>*</sup>(best fit)', 1], ['tz', 'r/σ', 1],
  ...(UNBLIND ? [['tp', 'bias', 1]] : []), ['tpte', 'PTE', 1],
  ['tf', 'flags'],
  ...(PROF ? [['pm', 'model'], ['pc', 'conclusion'],
    ['prs', 'r(median)', 1], ['pb', 'r<sup>*</sup>(best fit)', 1],
    ['pz', 'r/σ', 1],
    ...(UNBLIND ? [['pp', 'bias', 1]] : []), ['pf', 'flags']] : [])];
const nfirst = UNBLIND ? 3 : 1;
const ntree = UNBLIND ? 8 : 7, nprof = ntree - 1;
let sortK = 's', sortD = 1;
function render() {
  const k = $('fkind').value, f = $('fflag').value;
  const q = $('fname').value.toLowerCase();
  let v = D.filter(r => (!k || r.k === k) && (!f || flags(r).includes(f)) &&
                        (!q || r.s.toLowerCase().includes(q)));
  const key = r => { const x = r[sortK];
    return Array.isArray(x) ? x.length : x ?? -Infinity; };
  v.sort((a, b) => { const x = key(a), y = key(b);
    return (x > y ? 1 : x < y ? -1 : 0) * sortD; });
  $('count').textContent = `${v.length} of ${D.length} sets`;
  const cell = (r, pre) => {
    const c = r[pre + 'w'] ? ' bad' : r[pre + 'l'] ? ' low' : '';
    if (r[pre + 'c'] === 'not concluded')
      return `<td colspan="${pre === 't' ? ntree : nprof}" class="ul">` +
             `${r[pre + 'm']} not concluded</td>`;
    return `<td>${r[pre + 'm']}</td><td class="${c}">${r[pre + 'c']}</td>` +
      `<td class="n${c}">${r[pre + 'r']}</td><td class="n">` +
      `${fx(r[pre + 'b'])}</td><td class="n">${fx(r[pre + 'z'], 2)}</td>` +
      (UNBLIND ? `<td class="n">${pv(r[pre + 'p'])}</td>` : '') +
      (pre === 't' ? `<td class="n">${fx(r.tpte, 3)}</td>` : '') +
      `<td>${badges(r, pre)}</td>`;
  };
  $('sets').innerHTML =
    `<thead><tr class="grp"><th colspan="${nfirst}"></th>` +
    `<th colspan="${ntree}">tree (Bayesian)</th>` +
    (PROF ? `<th colspan="${nprof}">profile scheme</th>` : '') +
    `</tr><tr>${cols.map(([c, l, n]) => `<th data-k="${c}" class="` +
    `${n ? 'n' : ''}">${l}` +
    `${sortK === c ? (sortD > 0 ? ' ▲' : ' ▼') : ''}` +
    `</th>`).join('')}</tr></thead><tbody>` + v.map(r => {
      const w = r.tw || r.pw ? ' bad' : r.tl || r.pl ? ' low' : '';
      return `<tr class="row" data-s="${r.s}"><td class="id${w}">` +
        `${r.s.replace(/^set/, '')}` +
        '</td>' + (UNBLIND ? `<td>${r.sky}</td><td class="n">` +
        `${fx(r.rt)}</td>` : '') + cell(r, 't') +
        (PROF ? cell(r, 'p') : '') + '</tr>'; }).join('') + '</tbody>';
  tx($('sets'));
}
$('sets').addEventListener('click', e => {
  const th = e.target.closest('th[data-k]');
  if (th) { const c = th.dataset.k; sortD = sortK === c ? -sortD : 1;
            sortK = c; render(); return; }
  const tr = e.target.closest('tr.row'); if (!tr) return;
  const nx = tr.nextElementSibling;
  if (nx && nx.classList.contains('detail')) { nx.remove(); return; }
  const r = D.find(x => x.s === tr.dataset.s);
  const d = document.createElement('tr'); d.className = 'detail';
  d.innerHTML = `<td colspan="${cols.length}">${r.detail}</td>`;
  tr.after(d); tx(d);
  for (const det of d.querySelectorAll('details.fig'))
    det.addEventListener('toggle', () => {
      for (const img of det.querySelectorAll('img[data-src]')) {
        img.src = img.dataset.src; img.removeAttribute('data-src'); } });
});
for (const id of ['fkind', 'fflag', 'fname'])
  $(id).addEventListener('input', render);
render(); tx(document.body);
"""


def _conclusion(root, name, part):
    f = os.path.join(root, 'runs', name, part, 'conclusion.json')
    if not os.path.isfile(f):
        return None
    with open(f) as fh:
        return json.load(fh)


def _choices(c):
    return [f"{_m(x['chosen'])} chosen over {_m(x['other'])}: ln B = "
            f"{x['lnB']:.2f} ± {x['lnB_err']:.2f}"
            for x in (c or {}).get('undecided_choices') or []]


def split_results(root, name):
    """Frequency split of a set: its conclusion.json plus the result of
    each half ('splits': {name: conclusion}), or None if it did not run."""
    c = _conclusion(root, name, 'split')
    if c is None:
        return None
    d = os.path.join(root, 'runs', name, 'split')
    c = dict(c, splits={})
    for s in sorted(os.listdir(d)):
        f = os.path.join(d, s, 'conclusion.json')
        if s != 'B' and os.path.isfile(f):
            with open(f) as fh:
                c['splits'][s] = json.load(fh)
    return c


# label of the flag of each half of the frequency split
SPLIT_LABELS = {'LFMF': 'LF', 'MFUHF': 'HF'}


def split_label(name):
    return SPLIT_LABELS.get(name, name)


def split_flag(cs):
    """Flags of the frequency split: None, or {'w': [(label, groups)] for
    each half (LF, HF) whose model has moments that are not in the final
    model, 'g': all those groups, 'b': model of analysis B, 'cb': its
    conclusion, 'chg': B changes the conclusion}."""
    if not cs or not cs.get('extra_groups'):
        return None
    final = model_from_label(cs['model_A']).moments
    w = [(split_label(s), sorted(model_from_label(x['model']).moments
                                 - final))
         for s, x in cs['splits'].items()]
    return dict(w=[x for x in w if x[1]], g=list(cs['extra_groups']),
                b=cs.get('model_B'), cb=cs.get('conclusion_B'),
                chg=bool(cs.get('conclusion_changed')))


def _set_detail(root, name, t, p):
    """Html of the detail of a set: results of the tree and of the profile
    scheme, and where each flag comes from."""
    ct = _conclusion(root, name, 'tree')
    cp = _conclusion(root, name, 'profile')
    dl = []

    def item(k, v):
        dl.append(f'<dt>{k}</dt><dd>{v}</dd>')
    if ct:
        r = ("r = " + ae(ct['r_med'], ct['r_lo1'], ct['r_hi1']) + " (68%)"
             if ct['conclusion'] == 'r_detection'
             else f"r < {ct.get('r_95', float('nan')):.4f} (95%)")
        item('tree', f"{_e(ct['conclusion'])}, {_m(ct['model'])}; {r}; "
             f"χ² = {ct.get('chi2', float('nan')):.1f} with "
             f"{ct.get('ndata', '?')} data points, PTE = "
             f"{ct.get('pte', float('nan')):.3g}")
    if cp:
        item('profile scheme', f"{_e(cp['conclusion'])}, "
             f"{_m(cp['model_final'])}; r<sup>*</sup> = "
             f"{cp['r_star_final']:.4f}, r = "
             + ae(cp['r_med_pl'], cp['r_lo1_pl'], cp['r_hi1_pl'])
             + f" (68%), r95 = {cp['r_95_pl0']:.4f}; PTE at "
             f"r<sup>*</sup> = {cp.get('pte_at_rstar', float('nan')):.3g}"
             + ('; candidates rejected: '
                + ', '.join(_m(x) for x in cp['rejected'])
                if cp.get('rejected') else ''))
        if cp.get('model_tree') and cp['model_tree'] != cp['model_final']:
            item('model of the tree', _m(cp['model_tree']))
    # PTE flag: set by the tree / profile scheme (pte_flag of the config)
    ptes = []
    if ct and ct.get('pte') is not None:
        ptes.append(f"tree, final model: {ct['pte']:.3g}"
                    + (' (low)' if ct.get('low_pte') else ''))
    if cp and cp.get('pte_at_rstar') is not None:
        ptes.append(f"profile scheme, final model at r<sup>*</sup>: "
                    f"{cp['pte_at_rstar']:.3g}"
                    + (' (low)' if cp.get('low_pte') else ''))
    if ptes:
        item('PTE flag (PTE &lt; pte_flag of the tree config)',
             '; '.join(ptes))
    # undecided choices
    und = ([f'tree: {x}' for x in _choices(ct)]
           + [f'profile scheme: {x}' for x in _choices(cp)])
    item('≈ undecided', '<br>'.join(und) if und else
         'none (every choice with |ln B − threshold| ≥ max(1, 2σ))')
    # frequency split
    cs = split_results(root, name)
    if cs:
        flagged = dict((split_flag(cs) or {}).get('w', []))
        lines = [f"{_e(s)} ({_e(', '.join(x.get('bands', [])))}): "
                 f"{_m(x['model'])}, r = {x.get('r_med', float('nan')):.4f}"
                 + (f" ← flag split {split_label(s)}"
                    if split_label(s) in flagged else '')
                 for s, x in cs['splits'].items()]
        lines.append(f"starting model: {_m(cs['start'])}; not in the final "
                     f"model ({_m(cs['model_A'])}): "
                     + (', '.join(_e(g) for g in cs['extra_groups'])
                        + ' ← flag' if cs.get('extra_groups') else 'nothing'))
        if cs.get('model_B'):
            lines.append(f"analysis B: {_e(cs['conclusion_B'])}, "
                         f"{_m(cs['model_B'])}"
                         + (' (model differs from A)'
                            if cs.get('model_differs') else '')
                         + (' (conclusion changed)'
                            if cs.get('conclusion_changed') else ''))
        elif cs.get('extra_groups'):
            lines.append('analysis B not run')
        lines += [f"≈ undecided: {_m(x['chosen'])} chosen over "
                  f"{_m(x['other'])} ({_e(x.get('kind', ''))}): ln B = "
                  f"{x['lnB']:.2f} ± {x['lnB_err']:.2f}"
                  for x in cs.get('undecided') or []]
        item('frequency split', '<br>'.join(lines))
    # r = 0 flag
    try:
        comp = r0_comparisons(os.path.join(root, 'runs', name, 'tree'))
    except FileNotFoundError:
        comp = []
    if comp:
        best = max(comp, key=lambda x: GRADE_RANK[x['grade']])
        lines = []
        for x in comp:
            err = (f" ± {x['lnB_err']:.2f}" if x.get('lnB_err') is not None
                   else '')
            mark = ' ← flag' if x is best and x['grade'] else ''
            lines.append(f"{_t(x['what'])}: ln B = {x['lnB']:.2f}{err} → "
                         f"{x['grade'] or 'r = 0 disfavoured'}{mark}")
        item('r = 0 flag', '<br>'.join(lines) + '<br><span class="lede">'
             'ln B &gt; 0: r = 0 preferred; ✓✓/✗✗ if '
             '|ln B| ≥ max(1, 2σ), '
             'else ✓/✗; the flag is the highest</span>')
    return f'<dl class="dl">{"".join(dl)}</dl>' if dl else ''


def _params_table(ct, cp):
    """Best fit of the tree, best fit and posterior of the profile scheme
    at r*, parameter by parameter."""
    bt = (ct or {}).get('best_fit') or {}
    bp = (cp or {}).get('best_fit_at_rstar') or {}
    post = (cp or {}).get('params_at_rstar') or {}
    names = list(bt) + [n for n in list(bp) + list(post) if n not in bt]
    if not names:
        return ''

    def v(x):
        if x is None:
            return '–'
        a = abs(x)
        return (f'{x:.1f}' if a >= 100 else f'{x:.3f}' if a >= 1
                else f'{x:.3g}' if a >= 1e-3 else f'{x:.2e}')
    rows = []
    for n in dict.fromkeys(names):
        q = post.get(n)
        ps = ae(q['med'], q['lo1'], q['hi1'], v) if q else '–'
        rows.append(f'<tr><td>{_tx(param_tex(n))}</td><td class="n">'
                    f'{v(bt.get(n))}</td><td class="n">{v(bp.get(n))}</td>'
                    f'<td class="n">{ps}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>parameter</th>'
            '<th class="n">tree: best fit</th><th class="n">profile: best '
            'fit at r<sup>*</sup></th><th class="n">profile: posterior at '
            'r<sup>*</sup>, median '
            '±68%</th></tr></thead><tbody>' + ''.join(rows)
            + '</tbody></table></div>')


def _set_data(root, tree, prof, unblind, page_sets):
    """One dict per set for the table of all the sets (rendered by the
    script of the page): the columns of the tree and of the profile
    scheme, the flags, and the html of the detail."""
    pmap = {r['name']: r for r in (prof or [])}
    data = []
    for t in sorted(tree, key=lambda r: r['name']):
        n = t['name']
        p = pmap.get(n)
        ct = _conclusion(root, n, 'tree')
        cp = _conclusion(root, n, 'profile')
        rt = _f(t, 'r_true') if unblind else float('nan')
        g = (set_r0_flag(os.path.join(root, 'runs', n, 'tree'))
             if t['status'] == 'done' else '')
        d = dict(s=n, k=t['kind'], sky=t.get('sky', ''),
                 rt=None if rt != rt else 1e3 * rt, r0=g,
                 sp=split_flag(split_results(root, n)))

        def part(r, c, pre, med, std, lo1, hi1, r95, best, pte, und):
            """Columns of one part (tree or profile scheme)."""
            if not r or r.get('status') != 'done':
                d.update({pre + 'm': '—', pre + 'c': 'not concluded'})
                return
            conc = r['conclusion']
            m, sd = _f(r, med), _f(r, std)
            u95 = _f(r, r95)
            txt = ae(1e3 * m, 1e3 * _f(r, lo1), 1e3 * _f(r, hi1),
                     lambda x: f'{x:.1f}')
            if conc == 'upper_limit':
                txt += f' <span class="ul">(&lt; {1e3 * u95:.1f})</span>'
            wrong = unblind and rt == rt and (
                (conc == 'upper_limit' and rt > u95)
                or (conc == 'r_detection' and rt == 0))
            low = (unblind and rt == rt and conc == 'r_detection'
                   and 0 < rt < 3e-3)
            fl = []
            if str(r.get('low_pte')) == '1':
                fl.append('pte')
            if str(r.get(und)) == '1':
                fl.append('und')
            d.update({pre + 'm': _m(r.get('model_final' if pre == 'p'
                                          else 'model')),
                      pre + 'c': (
                          ('det' if conc == 'r_detection' else 'UL')
                          if not wrong else
                          '<span class="wrong" title="wrong: '
                          + ('true r above the 95% upper limit"'
                             if conc == 'upper_limit' else
                             'detection with true r = 0"')
                          + ('>UL ✗' if conc == 'upper_limit'
                             else '>det ✗')
                          + '</span>'),
                      pre + 'r': txt, pre + 'rs': m,
                      pre + 'b': 1e3 * best if best == best else None,
                      pre + 'z': m / sd if sd else None,
                      pre + 'p': (m - rt) / sd if unblind and sd else None,
                      pre + 'pte': _f(r, pte), pre + 'f': fl,
                      pre + 'w': bool(wrong), pre + 'l': bool(low)})
        bt = ((ct or {}).get('best_fit') or {}).get('r_tensor')
        part(t, ct, 't', 'r_med', 'r_std', 'r_lo1', 'r_hi1', 'r_95',
             float('nan') if bt is None else bt, 'pte', 'undecided')
        if prof is not None:
            part(p, cp, 'p', 'r_med_pl', 'r_std_pl', 'r_lo1_pl',
                 'r_hi1_pl', 'r_95_pl0', _f(p, 'r_star_final'),
                 'pte_at_rstar', 'undecided')
        # detail: results and flags, parameters, figures (collapsed)
        imgs = ''.join(
            f'<details class="fig"><summary>{label}</summary><a href="sets/'
            f'{_e(n)}/{f}.png"><img data-src="sets/{_e(n)}/{f}.png" '
            f'alt="{f}"></a></details>'
            for f, label in (('tree_path', 'path through the tree (tree '
                              'on the left, profile scheme on the right)'),
                             ('corner', 'corner plot (blue: tree; orange: '
                              'profile scheme at r = r<sup>*</sup>)'))
            if f in page_sets.get(n, []))
        d['detail'] = (_set_detail(root, n, t, p) + _params_table(ct, cp)
                       + imgs)
        data.append(d)
    return data


def caption(fname, unblind):
    """Caption of a figure of bbsure-plot, from its file name."""
    name = fname[:-4]
    parts = name.split('_')
    what = {'tree': 'tree', 'profile': 'profile scheme'}

    def sets(kind):
        return f'{_e(kind)} sets' if kind else 'all the sets'
    if name.startswith('bias_hist'):
        kind = name[len('bias_hist_'):] or None
        return (f'Bias (r<sub>med</sub> − r<sub>true</sub>)/σ of '
                f'{sets(kind)}: tree (coloured bars) and profile scheme '
                '(black outline, if it ran); N(0, 1) and the Gaussians '
                'with the mean and standard deviation of each.')
    if name.startswith('r_vs_true'):
        part = parts[3]
        kind = '_'.join(parts[4:]) or None
        return (f'Estimated r (median ± 68%) against the true r, '
                f'{what.get(part, part)}, {sets(kind)}; blue: detections, '
                'orange: upper limits; black line: estimated = true; '
                'dashed red: fit r<sub>est</sub> = a + b r<sub>true</sub> '
                'weighted with 1/σ².')
    if name.startswith('r_sets'):
        part, kind = parts[2], '_'.join(parts[3:])
        txt = (f'r set by set, {what.get(part, part)}, {sets(kind)}: '
               'median and 68% interval (detections filled, upper limits '
               'open) and 95% upper limit (bar with arrow)')
        if unblind:
            txt += ('; star: true r; red band: wrong conclusion (true r '
                    'above r<sub>95</sub>, or detection with true r = 0); '
                    'yellow band: detection with true r &lt; '
                    '3×10<sup>−3</sup>')
        return txt + '.'
    if name.startswith('r0flag'):
        part, kind = parts[1], '_'.join(parts[2:])
        est = ('best fit r<sup>*</sup> of the profile scheme'
               if part == 'profile' else 'median of r of the tree')
        txt = (f'Sets ({_e(kind) or "all"}) in increasing estimated r '
               f'({est}, with its 68% interval), coloured by the r = 0 '
               'flag (the highest grade of the comparisons with r = 0 of '
               'the tree); circle: detection, triangle: upper limit')
        if unblind:
            txt += '; star: true r; sky of each set under the axis'
        return txt + '.'
    return _e(name)


def make_page(root, unblind=False, tree_config=None, title=None,
              notes=None, set_figures=True):
    """Writes <root>/page/ (see above); returns the path of index.html.
    set_figures: make the figures of every set (tree path, corner)."""
    root = os.path.abspath(os.path.expanduser(root))
    page = os.path.join(root, 'page')
    os.makedirs(os.path.join(page, 'figures'), exist_ok=True)

    # tables and figures
    if _table(root, 'tree', unblind) is None:
        collect(root, unblind=unblind)
    tree = _table(root, 'tree', unblind)
    # all the rows, also the sets not concluded
    import csv
    sfx = '_unblinded' if unblind else ''
    with open(os.path.join(root, 'results', f'tree{sfx}.csv')) as f:
        tree_all = list(csv.DictReader(f))
    prof = _table(root, 'profile', unblind)
    make_plots(root, unblind=unblind)
    figs = sorted(f for f in os.listdir(os.path.join(root, 'plots'))
                  if f.endswith('.png'))
    for f in figs:
        shutil.copy(os.path.join(root, 'plots', f),
                    os.path.join(page, 'figures', f))

    page_sets = {}
    if set_figures:
        for r in tree_all:
            n = r['name']
            src = os.path.join(root, 'plots', n)
            if not os.path.isdir(src):
                make_plots(root, unblind=unblind, name=n)
            got = [f[:-4] for f in ('tree_path.png', 'corner.png')
                   if os.path.isfile(os.path.join(src, f))]
            if got:
                os.makedirs(os.path.join(page, 'sets', n), exist_ok=True)
                for f in got:
                    shutil.copy(os.path.join(src, f + '.png'),
                                os.path.join(page, 'sets', n, f + '.png'))
            page_sets[n] = got

    # code versions of the results
    versions = set()
    for r in tree_all:
        for part in ('tree', 'profile'):
            fc = os.path.join(root, 'runs', r['name'], part,
                              'conclusion.json')
            if os.path.isfile(fc):
                with open(fc) as f:
                    v = json.load(f).get('code')
                versions.add(version_text(v) if v else 'not recorded')
    sims_log = os.path.join(root, 'sims', 'sims.log')
    if os.path.isfile(sims_log):
        with open(sims_log) as f:
            versions |= {'simulations: ' + line[8:].strip() for line in f
                         if line.startswith('# code: ')}

    kinds = sorted({r['kind'] for r in tree_all})
    title = title or os.path.basename(root)
    blind = not unblind
    parts = []
    parts.append(
        f'<header><h1>{_e(title)}</h1><p class="lede">'
        f'{len(tree_all)} sets ({_e(", ".join(kinds))}); '
        f'{len(tree)} trees concluded'
        + (f', {len(prof)} profile schemes' if prof is not None else '')
        + f"; {'BLIND' if blind else 'unblinded'}; page made "
        f"{time.strftime('%Y-%m-%d %H:%M')}</p>"
        f'<p class="lede">code: {_e("; ".join(sorted(versions)) or "?")}'
        '</p></header>')

    # setup: simulations
    sc = os.path.join(root, 'sims', 'sims_config.yml')
    if os.path.isfile(sc):
        import yaml
        with open(sc) as f:
            c = yaml.safe_load(f)
        items = ''.join(
            f'<tr><td><code>{_e(k)}</code></td><td>{_e(v)}</td></tr>'
            for k, v in c.items() if k != 'gaussian_fg')
        fg = c.get('gaussian_fg') or {}
        if fg and not c.get('pysm'):
            items += ('<tr><td><code>gaussian_fg</code></td><td>'
                      + _e(', '.join(f'{k} = {v:g}' for k, v in fg.items()))
                      + '</td></tr>')
        parts.append('<section><h2>Simulations</h2><div class="scroll">'
                     '<table><tbody>' + items + '</tbody></table></div>'
                     '</section>')

    # the decision tree (docs/flowcharts/tree_steps.html, rendered by
    # docs/flowcharts/mkpng.sh)
    fc = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'flowchart.png')
    if os.path.isfile(fc):
        shutil.copy(fc, os.path.join(page, 'flowchart.png'))
        parts.append('<section><h2>Decision tree and profile scheme</h2>'
                     '<div class="figs" style="grid-template-columns:1fr">'
                     '<figure><a href="flowchart.png"><img src="flowchart.png"'
                     ' alt="decision tree"></a><figcaption>the steps of the '
                     'tree and of the profile scheme; the numbers are those '
                     'of the boxes in the path of each set</figcaption>'
                     '</figure></div></section>')

    pt = prior_tables(tree_config) if tree_config else None
    if pt:
        tb, tm = pt
        parts.append('<section class="grid2"><div><h2>Priors: base model'
                     f'</h2>{tb}</div><div><h2>Priors: moment spectra</h2>'
                     f'{tm}</div></section>')

    parts.append('<h2 class="title">Summary of results</h2>')
    # frequency split: sets where it keeps a group not in the final model
    spl = {r['name']: split_results(root, r['name']) for r in tree_all}
    split = None
    if any(spl.values()):
        flagged = {n: [lab for lab, _ in split_flag(c)['w']]
                   for n, c in spl.items() if split_flag(c)}
        labels = list(dict.fromkeys(
            split_label(s) for c in spl.values() if c
            for s in c['splits']))
        split = (labels, flagged)
    sums = [f'<div><h2>Summary: tree</h2>'
            f'{_summary_table(tree, unblind, "tree", split)}</div>']
    if prof:
        sums.append('<div><h2>Summary: profile scheme</h2>'
                    f'{_summary_table(prof, unblind, "profile", split)}'
                    '</div>')
    if split is not None:
        sums.append('<p class="lede">split LF / HF: sets where that half of '
                    'the frequency split (LF: low and mid frequencies, '
                    'synchrotron moments; HF: mid and high frequencies, dust '
                    'moments) keeps a moment that is not in the final model '
                    '(of the profile scheme if it ran); B≠A in the table of '
                    'the sets: analysis B changes the conclusion.</p>')
    # one below the other
    parts.append('<section class="stack">' + ''.join(sums) + '</section>')

    if notes:
        with open(notes) as f:
            parts.append('<section><h2>Notes</h2><div class="notes">'
                         + f.read() + '</div></section>')

    # wide figures (one value per set) on a full row, the others side by
    # side
    wide = [f for f in figs if f.startswith(('r_sets', 'r0flag'))]
    small = [f for f in figs if f not in wide]

    def fig(f, cls):
        return (f'<figure class="{cls}"><a href="figures/{_e(f)}"><img '
                f'src="figures/{_e(f)}" alt="{_e(f)}" loading="lazy"></a>'
                f'<figcaption>{caption(f, unblind)}</figcaption></figure>')
    parts.append('<section><h2>Figures</h2><div class="figs">'
                 + ''.join(fig(f, 'small') for f in small)
                 + ''.join(fig(f, 'wide') for f in wide)
                 + '</div></section>')

    data = _set_data(root, tree_all, prof, unblind, page_sets)
    opts = ''.join(f'<option>{_e(k)}</option>' for k in kinds)
    parts.append(
        '<section><h2>All the sets</h2><div class="filters">'
        f'<label>kind <select id="fkind"><option value="">all</option>'
        f'{opts}</select></label>'
        '<label>flag <select id="fflag"><option value="">any</option>'
        '<option value="pte">PTE</option><option value="und">≈ undecided'
        '</option>' + ''.join(f'<option value="r0{g}">r=0 {g}</option>'
                              for g in GRADE_COL)
        + (''.join(f'<option value="split{lab}">split {lab}: moment not '
                   'in the final model</option>' for lab in split[0])
           + '<option value="splitchg">split: analysis B changes the '
           'conclusion (B≠A)</option>' if split is not None else '')
        + ('<option value="wrong">wrong conclusion</option>'
           '<option value="low">detection, true r &lt; 3e-3</option>'
           if unblind else '') + '</select></label>'
        '<label>set <input id="fname" size="12"></label>'
        '<span id="count" class="lede"></span></div>'
        '<p class="lede">r in units of 10<sup>−3</sup>: median and 68% for '
        'the detections, &lt; r<sub>95</sub> for the upper limits; '
        'r<sup>*</sup> '
        '(best fit): r of the ML fit (tree) or minimum of the profile '
        '(profile scheme); r/σ: median over σ'
        + ('; bias: (median − true r)/σ; red: wrong conclusion, '
           'yellow: detection with true r &lt; 3×10<sup>−3</sup>'
           if unblind else '') + '. Click a column to sort, a '
        'row for the details.</p>'
        '<div class="scroll"><table id="sets"></table></div></section>')
    js = (f'const D = {json.dumps(data)};\n'
          f'const UNBLIND = {json.dumps(bool(unblind))};\n'
          f'const PROF = {json.dumps(prof is not None)};\n'

          f'const GCOL = {json.dumps(GRADE_COL)};\n' + JS)

    doc = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width, '
           f'initial-scale=1"><title>{_e(title)}</title>{FONTS}<style>'
           f'{CSS}</style></head><body><div class="wrap">' + ''.join(parts)
           + f'</div><script>{js}</script></body></html>')
    out = os.path.join(page, 'index.html')
    with open(out, 'w') as f:
        f.write(doc)
    print('written', out)
    return out
