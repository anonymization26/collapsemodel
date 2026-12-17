"""Rebuild the paper's vector illustrations and table bodies from the archived measurements."""
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from replay import (D, FB, FULL, GAP, MC, MMD, PAPER, Q, SEQ, START, TRIPLE, X, curve,
                    load, subset, values, rank_bins, ridge_summary, replay_feedback, site_example,
                    source_code, budget_audit)

INK = '#15293E'
NAVY = '#345577'
TEAL = '#006B68'
OCHRE = '#A4450D'
SLATE = '#485B6B'
MUTED = '#D5DFE3'
CLOUD = '#EDF2F5'
PALE = '#C1E4DD'
GOLD = '#FDE6C8'
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'pdf.use14corefonts': False,
                     'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.unicode_minus': True,
                     'text.color': INK, 'mathtext.fontset': 'dejavusans', 'lines.solid_capstyle': 'round'})
FIGS, TABLES = PAPER / 'figures', PAPER / 'tables'


def canvas(w, h):
    fig = plt.figure(figsize=(w/72, h/72), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, s, size=8, color=INK, align='center', bold=False, **kw):
    return ax.text(x, y, s, ha=align, va='center', size=size, color=color,
                   weight='bold' if bold else 'normal', **kw)


def rect(ax, x, y, w, h, color, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, **kw))


def line(ax, x0, y0, x1, y1, c=MUTED, lw=.6, **kw):
    ax.plot([x0, x1], [y0, y1], color=c, linewidth=lw, **kw)


def save(fig, stem):
    fig.savefig(FIGS / (stem + '.pdf'), metadata={'CreationDate': None, 'ModDate': None,
                'Creator': 'Matplotlib', 'Author': None, 'Title': stem.replace('_', ' ').capitalize()})
    plt.close(fig)


def feedback_rounds(dn):
    """Two separate validation-only interventions at a fixed cost of 25 fits."""
    a, b, _, _ = replay_feedback(dn)
    left, right = a.sum(axis=0), b.sum(axis=0)
    assert left[0] == 15 and left[-1] == right[0] == 37
    fig, ax = canvas(252, 126)
    label(ax, 1, 6, 'DomainNet', 8.2, INK, 'left', True)
    label(ax, 251, 6, 'Validation matches out of 48', 8, SLATE, 'right')
    line(ax, 1, 14, 251, 14)
    label(ax, 75, 23, 'Vary the shortlist', 8.5, INK, bold=True)
    label(ax, 205, 23, 'Vary updates', 8.5, INK, bold=True)
    l = np.linspace(16, 136, 11)
    r = np.linspace(166, 241, 4)
    def py(v):
        return 95 - v*1.35
    for v in (0, 12, 24, 36, 48):
        label(ax, 11, py(v), str(v), 7.2, SLATE, 'right')
        line(ax, 16, py(v), 140, py(v), MUTED if v else SLATE, .5)
        line(ax, 155, py(v), 251, py(v), MUTED if v else SLATE, .5)
    ax.fill_between(l, py(left), py(0), facecolor=PALE, alpha=.45)
    ax.plot(l, py(left), lw=1.5, color=TEAL, marker='o', ms=3.2, zorder=4)
    for j in range(11):
        if j in (0,1,3,10):
            label(ax, l[j] + (2 if j == 0 else 0), py(left[j])+(6.5 if j==0 else -6.5), str(left[j]), 7.55, TEAL, bold=True)
        if j in (0,1,3,5,8,10):
            label(ax, l[j], 102.5, str(j), 7.55, SLATE)
    for i,v in enumerate(right):
        color = TEAL if i == 0 else NAVY
        rect(ax, r[i]-6.1, py(v), 12.2, py(0)-py(v), color, zorder=2.2)
        label(ax, r[i], py(v)-6, str(v), 7.55, color, bold=True)
        label(ax, r[i], 102.5, str([1,2,5,10][i]), 7.55, SLATE)
    label(ax, 75, 116, 'Fits chosen by feedback', 8.0, INK)
    label(ax, 204, 116, 'Feedback rounds', 8.0, INK)
    save(fig, 'feedback_rounds')


def decision(data, u):
    """The score of an unseen triple comes from fifteen measured losses."""
    assert len(data['sources']) == 15 and u['target'] == '171'
    beta, pred, order, _, _, updated = site_example(u)
    val = np.array(u['validation'])
    winner = u['methods'][FULL]['winner']
    assert order[9] == winner and source_code(winner) == 'DIJ'
    assert [source_code(k) for k in (order[0], order[1], updated[0])] == ['GJN', 'DGJ', 'DIK']
    fig, a = canvas(516, 174)
    for x, name, color in [(1, '1   Measure 15 losses', NAVY),
                           (183, '2   Estimate effects', TEAL),
                           (308, '3   Fit 10 of the 440 remaining triples', INK)]:
        label(a, x, 6.8, name, 9.05, color, 'left', True)
    line(a, 1, 15, 166, 15, NAVY, 1)
    line(a, 183, 15, 292, 15, TEAL, 1)
    line(a, 308, 15, 515, 15, INK, 1)
    for xx in (174.5, 300):
        line(a, xx, 23, xx, 79, MUTED, .68)
        line(a, xx, 102, xx, 173, MUTED, .68)
        a.annotate('', (xx+7, 91), (xx-7, 91), arrowprops={'arrowstyle':'-|>', 'lw':1.05, 'color':SLATE})
    pos = 5.2 + np.arange(15)*8.78
    ys = 34 + 9.5*np.arange(15)
    for j, xc in enumerate(pos):
        label(a, xc, 23.3, chr(65+j), 7.3, NAVY, bold=True)
    label(a, 150.6, 23.3, 'Loss', 7.65, NAVY, bold=True)
    for row, idx in enumerate(Q):
        yy = ys[row]
        for j, xc in enumerate(pos):
            rect(a, xc-3.9, yy-4.2, 7.8, 8.4, NAVY if X[idx,j] else CLOUD)
        label(a, 165.5, yy, f'{val[idx]:.4f}', 7.5, INK, 'right')
    label(a, 183.5, 23.3, 'ID', 7.5, TEAL, 'left', True)
    label(a, 242, 23.3, 'Loss coefficient', 7.5, TEAL, bold=True)
    for j, b in enumerate(beta):
        yy = ys[j]
        active = j in TRIPLE[order[0]]
        color = TEAL if active else SLATE
        label(a, 188, yy, chr(65+j), 7.6, color, bold=active)
        rect(a, 197, yy-2.8, 61*b/.52, 5.6, TEAL if active else '#B8C9D2')
        label(a, 291.4, yy, f'{b:.4f}', 7.45, color, 'right', active)
    for x, t in [(316,'No.'),(341,'Set'),(382,'Predicted'),(436,'Measured'),(493,'Rank')]:
        label(a, x, 23.4, t, 7.75, SLATE, bold=True)
    for j, idx in enumerate(order[:10]):
        yy = 36.5 + 11.55*j
        col = TEAL if j==0 else OCHRE if idx==winner else INK
        if j in (0,9):
            rect(a, 308, yy-5.4, 207, 10.8, '#DEF3ED' if j==0 else GOLD)
        elif j%2==0:
            rect(a, 308, yy-5.4, 207, 10.8, '#F1F5F7')
        for x, t in [(316, str(j+1)), (341, source_code(idx)), (382, f'{pred[idx]:.4f}'),
                     (436, f'{val[idx]:.4f}'), (493, str(u['shortlist'][j]))]:
            label(a, x, yy, t, 7.75, col, bold=j in (0,9))
    line(a, 308, 149, 515, 149, MUTED)
    label(a, 308, 156, 'GJN', 7.8, TEAL, 'left', True)
    label(a, 331, 156, 'Top prediction, measured rank 114', 7.75, INK, 'left')
    label(a, 308, 167, 'DIJ', 7.8, OCHRE, 'left', True)
    label(a, 331, 167, 'Last proposal, lowest validation loss', 7.75, INK, 'left')
    save(fig, 'camera_selection')


def shortlist(cams, dn):
    fig, a = canvas(516, 126)
    label(a, 1, 7, '(a)  iWildCam', 9.5, INK, 'left', True)
    label(a, 266, 7, '(b)  DomainNet', 9.5, INK, 'left', True)
    label(a, 1, 22, 'Target', 8.1, SLATE, 'left')
    label(a, 145, 22, 'Position in the second batch', 8.3, SLATE)
    cells = 51 + np.arange(10)*20.8
    for j, x in enumerate(cells):
        label(a, x, 35, str(j+1), 8, SLATE, bold=True)
    y = [50, 67, 84, 105]
    for u, yy in zip(cams, y):
        pilot = u['unit'] == 'pilot'
        label(a, 1, yy, u['target'] + (' pilot' if pilot else ''), 8, SLATE if pilot else INK, 'left', not pilot)
        for x, r in zip(cells, u['shortlist']):
            c = TEAL if r == 1 else PALE if r <= 10 else CLOUD
            rect(a, x-9.85, yy-7.95, 19.7, 15.9, c)
            label(a, x, yy, str(r), 8.1, 'white' if r == 1 else INK, bold=r == 1)
    line(a, 1, 94.5, 248, 94.5, SLATE)
    for x, c, s in [(1, TEAL, 'Rank 1'), (62, PALE, 'Ranks 2–10'), (151, CLOUD, 'Ranks 11–455')]:
        rect(a, x, 117, 7, 7, c)
        label(a, x+10, 120.5, s, 7.8, SLATE, 'left')
    line(a, 256, 3, 256, 123, MUTED, .8)
    label(a, 266, 21, 'Exact matches out of 48 configurations', 8.1, SLATE, 'left')
    x = np.linspace(285, 455, 11)
    def py(v):
        return 101 - 1.65 * v
    for v in (0, 12, 24, 36, 44):
        yy = py(v)
        if v != 44:
            label(a, 279, yy, str(v), 7.7, SLATE, 'right')
            line(a, x[0], yy, x[-1], yy, SLATE if not v else MUTED, .55)
    for j, xx in enumerate(x):
        label(a, xx, 109, str(15+j), 7.6, SLATE)
    label(a, (x[0]+x[-1])/2, 121, 'Total classifiers fitted', 8, INK)
    for m, c, tag, mark, delta in [(MC, OCHRE, 'MMD', 's', 0), (SEQ, NAVY, 'Sequential', '^', -9),
                                  (FB, TEAL, 'One update', 'o', 10)]:
        arr = curve(dn, m)
        yy = py(arr)
        a.plot(x, yy, color=c, linestyle='--' if m == SEQ else '-', linewidth=1.48 if m == FB else 1.1,
               marker=mark, markerfacecolor='white' if m == SEQ else c,
               markeredgewidth=.85, markersize=4.5 if m == SEQ else 3.65)
        line(a, x[-1]+2, yy[-1], x[-1]+7, yy[-1]+delta, c, .7)
        label(a, x[-1]+8, yy[-1]+delta, f'{arr[-1]}', 8.25, c, 'left', True)
        label(a, x[-1]+8, yy[-1]+delta+9, tag, 7.45, c, 'left')
    save(fig, 'shortlist')


def targets(dn):
    fig, a = canvas(252, 144)
    names = ('Clipart', 'Infograph', 'Painting', 'Quickdraw', 'Real', 'Sketch')
    dx = lambda v: 85.5 + v * 8.45
    label(a, 1, 7, 'Target', 8.15, SLATE, 'left', True)
    label(a, 239, 7, 'Hits', 8.15, SLATE, bold=True)
    for xx, t, c, shape in [(77, 'Hash pools', NAVY, 'o'), (150, 'PC1 pools', OCHRE, '^')]:
        a.plot(xx, 7, marker=shape, color=c, ms=4.3)
        label(a, xx+6, 7, t, 8.1, c, 'left')
    for v in (-4, 0, 4, 8, 12, 16):
        line(a, dx(v), 16, dx(v), 114, SLATE if not v else MUTED, .85 if not v else .5)
        label(a, dx(v), 121, str(v).replace('-', '−'), 7.6, SLATE)
    for i, t in enumerate(names):
        yy = 24 + i*16.4
        s = [r for r in dn if r['target'] == t.lower()]
        assert len(s) == 8
        if i < 5:
            line(a, 1, yy+8, 251, yy+8, CLOUD, .6)
        label(a, 1, yy, t, 7.95, INK, 'left')
        label(a, 239, yy, f"{sum(values(s, FB, 'hit'))}/8", 8.1, INK)
        for split, c, mark, dy in [('hash', NAVY, 'o', -3), ('pc1', OCHRE, '^', 3)]:
            v = np.array([1000*u['gain'] for u in subset(s, split)])
            line(a, dx(min(v)), yy+dy, dx(max(v)), yy+dy, c, 1.05)
            for z in [min(v), max(v)]:
                line(a, dx(z), yy+dy-1.65, dx(z), yy+dy+1.65, c, .7)
            a.plot(dx(v.mean()), yy+dy, color=c, marker=mark, ms=4.1, mec=c, mew=.5)
    label(a, 127, 136, 'Held-out Brier reduction vs. matched MMD  (×10⁻³)', 8.15, INK)
    save(fig, 'domain_effects')


def rank_quality(dn, od):
    # Both axes refer to the same 440 triples held out from the first batch.
    fig, a = canvas(516, 125)
    cases = [(dn, 'hash', 'DomainNet · hash'), (dn, 'pc1', 'DomainNet · PC1'),
             (od, 'hash', 'Optdigits · hash'), (od, 'pc1', 'Optdigits · PC1')]
    label(a, 5, 58, 'Measured rank', 8.2, INK, rotation=90)
    for i, (dataset, partition, heading) in enumerate(cases):
        sample = subset(dataset, partition)
        x0 = 31 + 122.3*i
        width = 109.0
        top, bottom = 17, 94
        px = lambda r: x0 + (r-1) * width/439
        py = lambda r: bottom - (r-1) * (bottom-top)/439
        line(a, x0, bottom, x0+width, bottom, SLATE)
        line(a, x0, top, x0, bottom, SLATE)
        label(a, x0 + width/2, 6.6, heading, 8.55, INK, bold=True)
        for rank in (1, 220, 440):
            if i == 0:
                label(a, x0-3, py(rank), str(rank), 7.65, SLATE, 'right')
            label(a, px(rank), 101.5, str(rank), 7.65, SLATE,
                  'left' if rank == 1 else 'right' if rank == 440 else 'center')
            if rank > 1:
                line(a, x0, py(rank), x0+width, py(rank), MUTED, .48)
        line(a, x0, bottom, x0+width, top, SLATE, .78, dashes=(3, 2), zorder=3)
        r, (lower, center, upper) = rank_bins(sample)
        a.fill_between(px(r), py(upper), py(lower), color=PALE, edgecolor='none')
        a.plot(px(r), py(center), color=TEAL, lw=1.65)
        rho = mean(u['rho'] for u in sample)
        label(a, x0+4, 25, 'ρₛ = '+f'{rho:.2f}'.replace('-', '−'), 8.3, INK, 'left', True)
    label(a, 31, 118, 'Predicted rank after 15 fits', 8.2, INK, 'left')
    line(a, 211, 118, 224, 118, TEAL, 1.75)
    label(a, 228, 118, 'Median', 8, INK, 'left')
    rect(a, 287, 114.5, 12, 7, PALE)
    label(a, 303, 118, 'Middle 50%', 8, INK, 'left')
    line(a, 394, 118, 410, 118, SLATE, .8, dashes=(3, 2))
    label(a, 414, 118, 'Perfect ranking', 8, INK, 'left')
    save(fig, 'rank_quality')


def write_table(stem, rows):
    body = '\n'.join(s if isinstance(s, str) else ' & '.join(map(str, s)) + r' \\' for s in rows)
    (TABLES / (stem + '.tex')).write_text('% Numeric rows generated by analysis/figures.py\n' + body + '\n')


def tables(data, cams, dn, od):
    def heldout(u, name):
        return f"{u['methods'][name]['brier']:.5f}"
    def brier(units, name):
        return f"{values(units, name, 'brier').mean():.6f}"
    def bold(s):
        return r'\textbf{' + s + '}'
    named = {START: 'Initial 15', MMD: 'Direct MMD', MC: 'Matched MMD', D: 'D-design + 1',
             GAP: 'LinGapE-FB + 1', SEQ: 'Sequential', FB: bold('One update'), FULL: 'Exhaustive'}
    rows = []
    for i, u in enumerate(cams):
        if i == 3:
            rows.append(r'\midrule')
        rows.append([u['target'] if i < 3 else '66 (pilot)', *(heldout(u, k) for k in (MC, FB, FULL)),
                     f"{round(48*u['methods'][FB]['accuracy'])}/48", f"{u['methods'][FB]['unseen']}/48"])
    write_table('sites', rows)
    rows = []
    for m in (MMD, MC, D, SEQ, FB, FULL):
        if m == FULL:
            rows.append(r'\midrule')
        s = cams[:3]
        rows.append([named[m], 455 if m == FULL else 25,
                     f"{values(s, m, 'hit').sum()}/3", brier(s, m),
                     f"{100*values(s, m, 'accuracy').mean():.2f}",
                     f"{values(s, m, 'seconds2').mean():.3f}"])
    write_table('camera_means', rows)
    rows = []
    for m in (START, MMD, MC, D, GAP, SEQ, FB, FULL):
        if m in (MMD, FULL):
            rows.append(r'\midrule')
        hits = [values(subset(dn, s), m, 'hit').sum() for s in ('hash', 'pc1')]
        rows.append([named[m], *hits, sum(hits), f"{1000*values(dn, m, 'gap').mean():.3f}",
                     brier(dn, m), f"{100*values(dn, m, 'accuracy').mean():.2f}"])
    write_table('domains', rows)
    write_table('budgets', [row[:6] for row in budget_audit(dn)])
    rows = []
    for s in ('hash', 'pc1'):
        units = subset(od, s)
        rows.append(['Hash' if s == 'hash' else 'PC1', f"{mean(u['rho'] for u in units):.3f}".replace('-', '$-$'),
                     f"{values(units, FB, 'hit').sum()}/4", *(brier(units, m) for m in (MC, FB, FULL))])
    write_table('digits', rows)
    rows = []
    for title, (key, fits, hits, score) in zip(['Fixed', 'Calibrated', 'Tuned'], ridge_summary(data)):
        rows.append([title, fits, f'{hits[0]}/30', f'{hits[1]}/30',
                    f'{score[0]:.5f}', f'{score[1]:.5f}', f'{score[-1]:.5f}'])
    write_table('ridge', rows)


if __name__ == '__main__':
    data, cams, dn, od = load()
    FIGS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    decision(data, cams[1])
    shortlist(cams, dn)
    targets(dn)
    feedback_rounds(dn)
    rank_quality(dn, od)
    tables(data, cams, dn, od)
