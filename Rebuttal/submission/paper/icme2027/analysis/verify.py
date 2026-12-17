"""Cross-check headline values, publication PDF and source package."""
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf as pdf

from package import collect, STEM
from replay import (A, FB, FULL, H, MC, MMD, PAPER, Q, SEQ, U, X, association_test, curve,
                    load, permutations, ridge_summary, subset, values, budget_audit,
                    rank, replay_feedback, site_example, source_code)


def feedback_checks(cameras, dn, od):
    """Independent numeric checks for Eqs. 2-5 and both decision comparisons."""
    for u in cameras + dn + od:
        y = np.array(u['validation'])
        assert len(np.unique(y)) == 455
        j = u['methods'][FB]['q'][15]
        q = Q.tolist() + [j]
        # Compare the 16th observation formula with a new, overdetermined fit.
        p = A @ y[Q]
        p16 = X @ np.linalg.lstsq(X[q], y[q], rcond=None)[0]
        shift = (A @ A[j]) * (y[j] - p[j]) / (1 + A[j] @ A[j])
        np.testing.assert_allclose(p16 - p, shift, rtol=1e-10, atol=1e-12)
        # Check the necessary rank condition on a retrospective additive fit.
        resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        np.testing.assert_allclose((p - y)[U], (A @ resid[Q] - resid)[U], atol=1e-12)
        w = int(y.argmin())
        if w not in Q:
            ordered = rank(y[Q])
            earlier = ordered[:np.flatnonzero(ordered == w)[0]]
            bound = (np.linalg.norm(resid[Q]) * np.linalg.norm(A[earlier] - A[w], axis=1)
                     + 2 * np.max(np.abs(resid[U])) + .001 * (H[earlier] - H[w]) + 1e-12)
            assert np.all(y[earlier] - y[w] <= bound + 1e-13)
    s = cameras[1]
    zh = (PAPER / (STEM + '_zh.tex')).read_text()
    for name, method in [('一轮反馈', FB), ('逐次反馈', SEQ)]:
        line, = (t for t in zh.splitlines() if t.startswith(name + ' & '))
        assert re.findall(r'\b[A-O]{3}\b', line) == [source_code(i) for i in s['methods'][method]['q'][15:]]
    coeff, pred, r, _, pred16, r16 = site_example(s)
    assert np.round(coeff[[6,9,13]],5).tolist() == [.28132,.28455,.29571]
    assert [source_code(i) for i in (r[0],r[1],r[9],r16[0])] == ['GJN','DGJ','DIJ','DIK']
    assert r[28] == r16[0] and r[9] == s['methods'][SEQ]['q'][20] == s['methods'][FULL]['winner']
    assert np.round([pred[r[0]],s['validation'][r[0]],pred[r[1]],pred16[r[1]],
                     pred[r[28]],pred16[r[28]]],3).tolist() == [.862,1.062,.875,.958,.976,.929]
    assert s['shortlist'][0] == 114 and min(s['shortlist'][:9]) == 5
    a, b, overlap, paths = replay_feedback(dn)
    assert a.sum(0).tolist() == [15,25,30,34,34,34,34,35,37,37,37]
    assert b.sum(0).tolist() == [37,40,38,39]
    assert (b[:,0] <= b[:,1]).all() and (a[:,0] <= a[:,-1]).all()
    assert (a[:,-1] == b[:,0]).all() and (b[:,0] @ b[:,-1]) == 36
    assert sum(overlap[:,0] != 10) == 43 and sum(overlap[:,1]) == 41
    assert round(overlap[:,0].mean(),2) == 7.67
    assert sum((overlap[:,0] != 10) & (overlap[:,1] == 1)) == 36
    assert np.array_equal(paths[:,0], values(dn,FB,'winner'))
    assert np.array_equal(paths[:,-1], values(dn,SEQ,'winner'))
    assert budget_audit(dn) == [
        [20,33,40,31,34,35,2,6], [25,43,41,32,37,39,2,5],
        [50,47,43,35,43,45,1,4], [100,48,48,40,46,46,0,0]]
    assert all(r[4:6] == [0,0] for r in budget_audit(subset(od,'pc1')))
    assert sum(values(dn,SEQ,'brier') < values(dn,FB,'brier')) == 4
    assert sum(values(dn,FB,'brier') < values(dn,FULL,'brier')) == 3
    assert [round(values(dn,n,'nll').mean(),3) for n in (MC,FB)] == [3.922,3.948]
    assert [round(100*values(dn,n,'accuracy').mean(),2) for n in (MC,FB)] == [23.72,24.87]
    assert round(np.median([u['gain'] for u in dn]),5) == .00010
    targets = sorted(set(u['target'] for u in dn))
    loo = [np.mean([u['gain'] for u in dn if u['target'] != t]) for t in targets]
    assert np.round([min(loo),max(loo)],5).tolist() == [.00285,.00430]
    assert round(np.mean([u['gain'] for u in dn]),5) == .00358
    assert [round(np.mean([u['rho'] for u in subset(od,t)]),3) for t in ('hash','pc1')] == [.831,-.118]
    assert round(np.mean([u['gain'] for u in subset(od,'pc1')]),5) == -.06680
    assert all(u['methods'][SEQ]['winner'] == u['methods'][FB]['winner'] for u in subset(od,'pc1'))
    pilot = cameras[3]['methods']
    assert pilot[MC]['winner'] == pilot[FB]['winner'] == pilot[SEQ]['winner']
    print('OK: 60 feedback updates, ranking bounds, site 171, width, rounds, budgets and metrics.')


def metrics():
    data, cams, dn, od = load()
    feedback_checks(cams, dn, od)
    c = cams[:3]
    assert np.linalg.matrix_rank(X[Q]) == 15
    assert (H[U].max() - H[U].min()) * .001 < .00159
    assert [v['position'] for v in cams] == [5, 10, 1, 28]
    assert [v['winner_rank'] for v in cams] == [1, 1, 1, 2]
    assert values(cams, FB, 'unseen').tolist() == [1, 38, 12, 1]
    assert np.rint(48 * values(cams, FB, 'accuracy')).tolist() == [47, 8, 11, 10]
    assert np.rint(48 * values(c, MC, 'accuracy')).sum() == 65
    for name, b in [(MC, .642511), (FB, .631072), (MMD, .678510), (FULL, .631072), (SEQ, .631072)]:
        assert round(values(c, name, 'brier').mean(), 6) == b
    deltas = values(c, MC, 'brier') - values(c, FB, 'brier')
    assert np.round(deltas, 5).tolist() == [.01250, .01282, .00900]
    assert round(deltas.mean(), 6) == .011439
    assert round(cams[-1]['methods'][FB]['brier'] - cams[-1]['methods'][FULL]['brier'], 6) == .011631
    v = np.asarray(c[0]['validation'])
    q = c[0]['methods'][FB]['q']
    assert np.round([v[Q].min(), A[q[15]] @ v[Q], v[q[15]], v[q[19]]], 3).tolist() == [.151,-.196,.158,.139]
    for method, target in [(FB, [8, 21, 37]), (MC, [8, 11, 15]), (SEQ, [8, 21, 39])]:
        assert curve(dn, method)[[0,1,10]].tolist() == target
    for name, b in [(FB, .916088), (MC, .919671), (SEQ, .916072), (FULL, .916078)]:
        assert round(values(dn, name, 'brier').mean(), 6) == b
    assert sum(values(dn, FB, 'winner') == values(dn, SEQ, 'winner')) == 41
    gains = values(dn, MC, 'brier') - values(dn, FB, 'brier')
    assert (sum(gains > 0), sum(gains == 0), sum(gains < 0)) == (25, 16, 7)
    assert sum(u['no_bonus_hit'] for u in dn) == 37
    assert sum(u['no_bonus_winner'] == u['methods'][FB]['winner'] for u in dn) == 47
    assert sum(u['no_bonus_winner'] == u['methods'][FB]['winner'] for u in cams) == 4
    assert max(u['winner_rank'] for u in dn) == 14
    assert round(values(dn, FB, 'gap').max(), 5) == .00082
    assert round(np.mean([r['brier'] for u in dn for r in u['random']]), 6) == .922322
    assert [u['missing_classes'] for u in subset(od, 'pc1')] == [201,169,228,267]
    assert all(not u['missing_classes'] for u in subset(od, 'hash'))
    for units, wanted in [(dn,[.942,.989]), (od,[.095,.910])]:
        scores = association_test(subset(units, 'pc1'))
        assert [round(v.mean(), 3) for v in scores.values()] == wanted
    z = permutations(np.array([u['validation'] for u in dn]), np.array([u['mmd'] for u in dn]))
    assert np.percentile(z, [25,50,75], axis=0).tolist() == [[0,37,12],[1,39,13],[2,40,14]]
    assert [x[2][:2] for x in ridge_summary(data)] == [[20,15],[15,5],[13,6]]
    for w, times in [(1, [3.306,3.332]), (4, [1.153,1.958,19.310])]:
        for k, target in zip((FB, SEQ, FULL), times):
            rows = [u['methods'][k][f'seconds{w}'] for u in dn if f'seconds{w}' in u['methods'][k]]
            assert len(rows) == 6 and round(np.mean(rows),3) == target
    assert [round(data['cold'][k], 2) for k in (FB,SEQ,FULL)] == [19.65,19.60,76.48]
    print('OK: primary results, audit groups, exploratory analyses, ridge and timing.')


def documents():
    en = (PAPER / (STEM + '.tex')).read_text()
    ab = en.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
    assert 100 <= len(ab.split()) <= 150
    assert en.count(r'\includegraphics') == 5 and en.count(r'\tableinput tables/') == 6
    zh = (PAPER / (STEM + '_zh.tex')).read_text()
    assert re.findall(r'\\tableinput tables/(\w+)\.tex',en) == re.findall(r'\\tableinput tables/(\w+)\.tex',zh)
    assert re.findall(r'figures/(\w+)',en) == re.findall(r'\\graphic\{1\}\{(\w+)\}', zh)
    assert zh.count(r'\captionline{') == 6 and en.count(r'\begin{equation}') == 4
    assert 'GJN' in zh and 'DIJ' in zh and 'DIK' in zh
    assert all(k in en and k in zh for k in ('0.916088','0.642511','0.631072','0.00010','0.00430','3.948','3.922'))
    def citation_order(source):
        groups = re.findall(r'\\cite\{([^}]+)\}', source)
        return list(dict.fromkeys(key for group in groups for key in group.split(',')))

    assert citation_order(en) == citation_order(zh)
    assert not any(s in en.lower() for s in ('/users/', 'rebuttal', 'iclr', 'a-opt', 'rejected'))
    refs = set(citation_order(en))
    bib = (PAPER / 'references.bib').read_text()
    assert len(refs) == 18 and refs == set(re.findall(r'@\w+\{([\w\d]+),', bib)) - {'bibstyle'}
    bbl = []
    for suffix, lang, count in [('', 'en', 6), ('_zh', 'zh', 8)]:
        stem = STEM + suffix
        f = PAPER / (stem + '.pdf')
        doc = pdf.open(f)
        assert not doc.is_repaired and not doc.needs_pass and doc.page_count == count
        assert not any(link.get('uri') for p in doc for link in p.get_links())
        text = '\n'.join(p.get_text() for p in doc)
        assert '\ufffd' not in text and '??' not in text and '/Users/' not in text
        assert all(s in text for s in ['0.631072','0.642511','0.916088','0.916072','0.916078','0.406669'])
        if lang == 'en':
            assert all(p.rect.width == 612 and p.rect.height == 792 for p in doc)
            assert doc.metadata['title'] == 'How Many Rounds of Validation Feedback Does Training Data Selection Need?'
            assert doc.metadata['author'] == 'Author names withheld for review'
            assert 'Anonymous ICME Submission' in text
            assert re.findall(r'Fig\. (\d):',text) == list('12345')
            assert re.findall(r'Table (\d):',text) == list('123456')
            assert not any(x in text.lower() for x in ('rebuttal', 'previous draft', 'under review', 'withdrawn'))
        else:
            assert doc.metadata['title'] == '选择训练数据需要几轮验证反馈？'
            assert all(len(p.get_text().strip())>1000 for p in doc)
        for p in doc:
            assert all(0 <= a <= c <= p.rect.width + .1 and 0 <= b <= d <= p.rect.height + .1
                       for (a,b,c,d,*_) in p.get_text('words'))
            for font in p.get_fonts():
                assert font[2] != 'Type3' and doc.extract_font(font[0])[3]
        folder = PAPER / '.build' / lang
        log = (folder / (stem+'.log')).read_text(errors='replace')
        assert all(t not in log for t in ['undefined references','Missing character:', 'Overfull', 'multiply defined'])
        bbl.append((folder / (stem+'.bbl')).read_bytes())
    assert bbl[0] == bbl[1] and bbl[0].count(b'\\bibitem{') == 18
    with ZipFile(PAPER / (STEM + '_latex.zip')) as z:
        assert z.testzip() is None and z.namelist() == collect()
        for name in z.namelist():
            assert z.read(name) == (PAPER / name).read_bytes()
    print(f'OK: English 6 pages, {len(ab.split())} words in abstract, Chinese 8 pages. Same 18 references.')
    print('OK: figures, tables, embedded fonts, page boundaries, anonymous author and English archive.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    metrics()
    documents()
