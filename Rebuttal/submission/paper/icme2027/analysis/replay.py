"""Reconstruct decisions and diagnostics. Ranking functions see validation losses only."""
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
TRIPLE = np.array(list(combinations(range(15), 3)))
X = np.eye(15)[TRIPLE].sum(1)
ID = np.arange(455)
LOOKUP = np.full((15, 15, 15), -1, dtype=int)
LOOKUP[tuple(TRIPLE.T)] = ID
FB, SEQ, MC, MMD, FULL = 'batch25', 'sequential25', 'init_mmd25', 'mmd25', 'full455'
D, GAP, START = 'd_recommend25', 'lingape_0.001_recommend25', 'initial15'
EXPECTED = '66ae7e4db504364dfdefcca8b69dc94127b4d25e5d777bd689417b20a1ef9dd5'


def basis():
    residual, q = X.copy(), []
    for _ in range(15):
        norm2 = np.einsum('ij,ij->i', residual, residual)
        norm2[q] = -1
        j = int(np.argmax(np.round(norm2, 12)))
        assert norm2[j] > 1e-10
        q.append(j)
        u = residual[j] / np.sqrt(norm2[j])
        residual -= np.outer(residual @ u, u)
    return np.array(q)


Q = basis()
U = np.setdiff1d(ID, Q)
A = np.linalg.solve(X[Q].T, X.T).T
H = np.linalg.norm(A, axis=1)


def rank(queried_losses, weight=.001):
    # Columns in queried_losses correspond only to the 15 first-batch trials.
    score = np.round(np.asarray(queried_losses) @ A.T - weight * H, 12)
    score[..., Q] = np.inf
    return np.argsort(score, axis=-1, kind='stable')[..., :440]


def lookup_winner(y, queries):
    return int(min(queries, key=lambda j: (y[j], j)))


def ordinal(x):
    return np.argsort(np.argsort(x, kind='stable')) + 1


def enrich(u):
    m = u['methods']
    y = np.array(u['validation'])
    best = m[FULL]['winner']
    assert best == int(y.argmin())
    ranked = rank(y[Q])
    for name in (FB, SEQ, MC, D, GAP):
        if name in m:
            assert m[name]['q'][:15] == list(Q)
    for a in list(m.values()) + u.get('random', []):
        j = a['winner']
        if 'q' in a:
            assert j == lookup_winner(y, a['q'])
        a['hit'] = int(j == best)
        a['gap'] = float(y[j] - y[best])
    q = m[FB]['q']
    assert list(ranked[:10]) == q[15:], u['unit']
    assert m[MC]['q'][15:] == [j for j in m[MMD]['q'] if j not in Q][:10]
    if 'mmd' in u:
        assert list(sorted(u['mmd'])) == list(ID) and u['mmd'][:25] == m[MMD]['q']
        assert all(r['q'][:15] == list(Q) for r in u['random'])
    if best in Q:
        u['position'] = 0
    else:
        u['position'] = int(np.flatnonzero(ranked == best)[0] + 1)
    u['shortlist'] = ordinal(y)[q[15:]].tolist()
    u['winner_rank'] = int(ordinal(y)[m[FB]['winner']])
    u['gain'] = m[MC]['brier'] - m[FB]['brier']
    plain = list(Q) + list(rank(y[Q], 0)[:10])
    u['no_bonus_winner'] = lookup_winner(y, plain)
    u['no_bonus_hit'] = int(best in plain)
    pred = A @ y[Q]
    u['rho'] = float(np.corrcoef(ordinal(y[U]), ordinal(pred[U]))[0, 1])
    u['r2'] = float(1 - sum((y[U] - pred[U])**2) / sum((y[U] - y[U].mean())**2))
    u['r2_all'] = float(1 - np.linalg.norm(y - X @ np.linalg.lstsq(X, y, rcond=None)[0])**2
                        / np.linalg.norm(y - y.mean())**2)
    return u


def load():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    buf = gzip.decompress((HERE / 'measurements.json.gz').read_bytes())
    assert hashlib.sha256(buf).hexdigest() == EXPECTED
    data = json.loads(buf)
    groups = {k: [enrich(u) for u in data['units'] if u['dataset'] == k]
              for k in ('iWildCam', 'DomainNet', 'Optdigits')}
    cameras, dn, od = groups.values()
    assert [u['target'] for u in cameras] == ['143', '171', '320', '66']
    assert [u['position'] for u in cameras] == [5, 10, 1, 28]
    assert cameras[-1]['unit'] == 'pilot'
    assert len(dn) == 48 and len(od) == 8
    return data, cameras, dn, od


def values(units, name, metric):
    return np.array([u['methods'][name][metric] for u in units])


def curve(units, method):
    return np.sum([[int(u['methods'][FULL]['winner'] in u['methods'][method]['q'][:15 + k])
                    for k in range(11)] for u in units], axis=0)


def subset(units, split):
    return [u for u in units if u['split'] == split]


def permutations(losses, mmd, n=512, seed=20261213):
    """One relabeling per draw is shared by all 48 validation grids.

    Relabeling the source columns changes lexical tie breaks. Under the new
    labels the same design Q indexes different original triples. No test scores
    enter either the permutations or the comparisons. No order is selected.
    """
    rng = np.random.default_rng(seed)
    full = losses.argmin(axis=1)
    result = []
    for _ in range(n):
        p = rng.permutation(15)
        perm = LOOKUP[tuple(np.sort(p[TRIPLE], axis=1).T)]
        assert np.array_equal(np.sort(perm), ID)
        first = perm[Q]
        selected = perm[rank(losses[:, first])[:, :10]]
        control = mmd[~np.isin(mmd, first)].reshape(len(full), -1)[:, :10]
        base = np.isin(full, first)
        def count(q):
            return int(np.sum(base | (q == full[:, None]).any(1)))
        result.append([int(sum(base)), count(selected), count(control)])
    return np.array(result)


def rank_bins(units, bins=20):
    """Pool within-configuration ranks, assigning 22 triples to each bin."""
    yy = np.asarray([u['validation'] for u in units])
    observed = np.stack([ordinal(y[U]) for y in yy])
    prediction = (yy[:, Q] @ A.T)[:, U]
    order = prediction.argsort(axis=1, kind='stable')
    ordered = np.take_along_axis(observed, order, axis=1)
    ranks = ordered.reshape(len(units), bins, 440 // bins)
    quantiles = np.percentile(ranks, [25, 50, 75], axis=(0, 2))
    return np.arange(1, 441).reshape(bins, -1).mean(axis=1), quantiles


def association_test(units, seed=20261117):
    """Post-hoc regression across held-out *triples* using all validation grids.

    Each fit uses 364 responses. This diagnostic is unavailable to the 25-fit
    selection procedure and never changes its recommendations.
    """
    y = np.asarray([u['validation'] for u in units]).T
    folds = np.array_split(np.random.default_rng(seed).permutation(455), 5)
    pairs = np.array(list(combinations(range(15), 2)))
    pair_matrix = X[:, pairs[:, 0]] * X[:, pairs[:, 1]]
    r2 = {}
    for name, design in [('additive15', X), ('pair105', pair_matrix)]:
        pred = np.empty_like(y)
        for test in folds:
            fit = np.setdiff1d(ID, test)
            coef = np.linalg.lstsq(design[fit], y[fit], rcond=None)[0]
            pred[test] = design[test] @ coef
        r2[name] = 1 - np.sum((pred-y)**2, axis=0) / np.sum((y-y.mean(axis=0))**2, axis=0)
    return r2


def ridge_summary(data):
    for key in ('uncalibrated_fixed', 'calibrated_fixed', 'calibrated_tuned'):
        rows = [u for u in data['ridge'] if u['arm'] == key]
        assert len(rows) == 30
        hits = [int(sum(values(rows, k, 'winner') == values(rows, FULL, 'winner'))) for k in (MC, FB, SEQ)]
        score = [values(rows, k, 'brier').mean() for k in (MC, FB, SEQ, FULL)]
        yield key, int(values(rows, FB, 'fits')[0]), hits, score


def scores_for_batch(queried, losses, bonus=.001):
    """Only observed results enter the estimated effects and selection score."""
    rows = X[queried]
    assert len(queried) == len(losses) and len(set(queried)) == len(queried)
    coef = np.linalg.lstsq(rows, losses, rcond=None)[0]
    h = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(rows.T @ rows), X.T), axis=0)
    prediction = X @ coef
    score = np.round(prediction - bonus * h, 12)
    score[queried] = np.inf
    return coef, prediction, np.argsort(score, kind='stable')[:len(X)-len(queried)]


def schedule(reveal, rounds, extra=10):
    """After 15 predetermined queries, split the remaining slots into equal rounds."""
    assert 0 < rounds <= extra <= len(U) and extra % rounds == 0
    q = Q.tolist()
    observed = list(reveal(q))
    for _ in range(rounds):
        order = scores_for_batch(q, observed)[2]
        block = order[:extra//rounds].tolist()
        observed.extend(reveal(block))
        q.extend(block)
    assert len(q) == len(set(q)) == len(observed) == len(Q) + extra
    return q


def budget_audit(units):
    """Rankings for larger budgets. No use of held-out labels or test predictions."""
    rows = []
    for budget in (20, 25, 50, 100):
        cases = []
        extra = budget - len(Q)
        for u in units:
            y = np.array(u['validation'])
            def reveal(idx):
                return y[idx].tolist()
            qa, qb = [schedule(reveal, n, extra) for n in (1, extra)]
            wa, wb = (lookup_winner(y, q) for q in (qa, qb))
            best = int(y.argmin())
            cases.append([set(qa) != set(qb), wa == wb, wa == wb and wa not in Q,
                          wa == best, wb == best, y[wa] < y[wb], y[wb] < y[wa]])
        rows.append([budget, *np.sum(cases, axis=0).tolist()])
    return rows


def mixed_completion(observed, mmd, slots):
    """One ranking, varying how many slots it controls. Fill by fixed MMD."""
    assert len(observed) == 15 and 0 <= slots <= 10
    prefix = Q.tolist() + rank(observed)[:slots].tolist()
    rest = [j for j in mmd if j not in prefix][:10-slots]
    q = prefix + rest
    assert len(set(q)) == len(q) == 25
    return q


def replay_feedback(units):
    """Retrospective comparisons use validation grids only. No new test scores."""
    first, rounds, sets, paths = [], [], [], []
    for u in units:
        y = np.array(u['validation'])
        def reveal(indices):
            return y[indices].tolist()
        m = u['methods']
        q1, q10 = (m[k]['q'] for k in (FB, SEQ))
        choices = [mixed_completion(y[Q], m[MMD]['q'], k) for k in range(11)]
        assert choices[0] == m[MC]['q'] and choices[-1] == q1
        scans = [schedule(reveal, r) for r in (1, 2, 5, 10)]
        assert scans[0] == q1 and scans[-1] == q10
        winner = int(y.argmin())
        first.append([winner in q for q in choices])
        rounds.append([winner in q for q in scans])
        tails = [set(q[15:]) for q in (q1, q10)]
        sets.append([len(tails[0] & tails[1]), lookup_winner(y, q1) == lookup_winner(y, q10)])
        paths.append([lookup_winner(y, q) for q in scans])
    return (np.array(first, int), np.array(rounds, int), np.array(sets, int),
            np.array(paths, int))


def source_code(j):
    return ''.join(chr(ord('A') + i) for i in TRIPLE[j])


def site_example(u):
    """The first recommendation and the counterfactual next choice at site 171."""
    assert u['target'] == '171'
    y = np.array(u['validation'])
    beta, pred, before = scores_for_batch(Q, y[Q])
    first = int(before[0])
    q = Q.tolist() + [first]
    beta16, pred16, after = scores_for_batch(q, y[q])
    assert list(before[:10]) == u['methods'][FB]['q'][15:]
    assert [first, int(after[0])] == u['methods'][SEQ]['q'][15:17]
    return beta, pred, before, beta16, pred16, after


def report(cams, dn, od):
    width, rounds, pairs, _ = replay_feedback(dn)
    print('Validation replay. Hits by feedback slots 0-10:', width.sum(0).tolist())
    print('Hits by feedback rounds 1,2,5,10:', rounds.sum(0).tolist())
    print('Pairwise joint schedule hits:', rounds.T @ rounds)
    print('Changed sets, same winners, mean overlap:', sum(pairs[:, 0] < 10),
          sum(pairs[:, 1]), pairs[:, 0].mean())
    b, p, r, b1, p1, r1 = site_example(cams[1])
    print('Same-budget checks, DomainNet:',budget_audit(dn))
    print('Same-budget checks, Optdigits PC1:',budget_audit(subset(od, 'pc1')))
    print('Site 171, initial and revised top two:',
          [source_code(j) for j in r[:2]], [source_code(j) for j in r1[:2]])
    for units in (cams[:3], cams[3:], dn, subset(dn, 'hash'), subset(dn, 'pc1'),
                  subset(od, 'hash'), subset(od, 'pc1')):
        print(units[0]['dataset'], len(units), units[0]['split'] if len(units) != 48 else 'all')
        print('method    hits   validation gap   held-out Brier    accuracy')
        for name in units[0]['methods']:
            hits = values(units, name, 'hit').sum()
            metrics = [values(units, name, k).mean() for k in ('gap', 'brier', 'accuracy')]
            print(name, hits, *(f'{v:.8f}' for v in metrics))
        print('gain = shared MMD minus feedback', f"{mean(u['gain'] for u in units):.8f}")
        print('no bonus: hits, unchanged winners', sum(u['no_bonus_hit'] for u in units),
              sum(u['no_bonus_winner'] == u['methods'][FB]['winner'] for u in units))
        print('rank correlation, predictive R2, all-candidate R2',
              *(f'{mean(u[k] for u in units):.6f}' for k in ('rho', 'r2', 'r2_all')))
        for name in (FB, MC, SEQ):
            print('coverage', name, curve(units, name).tolist())
    for u in cams:
        print('Site', u['target'], u['position'], u['shortlist'], 'gap', u['methods'][FB]['gap'])
    print('Triples missing a digit class', [(u['split'],u['missing_classes']) for u in od])
    print('Paired domain gains by split')
    for target in sorted({u['target'] for u in dn}):
        rows = [u for u in dn if u['target'] == target]
        print(target, *(f"{mean(u['gain'] for u in subset(rows, s)):.8f}" for s in ('hash', 'pc1')))
    for w, sample in ((2, cams[:3]), (1, dn), (4, dn)):
        key = 'seconds' + str(w)
        print('Mean of per-unit medians', w, 'workers')
        for name in sample[0]['methods']:
            secs = [u['methods'][name][key] for u in sample if key in u['methods'][name]]
            if secs:
                print(name, f'{mean(secs):.6f}', 'n =', len(secs))


if __name__ == '__main__':
    data, cams, dn, od = load()
    report(cams, dn, od)
    s = permutations(np.array([d['validation'] for d in dn]), np.array([d['mmd'] for d in dn]))
    for units in (dn, od):
        for split in ('hash', 'pc1'):
            sample = subset(units, split)
            results = association_test(sample)
            print('Cross-validated R2', units[0]['dataset'], split, {k: float(v.mean()) for k, v in results.items()})
    for key, fits, hits, avg in ridge_summary(data):
        print(key, fits, hits, np.round(avg, 7))
    print('Source permutations (initial, feedback, matched MMD)')
    print(np.percentile(s, [0, 25, 50, 75, 100], axis=0))
    print('Seconds from images', data['cold'], 'camera features', data['common_seconds'])
