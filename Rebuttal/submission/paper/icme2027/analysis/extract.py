"""Validate archived result links and export the anonymous numeric inputs.

Optional archive-side step. The paper and all figures build from the included
snapshot without access to the raw images, fitted weights, or training logs.
"""
import csv
import gzip
import io
import zipfile
from itertools import combinations
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3]
FRESH = ROOT / 'runs/fresh-20261117'
LINEAR = ROOT / 'runs/linear-bai-20261117'
CAM = ROOT / 'iwildcam_20261201/results'
METHODS = ['mmd25', 'init_mmd25', 'batch25', 'sequential25', 'full455']


def read(f):
    return json.loads(f.read_text())


def rows(f):
    with f.open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify(f, expected):
    assert hashlib.sha256(f.read_bytes()).hexdigest() == expected, f


def linked(d, camera=False, linear=False):
    audit = read(d / 'audit.json')
    lock = read(d / 'selection_lock.json')
    verify(d / 'outcomes.csv', audit['outcomes' if linear else 'outcomes_sha256'])
    verify(d / 'selection_lock.json', audit['selection_lock_sha256' if camera else 'selection_lock'])
    verify(d / 'decisions.json', lock['files']['decisions.json'] if camera else lock['decisions'])
    if camera:
        verify(d / 'candidate_validation.csv', lock['files']['candidate_validation.csv'])
        verify(CAM / 'artifacts/units' / d.name / 'manifest.json', lock['manifest_sha256'])
    if linear:
        verify(FRESH / d.name / 'selection_lock.json', audit['old_lock'])
    return read(d / 'decisions.json'), rows(d / 'outcomes.csv')


def check_choice(trace, audit, val):
    query = trace['queries']
    j = int(audit['winner'])
    n = 455 if trace['method'] == 'full455' else 15 if trace['method'] == 'initial15' else 25
    assert len(set(query)) == len(query) == n
    assert j == trace['winner'] == min(query, key=lambda i: (val[i], i))
    np.testing.assert_allclose(val[query], trace['observed'], rtol=0, atol=1e-12)
    result = dict(winner=j, brier=float(audit['brier']), accuracy=float(audit['accuracy']))
    if n != 455:
        result['q'] = query
    if 'unseen_class_test_fraction' in audit:
        assert int(audit['test_n']) == 48
        result['unseen'] = round(48 * float(audit['unseen_class_test_fraction']))
    return result


def timing(f, method, workers, winner, key='seconds'):
    sel = [r for r in rows(f) if r['method'] == method and int(r['workers']) == workers]
    assert len(sel) == 3
    assert all(int(r.get('winner', winner)) == winner for r in sel)
    return median(float(r[key]) for r in sel)


def digit_coverage(meta):
    f = FRESH / 'data_provenance/optdigits.zip'
    verify(f, meta['archive_sha256'])
    with zipfile.ZipFile(f) as z:
        train = np.loadtxt(io.BytesIO(z.read('optdigits.tra')), delimiter=',')
    train = train[meta['source_rows']]
    x, y = train[:, :-1] / 16, train[:, -1].astype(int)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    if meta['construction'] == 'pc1':
        v = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2][0]
        if v[np.argmax(abs(v))] < 0:
            v = -v
        y = y[np.argsort(x @ v, kind='stable')]
    present = np.eye(10, dtype=bool)[y].reshape(15, 200, 10).any(axis=1)
    triples = np.array(list(combinations(range(15), 3)))
    count = present[triples].any(axis=1).sum(axis=1)
    return int(sum(count < 10))


def package(d, camera=None):
    raw, scores = linked(d, camera is not None)
    traces = raw if camera else raw['decisions']
    val = np.array(next(t['observed'] for t in traces if t['method'] == 'full455'))
    assert val.shape == (455,) and np.all(np.isfinite(val))
    assert sum(val == min(val)) == 1
    out = {'unit': d.name, 'validation': val.tolist(), 'methods': {}}
    methods = out['methods']
    names = METHODS + (['d_recommend25'] if camera else ['initial15'])
    for name in names:
        trace = next(v for v in traces if v['method'] == name)
        audit = next(v for v in scores if v['method'] == name)
        methods[name] = check_choice(trace, audit, val)
        if d.name.startswith('domainnet_') and name in ('batch25', 'init_mmd25', 'sequential25', 'full455'):
            methods[name]['nll'] = float(audit['nll'])
    if camera:
        out.update(dataset='iWildCam', target=camera['camera'], split='camera')
        for name, expected in camera['hashes'].items():
            verify(d / name, expected)
        cv = rows(d / 'candidate_validation.csv')
        assert [int(r['candidate']) for r in cv] == list(range(455))
        np.testing.assert_allclose(val, [float(r['validation_brier']) for r in cv], atol=1e-12, rtol=0)
        out['class_counts'] = [int(r['class_count']) for r in cv]
        for name in names:
            m = methods[name]
            m['seconds2'] = timing(d / 'timing_workers2.csv', name, 2, m['winner'],
                                    'resident_feature_decision_seconds')
            assert m['seconds2'] == camera['median_seconds'][name]
            assert m['brier'] == camera['scores'][name]['brier']
    else:
        meta = raw['meta']
        dn = d.name.startswith('domainnet_')
        out.update(dataset='DomainNet' if dn else 'Optdigits', target=meta.get('target', 'digits'),
                   split=meta['construction'], seed=meta['seed'], mmd=raw['rankings']['mmd'])
        roles = [meta['target_' + k + '_rows'] for k in ('screen', 'validation', 'test')]
        assert list(map(len, roles)) == ([512, 1024, 2048] if dn else [256, 512, 1029])
        assert len(set().union(*roles)) == sum(map(len, roles))
        if dn:
            assert meta['dimension'] == 128 and meta['classes'] == 100
            assert len(meta['source_global_rows']) == 7680
            assert not set(meta['source_global_rows']).intersection(set().union(*roles))
            if meta['seed'] == 20261117 and out['split'] == 'hash':
                for name in ('batch25', 'full455', 'mmd25', 'sequential25'):
                    m = methods[name]
                    for w in (1, 4):
                        m['seconds' + str(w)] = timing(d / 'timing.csv', name, w, m['winner'])
            lin, lin_scores = linked(LINEAR / d.name, linear=True)
            for name in ('d', 'lingape_0.001'):
                def keep(r):
                    return r['method'] == name and r['finish'] == 'recommend' and int(r['budget']) == 25
                trace = next(r for r in lin['decisions'] if keep(r))
                audit = next(r for r in lin_scores if keep(r) and r['comparison'] == 'standard')
                assert int(audit['unique_fits']) == 25
                methods[name + '_recommend25'] = check_choice(trace, audit, val)
        else:
            assert len(meta['source_rows']) == 3000
            out['missing_classes'] = digit_coverage(meta)
        rr = sorted([r for r in scores if r['method'] == 'init_random25'], key=lambda r: int(r['repeat']))
        tr = sorted([t for t in traces if t['method'] == 'init_random25'], key=lambda r: int(r['repeat']))
        assert len(rr) == len(tr) == 20
        out['random'] = [check_choice(t, r, val) for t, r in zip(tr, rr)]
    return out



def ridge_units():
    out = []
    for d in sorted(FRESH.glob('ridge_domainnet_*_hash_d*_20261117')):
        if not d.is_dir():
            continue
        raw, scores = linked(d)
        lock = read(d / 'selection_lock.json')
        verify(d / 'freeze.json', lock['freeze'])
        setup = read(d / 'freeze.json')
        assert setup['lambdas'] == [.1, 1., 10.]
        np.testing.assert_allclose(setup['temperatures'], np.geomspace(.01, 100, 81))
        unit = d.name.removeprefix('ridge_')
        for arm in ('uncalibrated_fixed', 'calibrated_fixed', 'calibrated_tuned'):
            def choose(src, method):
                return next(r for r in src if r['arm'] == arm and r['method'] == method)
            val = np.array(choose(raw['decisions'], 'full455')['observed'])
            assert len(val) == 455
            methods = {}
            for name in ('batch25', 'init_mmd25', 'sequential25', 'full455'):
                trace = choose(raw['decisions'], name)
                score = choose(scores, name)
                assert score['unit'] == unit
                assert int(score['fits']) == len(trace['queries']) * (3 if arm == 'calibrated_tuned' else 1)
                methods[name] = check_choice(trace, score, val)
                methods[name]['fits'] = int(score['fits'])
            out.append(dict(unit=unit, arm=arm, methods=methods))
    assert len(out) == 90
    return out


def main():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    decision = read(CAM / 'decision.json')
    verify(CAM / 'artifacts/inventory.json', decision['inventory_sha256'])
    inv = read(CAM / 'artifacts/inventory.json')
    rec = inv['records']
    assert len({r['sequence'] for r in rec}) == len({r['filename'] for r in rec}) == len(rec) == 1824
    assert len(set(inv['source_stations'])) == 15
    assert set(inv['target_stations'].values()).isdisjoint(inv['source_stations'])
    assert Counter(r['station'] for r in rec if r['split'] == 'train') == {s: 96 for s in inv['source_stations']}
    for unit, site in inv['target_stations'].items():
        assert Counter(r['role'] for r in rec if r['split'] == 'val' and r['unit'] == unit
                       and r['station'] == site) == {'screen': 16, 'validation': 32, 'test': 48}
    units = [package(CAM / cam['unit'], cam) for cam in decision['stations']]
    for pattern in ('domainnet_*_d128_*', 'optdigits_*'):
        units.extend(package(d) for d in sorted(FRESH.glob(pattern)) if d.is_dir())
    assert Counter(u['dataset'] for u in units) == {'DomainNet': 48, 'iWildCam': 4, 'Optdigits': 8}
    cold = {}
    for method in ('batch25', 'sequential25', 'full455'):
        f = read(FRESH / ('cold_' + method + '.json'))
        assert f['images'] == 8704 and f['workers'] == 1
        cold[method] = f['total_seconds']
    record = dict(sources=inv['source_stations'], units=units, cold=cold, ridge=ridge_units(),
                  common_seconds=decision['common_feature_measurement']['seconds'])
    data = json.dumps(record, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()
    target = HERE / 'measurements.json.gz'
    target.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    print(f'{len(units)} units verified. Uncompressed SHA-256: {hashlib.sha256(data).hexdigest()}')


if __name__ == '__main__':
    main()
