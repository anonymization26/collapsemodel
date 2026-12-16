"""Single-station, budget-matched iWildCam experiment on frozen image features."""
import argparse
import csv
import fcntl
import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent / "fresh_20261117"
LINEAR = HERE.parent / "linear_bai_20261117"
sys.path.insert(0, str(FRESH))
sys.path.insert(0, str(LINEAR))
from run_fresh import metrics, model_fit, probability, sha
from policies import design_basis
from linear_policies import MEMBERS, X, adaptive_pick, argmin, static_sequence


METHODS = ("mmd25", "init_mmd25", "batch25", "sequential25", "d_recommend25", "full455")


def digest_sources():
    files = [Path(__file__), FRESH / "run_fresh.py", FRESH / "policies.py", LINEAR / "linear_policies.py"]
    return {path.name: sha(path) for path in files}


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_table(path, rows):
    with path.with_suffix(".tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def features_and_labels(x, y, classes):
    if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite feature matrix")
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= classes:
        raise ValueError("Inconsistent labels or class vocabulary")


def load_unit(unit):
    meta = read_json(unit / "manifest.json")
    if sha(unit / "selection.npz") != meta["selection_sha256"]:
        raise ValueError("Selection data differs from its manifest")
    with np.load(unit / "selection.npz", allow_pickle=False) as z:
        d = {key: z[key] for key in ("source_x", "source_y", "blocks", "screen_x", "validation_x", "validation_y")}
    classes = int(meta["classes"])
    for x_key, y_key in (("source_x", "source_y"), ("validation_x", "validation_y")):
        features_and_labels(d[x_key], d[y_key], classes)
    blocks = d["blocks"]
    if blocks.ndim != 2 or blocks.shape[0] != 15 or not blocks.shape[1] or blocks.dtype.kind not in "iu":
        raise ValueError("Expected 15 equal-sized nonempty source pools")
    if not np.array_equal(np.sort(blocks.ravel()), np.arange(len(d["source_x"]))):
        raise ValueError("Source pools must partition the source records exactly")
    if any(d[key].ndim != 2 or d[key].shape[1] != d["source_x"].shape[1] for key in ("screen_x", "validation_x")):
        raise ValueError("Inconsistent feature dimensions")
    if not len(d["screen_x"]) or not np.isfinite(d["screen_x"]).all():
        raise ValueError("Missing unlabeled target sample")
    return meta, d


def fit_candidate(d, classes, j):
    rows = d["blocks"][list(MEMBERS[j])].ravel()
    labels = d["source_y"][rows]
    if np.all(labels == labels[0]):
        weights = np.zeros((d["source_x"].shape[1], classes))
        present = np.arange(classes) == labels[0]
    else:
        weights, present = model_fit(d["source_x"][rows], labels, classes)
    probs = probability(d["validation_x"], weights, present)
    return metrics(probs, d["validation_y"])["brier"], weights, present


def mmd_order(d):
    source, screen, blocks = d["source_x"], d["screen_x"], d["blocks"]
    moment = screen.T @ screen / len(screen)
    grams = [source[rows].T @ source[rows] for rows in blocks]
    n = 3 * blocks.shape[1]
    distance = [np.sum(((grams[a] + grams[b] + grams[c]) / n - moment) ** 2)
                for a, b, c in MEMBERS]
    return np.argsort(distance, kind="stable").tolist()


def run(method, d, evaluate):
    """evaluate only reveals losses of its requested batch, in request order."""
    query_ids, losses = [], []

    def query(indices):
        ids = [int(j) for j in indices]
        if len(set(query_ids + ids)) != len(query_ids) + len(ids):
            raise ValueError("Repeated fit")
        observed = list(evaluate(ids))
        if len(observed) != len(ids) or not np.isfinite(observed).all():
            raise ValueError("Missing validation score")
        query_ids.extend(ids)
        losses.extend(float(v) for v in observed)

    if method == "full455":
        query(range(len(MEMBERS)))
    elif method == "mmd25":
        query(mmd_order(d)[:25])
    elif method == "d_recommend25":
        query(static_sequence("d", 24))
        estimate = np.linalg.lstsq(X[query_ids], losses, rcond=None)[0]
        query([argmin(X @ estimate, query_ids)])
    else:
        design, prefix = design_basis(MEMBERS, 15)
        query(prefix)
        if method == "init_mmd25":
            query([j for j in mmd_order(d) if j not in prefix][:10])
        elif method == "batch25":
            z = design[prefix]
            beta = np.linalg.lstsq(z, losses, rcond=None)[0]
            leverage = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(z.T @ z), design.T), axis=0)
            scores = np.round(design @ beta - .001 * leverage, 12)
            scores[prefix] = np.inf
            query(np.argsort(scores, kind="stable")[:10])
        elif method == "sequential25":
            while len(query_ids) < 25:
                query([adaptive_pick(query_ids, losses, "seq")])
        else:
            raise ValueError(method)
    expected = 455 if method == "full455" else 25
    if len(query_ids) != expected:
        raise ValueError("Budget violation")
    k = min(range(expected), key=lambda i: (losses[i], query_ids[i]))
    return dict(method=method, fits=expected, queries=query_ids, observed=losses,
                winner=query_ids[k], validation_brier=losses[k])


def verified_lock(unit, out):
    lock = read_json(out / "selection_lock.json")
    if sha(unit / "manifest.json") != lock["manifest_sha256"] or lock["sources"] != digest_sources():
        raise ValueError("Locked inputs or implementation changed. Preserve the locked results.")
    for name, digest in lock["files"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Locked artifact differs: {name}")
    return lock


def select(unit, out):
    if (out / "selection_lock.json").exists():
        verified_lock(unit, out)
        print("ALREADY LOCKED", unit.name)
        return
    meta, d = load_unit(unit)
    classes = int(meta["classes"])
    models = []
    costs = []
    for j, combination in enumerate(MEMBERS):
        start = perf_counter()
        models.append(fit_candidate(d, classes, j))
        costs.append(dict(candidate=j, pools=",".join(map(str, combination)), class_count=int(models[-1][2].sum()),
                          validation_brier=models[-1][0], fit_and_validation_seconds=perf_counter()-start))
        if (j + 1) % 100 == 0:
            print(unit.name, "distinct supervised fits", j + 1, flush=True)
    # Offline exploration is permitted for this evaluation. Methods only see the queried validation losses.
    decisions = [run(method, d, lambda ids: (models[j][0] for j in ids)) for method in METHODS]
    winners = sorted({o["winner"] for o in decisions})
    np.savez_compressed(out / "winning_models.npz", ids=winners,
                        weights=np.stack([models[j][1] for j in winners]), masks=np.stack([models[j][2] for j in winners]))
    save_json(out / "decisions.json", decisions)
    save_table(out / "candidate_validation.csv", costs)
    files = ("winning_models.npz", "decisions.json", "candidate_validation.csv")
    save_json(out / "selection_lock.json", dict(manifest_sha256=sha(unit / "manifest.json"),
              selection_sha256=meta["selection_sha256"], classes=classes, sources=digest_sources(),
              files={name: sha(out / name) for name in files}, python=platform.python_version(),
              numpy=np.__version__, sklearn=sklearn.__version__, test_opened=False))
    print("LOCKED", unit.name, len(decisions), flush=True)


def audit(unit, out):
    lock = verified_lock(unit, out)
    meta = read_json(unit / "manifest.json")
    if sha(unit / "test.npz") != meta["test_sha256"]:
        raise ValueError("Test archive differs from frozen manifest")
    with np.load(unit / "test.npz", allow_pickle=False) as archive:
        x, y = archive["x"], archive["y"]
    features_and_labels(x, y, lock["classes"])
    with np.load(out / "winning_models.npz", allow_pickle=False) as archive:
        evaluated = {}
        for j, weights, present in zip(archive["ids"], archive["weights"], archive["masks"]):
            scores = metrics(probability(x, weights, present), y)
            evaluated[int(j)] = {**scores, "unseen_class_test_fraction": float((~present[y]).mean())}
    decisions = read_json(out / "decisions.json")
    scores = {o["method"]: evaluated[o["winner"]]["brier"] for o in decisions}
    oracle_val = next(o["validation_brier"] for o in decisions if o["method"] == "full455")
    rows = []
    for o in decisions:
        winner = o["winner"]
        if winner not in o["queries"]:
            raise ValueError("Winner was not actually fitted")
        rows.append(dict(unit=unit.name, method=o["method"], fits=o["fits"], winner=winner,
                         validation_brier=o["validation_brier"], validation_gap_full=o["validation_brier"]-oracle_val,
                         test_n=len(y), **evaluated[winner],
                         gap_full=scores[o["method"]]-scores["full455"],
                         gap_mmd=scores[o["method"]]-scores["mmd25"]))
    save_table(out / "outcomes.csv", rows)
    save_json(out / "audit.json", dict(selection_lock_sha256=sha(out / "selection_lock.json"),
              test_sha256=meta["test_sha256"], tested_winners=len(evaluated), outcomes_sha256=sha(out / "outcomes.csv")))
    print("AUDITED", unit.name, scores, flush=True)


def timing(unit, out, workers, repeats):
    verified_lock(unit, out)
    meta, d = load_unit(unit)
    reference = {o["method"]: o for o in read_json(out / "decisions.json")}
    rows = []
    for repeat in range(repeats):
        offset = repeat % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            start = perf_counter()
            context = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
            with context as executor:
                def compute(j):
                    return fit_candidate(d, int(meta["classes"]), j)[0]

                def evaluate(ids):
                    return executor.map(compute, ids) if executor is not None else map(compute, ids)

                actual = run(method, d, evaluate)
            elapsed = perf_counter() - start
            ref = reference[method]
            if actual["winner"] != ref["winner"] or actual["queries"] != ref["queries"]:
                raise ValueError(f"Timed policy failed to reproduce locked trajectory: {method}")
            np.testing.assert_allclose(actual["observed"], ref["observed"], rtol=0, atol=1e-9)
            rows.append(dict(unit=unit.name, repeat=repeat, workers=workers, method=method, fits=actual["fits"],
                             resident_feature_decision_seconds=elapsed))
            print("TIMED", unit.name, method, workers, round(elapsed, 3), flush=True)
    save_table(out / f"timing_workers{workers}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "audit", "timing"))
    parser.add_argument("--unit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent candidate fits in timing only")
    parser.add_argument("--repeats", type=int, default=3, help="Independent wall-clock timing runs")
    args = parser.parse_args()
    if min(args.workers, args.repeats) < 1:
        parser.error("workers and repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".evaluate.lock").open("a") as guard, threadpool_limits(limits=1):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "select":
            select(args.unit, args.out)
        elif args.phase == "audit":
            audit(args.unit, args.out)
        else:
            timing(args.unit, args.out, args.workers, args.repeats)


if __name__ == "__main__":
    main()
