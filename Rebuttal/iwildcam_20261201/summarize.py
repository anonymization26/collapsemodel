"""Summarize an already audited, locked iWildCam cohort. Never selects new models."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

METHODS = ("mmd25", "init_mmd25", "batch25", "sequential25", "d_recommend25", "full455")
TOL = .005


def load(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def save(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def write_json(path, content):
    save(path, json.dumps(content, indent=2, allow_nan=False) + "\n")


def station(results, features, unit, camera, inventory_hash):
    out, data = results / unit, features / "units" / unit
    audit = load(out / "audit.json")
    lock = load(out / "selection_lock.json")
    meta = load(data / "manifest.json")
    check(out / "selection_lock.json", audit["selection_lock_sha256"])
    check(data / "manifest.json", lock["manifest_sha256"])
    if (meta["inventory_sha256"] != inventory_hash or meta["unit"] != unit or meta["target_station"] != camera
            or meta["test_sha256"] != audit["test_sha256"] or meta["selection_sha256"] != lock["selection_sha256"]):
        raise ValueError(f"Inventory/identity mismatch: {unit}")
    for file, expected in lock["files"].items():
        check(out / file, expected)
    check(out / "outcomes.csv", audit["outcomes_sha256"])
    o = rows(out / "outcomes.csv")
    timing = rows(out / "timing_workers2.csv")
    expected = {(m, i) for m in METHODS for i in range(3)}
    if (sorted(r["method"] for r in o) != sorted(METHODS) or len(timing) != 18
            or {(r["method"], int(r["repeat"])) for r in timing} != expected):
        raise ValueError(f"Incomplete outcome or timing table: {unit}")
    if any(r["unit"] != unit or int(r["fits"]) != (455 if r["method"] == "full455" else 25) for r in o + timing):
        raise ValueError(f"Wrong unit or budget in table: {unit}")
    if any(int(r["workers"]) != 2 or not 0 < float(r["resident_feature_decision_seconds"]) < math.inf for r in timing):
        raise ValueError(f"Invalid timing: {unit}")
    metrics = {r["method"]: {k: float(r[k]) for k in ("brier", "accuracy", "unseen_class_test_fraction")} for r in o}
    if not all(math.isfinite(v) for m in metrics.values() for v in m.values()):
        raise ValueError(f"Nonfinite score in {unit}")
    med = {m: median(float(r["resident_feature_decision_seconds"]) for r in timing if r["method"] == m) for m in METHODS}
    b = {m: metrics[m]["brier"] for m in METHODS}
    return dict(unit=unit, camera=camera, scores=metrics, median_seconds=med,
                gain_shared_mmd=b["init_mmd25"]-b["batch25"], gain_direct_mmd=b["mmd25"]-b["batch25"],
                batch_minus_sequential=b["batch25"]-b["sequential25"], gap_full=b["batch25"]-b["full455"],
                hashes={p: digest(out / p) for p in ("selection_lock.json", "audit.json", "timing_workers2.csv", "outcomes.csv")})


def summarize(results, features):
    inv_hash = digest(features / "inventory.json")
    inventory = load(features / "inventory.json")
    profile = load(features / "extraction_profile.json")
    if profile["inventory_sha256"] != inv_hash:
        raise ValueError("Feature timing was collected on a different inventory")
    statuses = [station(results, features, u, c, inv_hash) for u, c in inventory["target_stations"].items()]
    confirmed = [s for s in statuses if s["unit"].startswith("confirm")]
    if not confirmed or not any(s["unit"] == "pilot" for s in statuses):
        raise ValueError("Need an identified pilot and at least one frozen confirmation station")
    if len({s["camera"] for s in statuses}) != len(statuses):
        raise ValueError("Repeated target station")
    positive = sum(s["gain_shared_mmd"] > 0 for s in confirmed)
    g = mean(s["gain_shared_mmd"] for s in confirmed)
    worst = max(s["gap_full"] for s in confirmed)
    passed = len(confirmed) >= 3 and positive >= 2 and g >= TOL and worst <= TOL
    if passed:
        action = "stop_quality_gate_met"
    elif positive == 0 or len(confirmed) < 3:
        action = "stop_no_positive_sites_or_insufficient_confirmation"
    else:
        action = "one_validation_only_coverage_analysis_then_stop"
    seconds = {m: mean(s["median_seconds"][m] for s in confirmed) for m in METHODS}
    decision = dict(action=action, quality_gate=passed, confirmation_n=len(confirmed), improved_vs_shared_mmd=positive,
                    mean_gain_shared_mmd=g, mean_gain_direct_mmd=mean(s["gain_direct_mmd"] for s in confirmed),
                    worst_gap_vs_full=worst, mean_gap_vs_full=mean(s["gap_full"] for s in confirmed),
                    mean_batch_minus_sequential=mean(s["batch_minus_sequential"] for s in confirmed),
                    improved_vs_direct_mmd=sum(s["gain_direct_mmd"] > 0 for s in confirmed),
                    count_gap_full_gt_005=sum(s["gap_full"] > TOL for s in confirmed),
                    resident_means_of_station_medians=seconds,
                    batch_faster_than_full_on_average=seconds["batch25"] < seconds["full455"],
                    batch_faster_than_shared_mmd_on_average=seconds["batch25"] < seconds["init_mmd25"],
                    common_feature_measurement=profile, inventory_sha256=inv_hash, stations=statuses)
    coverage = results / "Coverage.md"
    old = results / "decision.json"
    if action == "one_validation_only_coverage_analysis_then_stop" and old.is_file():
        previous = load(old)
        if previous.get("action") == "stop_after_coverage" and previous["stations"] == statuses:
            check(coverage, previous["coverage_sha256"])
            decision.update(action="stop_after_coverage", coverage_sha256=previous["coverage_sha256"])
    lines = ["# iWildCam 实验结果", "",
             f"确认站点 {len(confirmed)} 个。两批反馈相对同前缀 MMD 降低测试 Brier 的站点数 {positive}；平均降低 {g:.6f}。"
             f"相对直接 MMD 的平均降低为 {decision['mean_gain_direct_mmd']:.6f}。最差站点相对穷举选型的差为 {worst:+.6f}。",
             f"预设质量判据：{'通过' if passed else '未通过'}。决策：{decision['action']}。", "",
             "以下为各站点等权汇总，时间为两名 CPU worker 的三次缓存特征决策时间中位数。", "",
             "| 策略 | 实际拟合数 | 确认站平均测试 Brier | 平均准确率 | 站点中位时间均值（秒） |",
             "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        lines.append(f"| {m} | {455 if m == 'full455' else 25} | {mean(s['scores'][m]['brier'] for s in confirmed):.6f} | "
                     f"{mean(s['scores'][m]['accuracy'] for s in confirmed):.4f} | {seconds[m]:.3f} |")
    lines.extend(["", "| 站点 | 两批测试 Brier | 相对同前缀 MMD 的收益 | 相对直接 MMD 的收益 | 相对穷举的差 | 两批赢家未覆盖的测试类别样本占比 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for s in sorted(statuses, key=lambda s: (s["unit"] == "pilot", s["unit"])):
        label = "（技术试点，单列）" if s["unit"] == "pilot" else ""
        lines.append(f"| {s['unit']} / {s['camera']}{label} | {s['scores']['batch25']['brier']:.6f} | {s['gain_shared_mmd']:+.6f} | "
                     f"{s['gain_direct_mmd']:+.6f} | {s['gap_full']:+.6f} | {s['scores']['batch25']['unseen_class_test_fraction']:.3f} |")
    lines += ["", f"共同特征提取实测 {profile['seconds']:.2f} 秒，{profile['frames']} 帧，设备 {profile['device_name']}。"
              "该步骤由各策略共用；缓存选型计时不含图像特征提取。", "",
              "每个站点的 outcomes.csv 和 timing_workers2.csv 为原始结果，decision.json 记录锁、原始表哈希、设备和全部站点指标。"]
    if decision["action"] == "stop_after_coverage":
        lines.append("一次探索性验证分层已完成，详见 Coverage.md，本方向已停止。")
    save(results / "Summary.md", "\n".join(lines) + "\n")
    write_json(old, decision)
    print(decision["action"], "quality_gate =", passed, flush=True)


def coverage(results):
    import numpy as np
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fresh_20261117"))
    from itertools import combinations
    from policies import design_basis

    dec = load(results / "decision.json")
    if dec["action"] == "stop_after_coverage":
        check(results / "Coverage.md", dec["coverage_sha256"])
        return
    if dec["action"] != "one_validation_only_coverage_analysis_then_stop":
        raise ValueError("The frozen decision does not schedule this diagnostic")
    design, prefix = design_basis(list(combinations(range(15), 3)), 15)
    lines = ["# 一次性类别覆盖分析", "", "仅使用已冻结的候选验证表。在前 15 个候选上估计可加模型，剩下 440 个按候选训练类别数分层。"
             "每个站点单列。类别数与损失的关联仅作描述。", "",
             "| 确认站 | 训练类别数 | 候选数 | 平均验证 Brier | 留出加性预测 RMSE |", "|---|---|---:|---:|---:|"]
    for s in dec["stations"]:
        if not s["unit"].startswith("confirm"):
            continue
        out = results / s["unit"]
        check(out / "selection_lock.json", s["hashes"]["selection_lock.json"])
        path = out / "candidate_validation.csv"
        check(path, load(out / "selection_lock.json")["files"][path.name])
        arr = sorted(rows(path), key=lambda r: int(r["candidate"]))
        if [int(r["candidate"]) for r in arr] != list(range(455)):
            raise ValueError("Invalid validation table")
        obs = np.array([float(r["validation_brier"]) for r in arr])
        cls = np.array([int(r["class_count"]) for r in arr])
        coef = np.linalg.lstsq(design[prefix], obs[prefix], rcond=None)[0]
        err = design @ coef - obs
        held = ~np.isin(np.arange(455), prefix)
        for lo, hi in ((1, 1), (2, 4), (5, 9), (10, 19), (20, np.inf)):
            mask = held & (lo <= cls) & (cls <= hi)
            if mask.any():
                label = f"{lo}+" if hi == np.inf else f"{lo}–{hi}"
                lines.append(f"| {s['unit']} | {label} | {mask.sum()} | {obs[mask].mean():.6f} | {np.sqrt(np.mean(err[mask]**2)):.6f} |")
    save(results / "Coverage.md", "\n".join(lines) + "\n")
    dec.update(action="stop_after_coverage", coverage_sha256=digest(results / "Coverage.md"))
    write_json(results / "decision.json", dec)
    summary = results / "Summary.md"
    save(summary, summary.read_text().replace("one_validation_only_coverage_analysis_then_stop", "stop_after_coverage").rstrip()
         + "\n\n一次探索性验证分层已完成，详见 Coverage.md，本方向已停止。\n")
    print("stop_after_coverage", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--features", type=Path)
    p.add_argument("--coverage", action="store_true", help="Optional one-off validation-only diagnostic")
    args = p.parse_args()
    if args.coverage:
        coverage(args.results)
    elif args.features:
        summarize(args.results, args.features)
    else:
        p.error("--features is required for primary summary")
