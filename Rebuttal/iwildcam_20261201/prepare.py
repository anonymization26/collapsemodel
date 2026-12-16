"""Freeze iWildCam v2.0 station units, then extract frozen features before policy evaluation."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261201
CLASSES = 182
POOL_COUNT = 15
TARGETS = ("pilot", "confirm01", "confirm02", "confirm03")
ARCHIVE_BYTES = 11957415473
ARCHIVE_SHA = "05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2"
ARCHIVE_URL = ("https://huggingface.co/datasets/pangwei/wilds-iwildcam/resolve/"
               "78b5e7d858adb01cb5661c7b5f8666a4e91be2cb/iwildcam_v2.0.tar.gz")
METADATA_SHA = "1886a57eddee108aeaabc9d4b79562374baee1b79d37dd782aa1a26a6d4706b6"
ROLE_NAMES = ("screen", "validation", "test")
SPLITS = {"train": 129809, "val": 14961, "test": 42791, "id_val": 7314, "id_test": 8154}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ranked(key, value):
    return hashlib.sha256(f"{SEED}|{key}|{value}".encode()).digest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing frozen content differs: {path}")
        return
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_bytes(raw)
    temp.replace(path)


def read_stations(path):
    # Restrict selection to filenames, camera IDs, sequence IDs and official split.
    # y is read in a separate pass only after the inventory is frozen.
    stations = {"train": defaultdict(dict), "val": defaultdict(dict)}
    counts = Counter()
    observed_files = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            split = r["split"]
            counts[split] += 1
            fn = r["filename"]
            if not fn or Path(fn).name != fn or fn in observed_files:
                raise ValueError(f"Invalid or duplicate filename {fn!r}")
            observed_files.add(fn)
            if split not in stations:
                continue
            cam, seq = r["location_remapped"], r["sequence_remapped"]
            seqs = stations[split][cam]
            if seq not in seqs or ranked("frame", fn) < ranked("frame", seqs[seq]):
                seqs[seq] = fn
    if dict(counts) != SPLITS:
        raise ValueError(f"Expected official WILDS v2.0 split counts; observed {dict(counts)}")
    if set(stations["train"]) & set(stations["val"]):
        raise ValueError("Official train and OOD val share a location")
    return stations, dict(counts)


def freeze(data, out):
    metadata = data / "metadata.csv"
    metadata_hash = sha(metadata)
    if metadata_hash != METADATA_SHA:
        raise ValueError("metadata.csv differs from the WILDS release pinned in ARCHIVE_URL")
    stations, counts = read_stations(metadata)
    for n_source in (96, 64, 48):
        eligible = [cam for cam, seqs in stations["train"].items() if len(seqs) >= n_source]
        if len(eligible) >= POOL_COUNT:
            break
    else:
        raise ValueError("Fewer than 15 eligible natural source sites")
    sources = sorted(eligible, key=lambda cam: ranked("source-station", cam))[:POOL_COUNT]

    for n_screen, n_val, n_test in ((24, 48, 72), (16, 32, 48), (12, 24, 36)):
        eligible = [cam for cam, seqs in stations["val"].items()
                    if len(seqs) >= n_screen + n_val + n_test]
        if len(eligible) >= len(TARGETS):
            break
    else:
        raise ValueError("Fewer than four sufficiently large, distinct official OOD val stations")
    targets = sorted(eligible, key=lambda cam: ranked("target-station", cam))[:len(TARGETS)]
    records = []

    def add(split, cam, seq, role, unit):
        records.append(dict(split=split, station=cam, sequence=seq, role=role, unit=unit,
                            filename=stations[split][cam][seq]))

    for cam in sources:
        seqs = sorted(stations["train"][cam], key=lambda s: ranked(f"source-seq/{cam}", s))
        for seq in seqs[:n_source]:
            add("train", cam, seq, "source", "all")

    for unit, cam in zip(TARGETS, targets):
        seqs = sorted(stations["val"][cam], key=lambda s: ranked(f"target-seq/{cam}", s))
        offset = 0
        for role, n in zip(ROLE_NAMES, (n_screen, n_val, n_test)):
            for seq in seqs[offset:offset + n]:
                add("val", cam, seq, role, unit)
            offset += n

    if len({r["filename"] for r in records}) != len(records):
        raise ValueError("An image appears in two roles")
    if len({r["sequence"] for r in records}) != len(records):
        raise ValueError("A camera burst appears more than once")
    inventory = dict(seed=SEED, dataset="WILDS iWildCam v2.0", target_split="official OOD val",
                     metadata_sha256=metadata_hash, archive_sha256=ARCHIVE_SHA,
                     source_url=ARCHIVE_URL, classes=CLASSES, official_split_counts=counts,
                     source_stations=sources, target_stations=dict(zip(TARGETS, targets)),
                     source_n_per_station=n_source, target_n=dict(zip(ROLE_NAMES, (n_screen, n_val, n_test))),
                     records=records)
    save(out / "inventory.json", inventory)
    print(f"INVENTORY {len(records)} frames, {POOL_COUNT} source cameras × {n_source}, "
          f"target cameras {inventory['target_stations']}, per target {inventory['target_n']}", flush=True)
    return inventory


def copy_member(tar, member, dest):
    if not member.isfile():
        raise ValueError(f"Expected regular file: {member.name}")
    with tar.extractfile(member) as src:
        tmp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
        with tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        tmp.replace(dest)


def stage(archive, data, out):
    """Extract only metadata and selected frames from the pinned official tarball."""
    if archive.stat().st_size != ARCHIVE_BYTES or sha(archive) != ARCHIVE_SHA:
        raise ValueError("Archive verification failed")
    data.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r|gz", bufsize=8*1024*1024) as tar:
        for member in tar:
            if member.name.removeprefix("./") == "metadata.csv":
                copy_member(tar, member, data / "metadata.csv")
                break
        else:
            raise ValueError("metadata.csv missing")
    inventory = freeze(data, out)
    wanted = {r["filename"] for r in inventory["records"]}
    (data / "train").mkdir(exist_ok=True)
    # Re-read from the verified archive; never trust an unrelated partial cache.
    with tarfile.open(archive, mode="r|gz", bufsize=8*1024*1024) as tar:
        for member in tar:
            path = Path(member.name)
            if path.parent == Path("train") and path.name in wanted:
                copy_member(tar, member, data / "train" / path.name)
                wanted.remove(path.name)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"{len(wanted)} selected images missing")
    save(out / "staged.json", {"inventory_sha256": sha(out/"inventory.json"), "archive_sha256": ARCHIVE_SHA})
    print("STAGED verified selected images", flush=True)


def extract(data, out, device, workers, batch_size):
    import numpy as np
    import torch
    import torchvision
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from torchvision.models import resnet50, ResNet50_Weights

    inventory = json.loads((out / "inventory.json").read_text())
    if inventory["metadata_sha256"] != sha(data/"metadata.csv"):
        raise ValueError("Metadata changed after station freeze")
    records = inventory["records"]
    filenames = {r["filename"] for r in records}
    with (data/"metadata.csv").open(newline="", encoding="utf-8-sig") as f:
        labels = {r["filename"]: int(r["y"]) for r in csv.DictReader(f) if r["filename"] in filenames}
    if len(labels) != len(records) or any(not 0 <= y < CLASSES for y in labels.values()):
        raise ValueError("Unexpected label space or images")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = ResNet50_Weights.IMAGENET1K_V2
    transform = weights.transforms()

    class Images(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, i):
            with Image.open(data/"train"/records[i]["filename"]) as frame:
                return transform(frame.convert("RGB"))

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = resnet50(weights=weights).eval().to(device)
    model.fc = torch.nn.Identity()
    arrays = []
    start = time.monotonic()
    with torch.inference_mode():
        for i, batch in enumerate(DataLoader(Images(), batch_size=batch_size, num_workers=workers, shuffle=False)):
            arrays.append(model(batch.to(device)).cpu().numpy())
            if i % 10 == 0:
                print(f"FEATURES batch {i+1} elapsed {time.monotonic()-start:.1f}s", flush=True)
    t = time.monotonic()-start
    raw = np.concatenate(arrays)

    def normalized(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    rng = np.random.default_rng(SEED)
    proj = rng.choice(np.array([-1, 1], np.int8), size=(raw.shape[1], 128)).astype(np.float32)
    x = normalized(normalized(raw) @ proj).astype(np.float32)
    y = np.array([labels[r["filename"]] for r in records], dtype=np.int64)
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) < .999):
        raise ValueError("Non-finite or degenerate feature")
    inv_hash = sha(out/"inventory.json")
    source_idx = np.array([i for i, r in enumerate(records) if r["role"] == "source"])
    blocks = np.arange(len(source_idx)).reshape(POOL_COUNT, inventory["source_n_per_station"])
    for i, cam in enumerate(inventory["source_stations"]):
        if any(records[j]["station"] != cam for j in source_idx[blocks[i]]):
            raise ValueError("Source block/camera mismatch")

    def save_npz(path, **values):
        if path.exists():
            with np.load(path) as existing:
                if set(existing.files) != set(values) or any(
                    not np.array_equal(existing[k], v) for k, v in values.items()
                ):
                    raise ValueError(f"Attempt to overwrite different {path}")
            return
        tmp = path.with_name(path.name+f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **values)
        tmp.replace(path)

    ckpt = Path(torch.hub.get_dir())/"checkpoints"/weights.url.split("/")[-1]
    ckpt_hash = sha(ckpt)
    for unit, cam in inventory["target_stations"].items():
        unitdir = out/"units"/unit
        unitdir.mkdir(parents=True, exist_ok=True)
        idx = {role: np.array([i for i, r in enumerate(records) if r["unit"] == unit and r["role"] == role])
               for role in ROLE_NAMES}
        sel, audit = unitdir/"selection.npz", unitdir/"test.npz"
        save_npz(sel, source_x=x[source_idx], source_y=y[source_idx], blocks=blocks,
                 screen_x=x[idx["screen"]], validation_x=x[idx["validation"]], validation_y=y[idx["validation"]])
        save_npz(audit, x=x[idx["test"]], y=y[idx["test"]])
        save(unitdir/"manifest.json",
             dict(dataset=inventory["dataset"], unit=unit, role=unit, target=cam, target_station=cam,
                  source_stations=inventory["source_stations"], seed=SEED, dimension=128, classes=CLASSES,
                  inventory_sha256=inv_hash, selection_sha256=sha(sel), test_sha256=sha(audit),
                  encoder="torchvision ResNet50 IMAGENET1K_V2", checkpoint_sha256=ckpt_hash))
    profile = out/"extraction_profile.json"
    if not profile.exists():
        save(profile, dict(torch=torch.__version__, torchvision=torchvision.__version__, device=device,
                           device_name=(torch.cuda.get_device_name(0) if device == "cuda" else "cpu"),
                           seconds=t, frames=len(records), checkpoint_url=weights.url,
                           checkpoint_sha256=ckpt_hash, inventory_sha256=inv_hash,
                           batch_size=batch_size, workers=workers, seed=SEED,
                           feature_rule="2048D average pool; L2, Rademacher projection to 128, L2",
                           transform=str(transform)))
    print("FEATURE UNITS ready", flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["stage", "freeze", "extract"])
    p.add_argument("--data", type=Path, required=True, help="folder containing metadata.csv and train/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path, help="official v2.0 labeled tarball, required for stage")
    p.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    args=p.parse_args()
    if args.phase == "stage":
        if not args.archive:
            p.error("stage requires --archive")
        stage(args.archive, args.data, args.out)
    elif args.phase == "freeze":
        freeze(args.data, args.out)
    else:
        extract(args.data, args.out, args.device, args.workers, args.batch_size)


if __name__ == "__main__":
    main()
