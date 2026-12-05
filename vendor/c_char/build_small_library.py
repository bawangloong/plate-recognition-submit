"""把大约 8×20 的实拍小字做成单独的字库。

只读 data/incoming/small_chars，写入 library_small.npz。
不打开、不修改主字库 library.npz。牌面大约 70×25 时才使用这份字库。
豫目录里的小图归一化后是皖的形状，不放进这份字库。
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from char_features import FEATURE_VERSION, character_feature
from labels import ALL_LABELS, decode_folder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLES = ROOT / "data" / "incoming" / "small_chars"
OUTPUT = HERE / "character_library" / "library_small.npz"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SKIP_LABELS = {"豫"}


def build_small_library(samples=SAMPLES, output=OUTPUT):
    samples = Path(samples)
    output = Path(output)
    if not samples.is_dir():
        raise ValueError(f"小字目录不存在 {samples}")
    features, images, labels, paths, hashes = [], [], [], [], []
    skipped = Counter()
    for folder in sorted(path for path in samples.iterdir() if path.is_dir()):
        try:
            label = decode_folder(folder.name)
        except ValueError:
            skipped["unknown_folder"] += 1
            continue
        if label in SKIP_LABELS:
            skipped[label] += sum(1 for path in folder.iterdir() if path.is_file())
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not path.name.startswith("small70"):
                skipped["not_small"] += 1
                continue
            try:
                normalized, feature = character_feature(path)
            except (ValueError, OSError):
                skipped["unreadable"] += 1
                continue
            digest = hashlib.sha256(normalized.tobytes()).hexdigest()
            if digest in hashes:
                skipped["duplicate"] += 1
                continue
            features.append(feature)
            images.append(normalized)
            labels.append(label)
            paths.append("smallchars/" + path.relative_to(samples).as_posix())
            hashes.append(digest)
    if not labels:
        raise ValueError("没有可用的小字图片")
    counts = Counter(labels)
    metadata = {
        "feature_version": FEATURE_VERSION,
        "feature_dim": int(features[0].size),
        "samples": len(labels),
        "classes": len(counts),
        "class_counts": dict(sorted(counts.items())),
        "supported_labels": [label for label in ALL_LABELS if label in counts],
        "matching": "maximum cosine similarity to a stored sample per candidate class",
        "role": "small-plate-only",
        "source": "data/incoming/small_chars",
        "excluded_labels": sorted(SKIP_LABELS),
        "excluded_reason": "豫的小图归一化后是皖，放进小字库仍会把皖认成豫",
        "note": "只在原图牌面大约 70×25 时使用，不并入主字库",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        np.savez_compressed(
            file,
            features=np.stack(features).astype(np.float32),
            normalized_images=np.stack(images),
            labels=np.asarray(labels),
            sample_paths=np.asarray(paths),
            normalized_sha256=np.asarray(hashes),
            metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        )
    output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "samples": len(labels),
        "classes": len(counts),
        "skipped": dict(skipped),
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build_small_library()
