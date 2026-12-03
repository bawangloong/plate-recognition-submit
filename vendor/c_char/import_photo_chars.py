"""把公开的实拍字符图并进现有字库。

样本来自网络上的车牌字符灰度图（目录名与 labels.py 一致），
不是冻结的验证集或终测图。同一张归一化图只保留一次。
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from char_features import FEATURE_VERSION, character_feature
from labels import ALL_LABELS, decode_folder

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "character_library" / "library.npz"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SOURCE = "https://github.com/guanliulong/licence-plate-characters-recognition"


def import_photo_chars(samples, output=LIBRARY):
    samples = Path(samples)
    if not samples.is_dir():
        raise ValueError(f"字符目录不存在 {samples}")
    with np.load(output, allow_pickle=False) as library:
        features = [row for row in library["features"]]
        images = [row for row in library["normalized_images"]]
        labels = [str(item) for item in library["labels"]]
        paths = [str(item) for item in library["sample_paths"]]
        hashes = [str(item) for item in library["normalized_sha256"]]
        metadata = json.loads(str(library["metadata"]))
    if metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError("字符库特征版本与当前实现不一致")

    seen = set(hashes)
    added = []
    skipped = 0
    for folder in sorted(path for path in samples.iterdir() if path.is_dir()):
        try:
            label = decode_folder(folder.name)
        except ValueError:
            skipped += 1
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            # 8×20 的小字进主字库会把皖认成豫。它们只给单独的小字库用。
            if path.name.startswith("small70"):
                skipped += 1
                continue
            try:
                normalized, feature = character_feature(path)
            except (ValueError, OSError):
                skipped += 1
                continue
            digest = hashlib.sha256(normalized.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            features.append(feature)
            images.append(normalized)
            labels.append(label)
            paths.append("photochars/" + path.relative_to(samples).as_posix())
            hashes.append(digest)
            added.append(label)

    counts = Counter(labels)
    metadata.update({
        "samples": len(labels),
        "classes": len(counts),
        "class_counts": dict(sorted(counts.items())),
        "supported_labels": [label for label in ALL_LABELS if label in counts],
        "photo_character_source": SOURCE,
        "photo_characters_added": len(added),
    })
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
        "added": len(added),
        "skipped_files_or_folders": skipped,
        "added_by_class": dict(sorted(Counter(added).items())),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    args = parser.parse_args()
    import_photo_chars(args.samples)
