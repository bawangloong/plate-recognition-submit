"""用新并入的 CCPD2020 实拍字做训练变体。

只读取字库里路径含 ccpd2020 的样本，不读冻结的验证集和终测图。
变体是小角度和轻微模糊，同一张归一化图只保留一次。
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from augment_library import degrade
from char_features import FEATURE_VERSION, character_feature

LIBRARY = Path(__file__).resolve().parent / "character_library" / "library.npz"
# 小角度和轻微模糊。平移缩放会被归一化消掉，所以不放进网格。
VARIANTS = (
    (-8, 0.0, 0, 0.0),
    (8, 0.0, 0, 0.0),
    (0, -0.12, 0, 0.0),
    (0, 0.12, 0, 0.0),
    (-4, 0.0, 0, 0.7),
    (4, 0.0, 0, 0.7),
)


def train(output=LIBRARY):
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
    bases = defaultdict(int)

    def add(image, label, path):
        try:
            normalized, feature = character_feature(image)
        except (ValueError, OSError):
            return
        digest = hashlib.sha256(normalized.tobytes()).hexdigest()
        if digest in seen:
            return
        seen.add(digest)
        features.append(feature)
        images.append(normalized)
        labels.append(label)
        paths.append(path)
        hashes.append(digest)
        added.append(label)

    for index, (label, image, path) in enumerate(zip(labels, images, paths)):
        if "ccpd2020" not in path:
            continue
        # 每一类只用一部分实拍底图，避免同一笔画的近重复占满字库。
        if bases[label] >= 8:
            continue
        bases[label] += 1
        for variant_index, spec in enumerate(VARIANTS):
            add(degrade(image, *spec), label, f"train-ccpd/{label}/{index}-{variant_index}.png")

    counts = Counter(labels)
    metadata.update({
        "samples": len(labels),
        "classes": len(counts),
        "class_counts": dict(sorted(counts.items())),
        "trained_from_ccpd2020": len(added),
        "trained_from_ccpd2020_by_class": dict(sorted(Counter(added).items())),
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
        "by_class": dict(sorted(Counter(added).items())),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    train()
