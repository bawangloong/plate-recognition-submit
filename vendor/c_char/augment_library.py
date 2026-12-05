"""用现有字库和两种中文字体，给每个字符补一批更接近实拍的样本。

稀有字原来只有几张干净图。这里不读取冻结的验证集和终测图，只从已有
样字和字体出发，改变笔画粗细、小角度和轻微模糊，让每一类都有足够多的样子。
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from .char_features import FEATURE_VERSION, character_feature
    from .labels import ALL_LABELS
except ImportError:
    from char_features import FEATURE_VERSION, character_feature
    from labels import ALL_LABELS

LIBRARY = Path(__file__).resolve().parent / "character_library" / "library.npz"
FONTS = (
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)
# 小角度、笔画变粗变细、轻微模糊。模糊后再二值化，模拟实拍里发虚的笔画。
def variant_grid():
    """角度、错切、笔画粗细和模糊的组合。平移和缩放会被后面的归一化消掉。"""
    grid = []
    for angle in (-12, -6, 0, 6, 12):
        for shear in (-0.18, 0.0, 0.18):
            for morph in (-1, 0, 1):
                for blur in (0.0, 0.8):
                    grid.append((angle, shear, morph, blur))
    return grid


VARIANTS = variant_grid()
TARGET_MIN = 160
EXTRA_FOR_COMMON = 32


def render_char(char, font_path, size):
    font = ImageFont.truetype(font_path, size)
    image = Image.new("L", (96, 96), 0)
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((0, 0), char, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    if width < 2 or height < 2:
        return None
    draw.text(((96 - width) / 2 - box[0], (96 - height) / 2 - box[1]), char, font=font, fill=255)
    return np.array(image)


def degrade(image, angle, shear, morph, blur):
    canvas = np.zeros((image.shape[0] + 32, image.shape[1] + 32), np.uint8)
    y, x = 16, 16
    canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
    if shear:
        matrix = np.float32([[1, shear, 0], [0, 1, 0]])
        canvas = cv2.warpAffine(canvas, matrix, (canvas.shape[1], canvas.shape[0]))
    if angle:
        center = (canvas.shape[1] / 2, canvas.shape[0] / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        canvas = cv2.warpAffine(canvas, matrix, (canvas.shape[1], canvas.shape[0]))
    if morph:
        kernel = np.ones((2, 2), np.uint8)
        canvas = cv2.dilate(canvas, kernel) if morph > 0 else cv2.erode(canvas, kernel)
    if blur > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), blur)
        _, canvas = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return canvas


def sources_for(label, images):
    own = images
    picked = []
    if own:
        step = max(1, len(own) // 8)
        picked.extend(own[::step][:8])
    for font_path in FONTS:
        if not Path(font_path).is_file():
            continue
        for size in (42, 64):
            rendered = render_char(label, font_path, size)
            if rendered is not None:
                picked.append(rendered)
    return picked


def augment(output=LIBRARY):
    with np.load(LIBRARY, allow_pickle=False) as library:
        features = [row for row in library["features"]]
        images = [row for row in library["normalized_images"]]
        labels = [str(item) for item in library["labels"]]
        paths = [str(item) for item in library["sample_paths"]]
        hashes = [str(item) for item in library["normalized_sha256"]]
        metadata = json.loads(str(library["metadata"]))
    if metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError("字符库特征版本与当前实现不一致")

    by_label = defaultdict(list)
    for label, image in zip(labels, images):
        by_label[label].append(image)
    seen = set(hashes)
    added = []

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

    for label in ALL_LABELS:
        have = len(by_label[label])
        already = sum(path.startswith("augment/") and lab == label for lab, path in zip(labels, paths))
        if already and have >= TARGET_MIN:
            continue
        goal = TARGET_MIN if have < TARGET_MIN else have + EXTRA_FOR_COMMON
        bases = sources_for(label, by_label[label])
        if not bases:
            continue
        produced = 0
        for base_index, base in enumerate(bases):
            for variant_index, (angle, shear, morph, blur) in enumerate(VARIANTS):
                if have + produced >= goal:
                    break
                before = len(added)
                add(degrade(base, angle, shear, morph, blur), label,
                    f"augment/{label}/{base_index}-{variant_index}.png")
                produced += len(added) - before
            if have + produced >= goal:
                break

    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    metadata.update({
        "samples": len(labels),
        "classes": len(counts),
        "class_counts": dict(sorted(counts.items())),
        "supported_labels": [label for label in ALL_LABELS if label in counts],
        "augmented_prototypes": dict(sorted({label: added.count(label) for label in set(added)}.items())),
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
    small = {key: value for key, value in counts.items() if value < TARGET_MIN}
    print(json.dumps({
        "samples": metadata["samples"],
        "added": len(added),
        "below_target": small,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    augment()
