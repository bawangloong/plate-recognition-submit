"""给字库补上压扁的印刷体。

牌面汉字比方形印刷体窄。只拿方形字样去对，窄字会靠近别的字。
这里用系统里的中文字体，把每个字压到牌面常见的宽高比后再入库。
不读取冻结的验证集和终测图。
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from char_features import FEATURE_VERSION, character_feature
from labels import ALL_LABELS

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "character_library" / "library.npz"
FONTS = [
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]
WIDTH_SCALES = (0.50, 0.58)
# 0 是原笔画，1 是加粗一圈。牌面字通常比正文字重。
STROKES = (0, 1)


def render(label, font_path, width_scale, stroke):
    font = ImageFont.truetype(font_path, 96)
    canvas = Image.new("L", (240, 240), 0)
    draw = ImageDraw.Draw(canvas)
    box = draw.textbbox((0, 0), label, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    if width < 2 or height < 2:
        return None
    draw.text(((240 - width) / 2 - box[0], (240 - height) / 2 - box[1]),
              label, fill=255, font=font)
    image = np.array(canvas)
    ys, xs = np.nonzero(image)
    if len(xs) < 8:
        return None
    ink = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    target_w = max(1, int(round(ink.shape[1] * width_scale)))
    ink = cv2.resize(ink, (target_w, ink.shape[0]), interpolation=cv2.INTER_AREA)
    if stroke:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
    return ink


def import_condensed(output=LIBRARY):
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
    for label in ALL_LABELS:
        for font_index, font_path in enumerate(FONTS):
            if not Path(font_path).is_file():
                continue
            for scale in WIDTH_SCALES:
                for stroke in STROKES:
                    image = render(label, font_path, scale, stroke)
                    if image is None:
                        continue
                    try:
                        normalized, feature = character_feature(image)
                    except (ValueError, OSError):
                        continue
                    digest = hashlib.sha256(normalized.tobytes()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    features.append(feature)
                    images.append(normalized)
                    labels.append(label)
                    paths.append(f"condensed/{label}/{font_index}-{scale:.2f}-{stroke}.png")
                    hashes.append(digest)
                    added.append(label)
    counts = Counter(labels)
    metadata.update({
        "samples": len(labels),
        "classes": len(counts),
        "class_counts": dict(sorted(counts.items())),
        "supported_labels": [label for label in ALL_LABELS if label in counts],
        "condensed_fonts_added": len(added),
    })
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
    print(json.dumps({"samples": len(labels), "added": len(added)}, ensure_ascii=False))


if __name__ == "__main__":
    import_condensed()
