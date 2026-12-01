"""给现有字符库补上专用号牌用字，以及开发集、字符库划分里切准的实拍字。

不读 validation 和 final_test。构库和识别共用 char_features，特征版本不变。
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from char_features import FEATURE_VERSION, character_feature
from labels import ALL_LABELS, EXTRA_PLATE_CHARS

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "character_library" / "library.npz"
FONT = Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")


def font_variants(char):
    """一种黑体的几张笔画粗细，避免某个字只有一张图、被大类里的最近样本压过去。"""
    font = ImageFont.truetype(str(FONT), 120)
    canvas = Image.new("L", (200, 240), 0)
    draw = ImageDraw.Draw(canvas)
    box = draw.textbbox((0, 0), char, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    draw.text(((200 - width) / 2 - box[0], (240 - height) / 2 - box[1]), char, fill=255, font=font)
    image = np.array(canvas)
    kernel = np.ones((3, 3), np.uint8)
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, thick_blur = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return [
        image,
        cv2.dilate(image, kernel, iterations=1),
        cv2.erode(image, kernel, iterations=1),
        thick_blur,
    ]


def aligned_photo_crops():
    """只收字符数和阅读顺序都对得上标注的牌。对不上的不拿来当字样。"""
    import sys
    repo = ROOT.parents[1]
    sys.path.insert(0, str(repo))
    from app.pipeline import PlatePipeline
    from app.runtime import read_image_bgr

    data_root = Path("/agent/repos/-")
    manifest = data_root / "data/annotations/annotations.jsonl"
    if not manifest.is_file():
        return []
    pipeline = PlatePipeline()
    # 这张摩托牌的八个字已经按从左到右、先上后下核对过。
    trusted = {("development/moto_beijing.jpg", "北京618074")}
    crops = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        ann = json.loads(line)
        if ann["purpose"] not in ("development", "library"):
            continue
        image = read_image_bgr(data_root / ann["relative_path"])
        result = pipeline.recognize_file(data_root / ann["relative_path"])
        for plate_ann, plate in zip(ann["plates"], result["plates"]):
            number = plate_ann["number"]
            key = (ann["relative_path"].split("raw/", 1)[-1], number)
            if plate["text"] != number and key not in trusted:
                continue
            chars = plate_ann["chars"]
            if len(plate["chars"]) != len(chars):
                continue
            for label, crop in zip(chars, plate["chars"]):
                crops.append((label, crop, f"photo/{ann['image_id']}/{label}"))
    return crops


def extend(output=LIBRARY):
    with np.load(LIBRARY, allow_pickle=False) as library:
        features = [row for row in library["features"]]
        images = [row for row in library["normalized_images"]]
        labels = [str(item) for item in library["labels"]]
        paths = [str(item) for item in library["sample_paths"]]
        hashes = [str(item) for item in library["normalized_sha256"]]
        metadata = json.loads(str(library["metadata"]))
    if metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError("字符库特征版本与当前实现不一致")

    added = []
    seen = set(hashes)

    def add(image, label, path):
        normalized, feature = character_feature(image)
        digest = __import__("hashlib").sha256(normalized.tobytes()).hexdigest()
        if digest in seen:
            return
        seen.add(digest)
        features.append(feature)
        images.append(normalized)
        labels.append(label)
        paths.append(path)
        hashes.append(digest)
        added.append(label)

    for char in EXTRA_PLATE_CHARS:
        for index, image in enumerate(font_variants(char)):
            try:
                add(image, char, f"font/{char}/{index}.png")
            except (ValueError, OSError):
                continue
    for label, crop, path in aligned_photo_crops():
        if label not in ALL_LABELS:
            continue
        try:
            add(crop, label, path)
        except (ValueError, OSError):
            continue

    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    metadata.update({
        "samples": len(labels),
        "classes": len(counts),
        "class_counts": dict(sorted(counts.items())),
        "supported_labels": [label for label in ALL_LABELS if label in counts],
        "added_prototypes": dict(sorted({label: added.count(label) for label in set(added)}.items())),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        np.savez_compressed(
            file,
            features=np.stack(features),
            normalized_images=np.stack(images),
            labels=np.asarray(labels),
            sample_paths=np.asarray(paths),
            normalized_sha256=np.asarray(hashes),
            metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        )
    output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"added": metadata["added_prototypes"], "classes": metadata["classes"],
                      "samples": metadata["samples"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    extend()
