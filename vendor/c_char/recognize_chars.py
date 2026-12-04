"""C 部分接口。输入有序字符切片，返回逐字符匹配和完整号码。

Python 用法：
    recognizer = CharacterRecognizer()
    result = recognizer.recognize_chars([char1, char2, ...])

识别对象可复用。初始化后只读，适合由 GUI 工作线程调用。
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

try:  # 作为包被 D 的 GUI 导入（python -m app / PyInstaller）
    from .build_library import IMAGE_SUFFIXES
    from .char_features import FEATURE_DIM, FEATURE_VERSION, character_feature
    from .labels import ALL_LABELS, DIGITS, LETTERS, PROVINCES
except ImportError:  # 直接在本目录下运行脚本时保持原用法
    from build_library import IMAGE_SUFFIXES
    from char_features import FEATURE_DIM, FEATURE_VERSION, character_feature
    from labels import ALL_LABELS, DIGITS, LETTERS, PROVINCES

ROOT = Path(__file__).resolve().parent


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", Path(path).name)]


class CharacterRecognizer:
    def __init__(self, library_path=None, review_similarity=0.75, review_margin=0.02):
        self.library_path = Path(library_path) if library_path else ROOT / "character_library/library.npz"
        if not 0 <= review_similarity <= 1 or not 0 <= review_margin <= 1:
            raise ValueError("复核阈值须在 [0,1] 内")
        self.review_similarity = review_similarity
        self.review_margin = review_margin
        with np.load(self.library_path, allow_pickle=False) as library:
            self.features = library["features"].copy()
            self.labels = library["labels"].copy()
            self.sample_paths = library["sample_paths"].copy()
            self.normalized_images = library["normalized_images"].copy()
            self.metadata = json.loads(str(library["metadata"]))
        if self.metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError("字符库与当前特征实现版本不一致，请重新构库")
        count = len(self.labels)
        if count == 0 or self.features.shape != (count, FEATURE_DIM):
            raise ValueError("字符库特征尺寸错误")
        if self.sample_paths.shape != (count,) or self.normalized_images.shape != (count, 32, 32):
            raise ValueError("字符库样本信息尺寸错误")
        if not np.isfinite(self.features).all():
            raise ValueError("字符库含非有限特征")
        if not np.allclose(np.linalg.norm(self.features, axis=1), 1, atol=1e-5):
            raise ValueError("字符库特征未进行单位长度归一化")
        if not set(self.labels).issubset(ALL_LABELS):
            raise ValueError("字符库含未支持的字符标签")
        self.class_indices = {label: np.flatnonzero(self.labels == label)
                              for label in ALL_LABELS if np.any(self.labels == label)}
        # 皖和豫的最近邻经常被对方的个别样本抢走。类中心只在这两类分差很小时使用。
        self.province_means = {}
        for label in ("皖", "豫"):
            indices = self.class_indices.get(label)
            if indices is None or len(indices) < 8:
                continue
            mean = self.features[indices].mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm > 1e-8:
                self.province_means[label] = (mean / norm).astype(np.float32)
        for array in (self.features, self.labels, self.sample_paths, self.normalized_images):
            array.flags.writeable = False

    def rank_features(self, features, allowed_labels=None, top_k=3):
        """批量匹配，供独立评估复用。每一名对应不同字符类别。"""
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k 必须为正整数")
        allowed = set(self.class_indices) if allowed_labels is None else set(allowed_labels)
        if not allowed or not allowed.issubset(ALL_LABELS):
            raise ValueError("allowed_labels 必须包含有效的字符标签")
        active = [label for label in ALL_LABELS if label in allowed and label in self.class_indices]
        if not active:
            raise ValueError("字符库中没有指定字符集合的样本")
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != FEATURE_DIM or not np.isfinite(features).all():
            raise ValueError("查询特征尺寸错误或包含非有限值")
        if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5):
            raise ValueError("查询特征须先归一化为单位长度")
        similarities = np.clip(features @ self.features.T, 0, 1)
        results = []
        for query_index, row in enumerate(similarities):
            candidates = []
            for label in active:
                indices = self.class_indices[label]
                sample_index = int(indices[int(np.argmax(row[indices]))])
                candidates.append({"label": label, "similarity": float(row[sample_index]),
                                   "sample_index": sample_index,
                                   "sample_path": str(self.sample_paths[sample_index])})
            candidates.sort(key=lambda candidate: (-candidate["similarity"], ALL_LABELS.index(candidate["label"])))
            candidates = self._prefer_province_center(candidates, features[query_index])
            # 即使只展示 Top1，也用前两种不同类别计算分差。
            best = candidates[0]
            margin = best["similarity"] - candidates[1]["similarity"] if len(candidates) > 1 else None
            # 类中心改判后，最近邻分数会低于原来的第一名。分差改记成这个改判本身，避免被当成更不确定。
            if (margin is not None and margin < 0 and len(candidates) > 1
                    and {best["label"], candidates[1]["label"]} == {"皖", "豫"}):
                margin = 0.02
            needs_review = best["similarity"] < self.review_similarity
            if margin is not None and margin < self.review_margin:
                needs_review = True
            result = {"label": best["label"], "similarity": best["similarity"],
                      "margin": margin, "status": "needs_review" if needs_review else "ok",
                      "message": "匹配较弱或候选相近，建议复核" if needs_review else "",
                      "candidates": candidates[:top_k]}
            # 8 位新能源牌的第三位是 D 或 F。0 和 T 离这两个字母很近时先记下来，
            # 整牌凑齐后再按位置决定要不要改。分差沿用 0 和 D 之间原来的 0.05。
            if best["label"] in ("0", "T"):
                alts = [item for item in candidates if item["label"] in ("D", "F")
                        and best["similarity"] - item["similarity"] <= 0.05]
                if alts:
                    result["energy_alts"] = alts
            # T 和 0 也是同一档分差。序号里的 T 可以改回 0。
            # 第三位上，这个 0 若再离 D/F 不超过 0.05，仍按能源字母改，不把分差放宽。
            if best["label"] == "T":
                zero = next((item for item in candidates if item["label"] == "0"), None)
                if zero is not None and best["similarity"] - zero["similarity"] <= 0.05:
                    result["zero_alt"] = zero
                    have = {item["label"] for item in result.get("energy_alts") or []}
                    chained = [item for item in candidates if item["label"] in ("D", "F")
                               and item["label"] not in have
                               and zero["similarity"] - item["similarity"] <= 0.05]
                    if chained:
                        result["energy_alts"] = list(result.get("energy_alts") or []) + chained
            results.append(result)
        return results

    def recognize_char(self, image, allowed_labels=None, top_k=3):
        """纯色、坏图等返回 invalid_input，保留其在整牌中的位置。"""
        try:
            _, feature = character_feature(image)
        except (ValueError, OSError) as exc:
            return {"label": "?", "similarity": None, "margin": None,
                    "status": "invalid_input", "message": str(exc), "candidates": []}
        return self.rank_features(feature[None], allowed_labels, top_k)[0]

    def recognize_chars(self, characters, layout="standard", top_k=3):
        """standard 为常见 7/8 位位置约束，unrestricted 为任意顺序字符。"""
        if layout not in {"standard", "unrestricted"}:
            raise ValueError("layout 须为 standard 或 unrestricted")
        if not isinstance(characters, (list, tuple)):
            raise ValueError("characters 须为按阅读顺序排列的 list 或 tuple")
        count = len(characters)
        base = {"text": "", "character_count": count, "layout": layout, "characters": [],
                "warnings": [], "score_definition": "cosine of combined unit features = 0.55*HOG_cosine + 0.45*pixel_cosine; not a correctness probability"}
        if count == 0:
            return {**base, "status": "no_characters", "warnings": ["未收到字符切片"]}
        if layout == "standard" and count not in (7, 8):
            return {**base, "status": "invalid_length", "warnings": ["常见车牌需 7 或 8 个字符，请检查 B 的分割结果"]}
        results = self._match_layout(characters, layout, top_k)
        if layout == "standard":
            results = self._fill_energy_letter(results)
        has_invalid = any(result["status"] == "invalid_input" for result in results)
        needs_review = any(result["status"] == "needs_review" for result in results)
        status = "partial_failure" if has_invalid else "needs_review" if needs_review else "ok"
        base.update(text="".join(result["label"] for result in results), characters=results, status=status)
        if layout == "standard":
            base["warnings"].append("位置约束仅覆盖常见民用 7/8 位结构，不验证全部号牌规则")
        return base

    def _match_layout(self, characters, layout, top_k):
        """同一串字试几种合法结构，取得分更高的一种。

        7 位可以是省份开头，也可以是字母开头。
        8 位可以是新能源那种省份加字母，也可以是没有这个位置限制的牌。
        """
        count = len(characters)
        if layout != "standard" or count not in (7, 8):
            return self._read(characters, None, top_k)

        candidates = [self._read(characters, None, top_k)]
        if count == 7:
            candidates.append(self._read(characters, lambda position: (
                PROVINCES if position == 0 else LETTERS if position == 1 else DIGITS + LETTERS
            ), top_k))
            candidates.append(self._read(characters, lambda position: (
                LETTERS if position < 2 else DIGITS + LETTERS
            ), top_k))
        else:
            candidates.append(self._read(characters, lambda position: (
                PROVINCES if position == 0 else LETTERS if position == 1 else DIGITS + LETTERS
            ), top_k))
        return max(candidates, key=self._mean_similarity)

    def _prefer_province_center(self, candidates, feature):
        """皖、豫最近邻很近时，改看各自样本的中心，避开单个外形接近的样本。"""
        if len(candidates) < 2 or set(self.province_means) != {"皖", "豫"}:
            return candidates
        best, second = candidates[0], candidates[1]
        if {best["label"], second["label"]} != {"皖", "豫"}:
            return candidates
        if best["similarity"] - second["similarity"] >= 0.05:
            return candidates
        scores = {label: float(feature @ self.province_means[label]) for label in ("皖", "豫")}
        pick = max(scores, key=scores.get)
        if pick == best["label"] or scores[pick] < scores[best["label"]] + 0.01:
            return candidates
        picked = next(item for item in candidates if item["label"] == pick)
        rest = [item for item in candidates if item["label"] != pick]
        return [picked] + rest

    def _fill_energy_letter(self, results):
        """8 位牌的序号里还没有 D/F 时，第三位上分差很小的 0 或 T 改回 D 或 F。

        小型新能源牌的第三位是能源字母。末位已经是 D/F 的大型新能源牌不动，
        避免把皖A09670D 这种第三位的 0 改掉。T 和 D 的外形很近，分差仍用 0.05。
        第三位改完之后，后面的 T 若离 0 也不超过这个分差，改回数字。
        省份和发牌字母不动，分差更大的 T 也不动。
        """
        if len(results) != 8:
            for item in results:
                item.pop("energy_alts", None)
                item.pop("zero_alt", None)
            return results
        has_energy = any(item.get("label") in ("D", "F") for item in results[2:])
        slot = results[2]
        similarity = slot.get("similarity")
        options = slot.pop("energy_alts", None) or []
        for item in results:
            item.pop("energy_alts", None)
        if (not has_energy and slot.get("label") in ("0", "T")
                and similarity is not None and options):
            pick = max(options, key=lambda item: item["similarity"])
            others = [item for item in slot.get("candidates") or [] if item["label"] != pick["label"]]
            # 这是版面位置上的改判，分差留大一些，免得后面的局部阈值又改回 0。
            slot["label"] = pick["label"]
            slot["similarity"] = pick["similarity"]
            slot["margin"] = 0.05
            slot["candidates"] = [pick] + others
            slot["status"] = "needs_review"
        first = results[0].get("label") or ""
        second = results[1].get("label") or ""
        civilian = (not first.isascii()) and second.isascii() and second.isalpha()
        for index, item in enumerate(results):
            zero = item.pop("zero_alt", None)
            if not civilian or index < 3 or item.get("label") != "T" or not zero:
                continue
            others = [cand for cand in item.get("candidates") or [] if cand.get("label") != "0"]
            item["label"] = "0"
            item["similarity"] = zero["similarity"]
            item["margin"] = 0.05
            item["candidates"] = [zero] + others
            item["status"] = "needs_review"
            item["from_zero_alt"] = True
        return results

    def _read(self, characters, allowed_at, top_k):
        results = []
        for position, image in enumerate(characters):
            allowed = None if allowed_at is None else allowed_at(position)
            results.append({"position": position, **self.recognize_char(image, allowed, top_k)})
        return results

    @staticmethod
    def _mean_similarity(results):
        scores = [item["similarity"] for item in results if item.get("similarity") is not None]
        return sum(scores) / len(scores) if scores else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--chars-dir", type=Path, help="按 01.png、02.png 等命名的字符目录")
    inputs.add_argument("--image", type=Path, help="识别单个字符图片")
    parser.add_argument("--library", type=Path, default=ROOT / "character_library/library.npz")
    parser.add_argument("--layout", choices=["standard", "unrestricted"], default="standard")
    parser.add_argument("--charset", choices=["all", "province", "letter", "alnum"], default="all")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--visualize", type=Path, help="可选的匹配示例 PNG，需要 Pillow")
    args = parser.parse_args()
    try:
        recognizer = CharacterRecognizer(args.library)
        if args.chars_dir:
            if not args.chars_dir.is_dir():
                raise ValueError(f"字符目录不存在 {args.chars_dir}")
            images = sorted((p for p in args.chars_dir.iterdir()
                             if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
            result = recognizer.recognize_chars(images, args.layout, args.top_k)
        else:
            images = [args.image]
            allowed = {"all": None, "province": PROVINCES, "letter": LETTERS, "alnum": DIGITS + LETTERS}[args.charset]
            result = recognizer.recognize_char(args.image, allowed, args.top_k)
        result["input_files"] = [path.name for path in images]
        content = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content, encoding="utf-8")
        if args.visualize:
            from visualize_matches import save_match_sheet
            char_results = result.get("characters", [result])
            save_match_sheet(images, char_results, recognizer, args.visualize)
        print(content)
        return 0 if result["status"] in {"ok", "needs_review"} else 2
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"识别失败：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
