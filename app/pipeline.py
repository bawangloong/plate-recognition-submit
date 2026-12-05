# -*- coding: utf-8 -*-
"""统一识别入口：检测 → 矫正 → 颜色 → 字符分割 → 字符识别。

D 的职责是把 A/B/C 串起来，并统一错误、计时和结果结构。GUI、命令行、
评估脚本都只调用 ``PlatePipeline``，不再直接碰各模块内部。

结果结构（recognize_image 返回 dict）::

    {
      "ok": bool,                    # 是否至少识别出一块车牌
      "source": str,
      "image_size": (w, h),
      "plate_count": int,
      "plates": [PlateResult, ...],  # 见 _process_plate
      "rejected": int,               # 检测到但判定为误检的数量
      "timings": {...},
      "warnings": [...],
      "error": None | {"code","message"}
    }

PlateResult 中的 ``crop`` / ``stage_*`` / ``chars`` 是 numpy 数组，只给 GUI 用；
写入 JSON 前必须调用 ``result_to_json``。
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from .detector import load_backend
from .plate_utils import strip_plate_frame
from .runtime import LIBRARY_PATH, UserError, elapsed_ms, read_image_bgr, setup_logging

LOG = setup_logging()


def _mean_similarity(recognition: dict) -> float:
    scores = [item.get("similarity") for item in recognition.get("characters", [])
              if item.get("similarity") is not None]
    return sum(scores) / len(scores) if scores else 0.0


def _civilian_eight(text: str) -> bool:
    """8 位普通民用牌：首字是省份汉字，第二位是字母。"""
    return (len(text) == 8 and not text[0].isascii()
            and text[1].isascii() and text[1].isalpha())


def _separate_glued(crop_bgr, recognizer, prefer_dark: bool):
    """深色字被整牌阈值粘成一块时，换切法再认一次。

    先换全局阈值。整牌一道阈值仍分不开时，背景的深浅会把笔画连在一起，
    再减掉缓变的底色后切一刀。仍然没有够格的 8 位时，笔画往往只剩一圈
    空心，投影就切成几小段。把细孔合上再切一刀。已经有不低于 0.84 的
    8 位就不再合，避免换掉已经分开的牌。
    墨迹占比落在平时能分开的范围里，而且刚好是 8 位民用牌，才比较。
    好几刀都能切开时，留平均分最高的那一刀。最高分仍不到收回外扩时用的
    0.84，就保持原来的切法。已经切开的 8 位牌不从这里进。7 位要调用时，
    由外面再确认新的平均分明显高于原来的 7 位。
    """
    if not prefer_dark:
        return None
    from vendor.b_plate.segment_chars import (
        _cut_chars, _norm_char, _normalize_size, morph, to_gray)
    gray = to_gray(_normalize_size(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
    best = None
    best_sim = 0.0

    def consider(ink):
        nonlocal best, best_sim
        if not (0.04 <= float(ink.mean()) <= 0.40):
            return
        boxes, cut = _cut_chars(ink, 0.10)
        if len(boxes) != 8:
            return
        chars = [_norm_char(cut[y:y + h, x:x + w]) for x, y, w, h in boxes]
        try:
            recognition = recognizer.recognize_chars(chars, layout="standard", top_k=3)
        except Exception:
            LOG.debug("换切法后识别失败", exc_info=True)
            return
        text = recognition.get("text") or ""
        if not _civilian_eight(text):
            return
        similarity = _mean_similarity(recognition)
        if similarity > best_sim:
            best_sim = similarity
            best = (recognition, chars, boxes)

    lo = int(gray.min()) + 5
    hi = int(np.percentile(gray, 75))
    for threshold in range(lo, hi, 4):
        consider(gray <= threshold)
    # 缓变的底色减掉之后，细笔画和绿底才分开。sigma 取两档，避免只对着一张牌。
    for sigma in (12, 18):
        blur = cv2.GaussianBlur(gray, (0, 0), sigma)
        flat = np.clip(gray.astype(np.int16) - blur.astype(np.int16) + 128, 0, 255)
        _, bw = cv2.threshold(flat.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        consider(bw > 0)
    if best is None or best_sim < 0.84:
        for threshold in range(lo, hi, 4):
            consider(morph(gray <= threshold, 5, "close"))
    if best is None or best_sim < 0.84:
        return None
    recognition, chars, boxes = best
    return recognition, chars, boxes


def _ordinary_serial(text: str, length: int) -> bool:
    """省字、发牌字母，后面全是序号。不为使、领、警、学、港、澳放宽。"""
    if len(text) != length or length not in (7, 8):
        return False
    from vendor.c_char.labels import DIGITS, LETTERS, PROVINCES
    serial = DIGITS + LETTERS
    return text[0] in PROVINCES and text[1] in LETTERS and all(ch in serial for ch in text[2:])


def _cut_passes(recognition: dict, length: int) -> bool:
    """字数要对，每个字不低于 0.84，整牌均值不低于 0.90。"""
    characters = list((recognition or {}).get("characters") or [])
    text = (recognition or {}).get("text") or ""
    if len(characters) != length or not _ordinary_serial(text, length):
        return False
    scores = [item.get("similarity") for item in characters]
    if any(score is None or score < 0.84 for score in scores):
        return False
    return sum(scores) / len(scores) >= 0.90


def _windows_by_char_width(gray, count: int):
    """按灰度图上测到的字宽滑一窗。窗的个数必须正好是这张牌的字数。"""
    height, width = gray.shape[:2]
    if count not in (7, 8) or width < 80 or height < 24:
        return None
    column = gray.astype(np.float32).std(axis=0)
    column = cv2.GaussianBlur(column.reshape(1, -1), (0, 0), 1.5).ravel()
    centered = column - float(column.mean())
    corr = np.correlate(centered, centered, mode="full")[width - 1:]
    lo = max(8, width // 16)
    hi = min(width // 5, len(corr) - 1)
    if hi <= lo:
        return None
    pitch = lo + int(np.argmax(corr[lo:hi + 1]))
    char_w = max(8, int(round(pitch * 0.70)))
    if char_w >= width:
        return None
    kernel = np.ones(char_w, dtype=np.float32) / float(char_w)
    smooth = np.convolve(column, kernel, mode="same")
    radius = max(2, pitch // 3)
    peaks = []
    for x in range(char_w // 2, width - char_w // 2):
        left = smooth[max(0, x - radius):x]
        right = smooth[x + 1:x + 1 + radius]
        if left.size == 0 or right.size == 0:
            continue
        if smooth[x] >= float(left.max()) and smooth[x] >= float(right.max()) and smooth[x] > 0:
            peaks.append(x)
    kept = []
    min_gap = int(pitch * 0.55)
    for x in peaks:
        if kept and x - kept[-1] < min_gap:
            if smooth[x] > smooth[kept[-1]]:
                kept[-1] = x
            continue
        kept.append(x)
    if len(kept) != count or kept[-1] - kept[0] < pitch * (count - 3):
        return None
    row = gray.astype(np.float32).std(axis=1)
    level = float(row.max()) * 0.35 if row.size else 0.0
    rows = np.flatnonzero(row >= level) if level > 0 else np.array([], dtype=int)
    if len(rows) < 10:
        y0, y1 = 0, height
    else:
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
    if y1 - y0 < 12:
        return None
    half = char_w // 2
    chars = []
    boxes = []
    for center in kept:
        x0 = max(0, int(center) - half)
        x1 = min(width, x0 + char_w)
        x0 = max(0, x1 - char_w)
        chars.append(gray[y0:y1, x0:x1])
        boxes.append((x0, y0, x1 - x0, y1 - y0))
    return chars, boxes


def _best_plate_cut(crop_bgr, recognizer, length: int, prefer_dark: bool):
    """同一张牌切几版：几档阈值各一张二值图，再按字宽滑一窗。

    绿牌要 8 个字，蓝牌和黄牌要 7 个字。都要是省字加字母加序号，
    每个字不低于 0.84，均值不低于 0.90。几版都过就留平均分最高的。
    一版都不过就返回空，调用方留下原来的号码。
    """
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0 or length not in (7, 8):
        return None
    from vendor.b_plate.segment_chars import (
        _cut_chars, _norm_char, _normalize_size, otsu_threshold, to_gray)

    gray = to_gray(_normalize_size(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
    best = None
    best_sim = -1.0

    def offer(chars, boxes, binary):
        nonlocal best, best_sim
        if len(chars) != length or len(boxes) != length:
            return
        try:
            recognition = recognizer.recognize_chars(chars, layout="standard", top_k=3)
        except Exception:
            LOG.debug("多版切分后识别失败", exc_info=True)
            return
        if not _cut_passes(recognition, length):
            return
        similarity = _mean_similarity(recognition)
        if similarity <= best_sim:
            return
        best_sim = similarity
        best = (recognition, chars, boxes, binary)

    seen = {int(np.percentile(gray, quantile)) for quantile in (25, 35, 45, 55)}
    seen.add(int(otsu_threshold(gray)))
    for threshold in sorted(seen):
        threshold = int(np.clip(threshold, 1, 254))
        ink = gray <= threshold if prefer_dark else gray >= threshold
        if not (0.03 <= float(ink.mean()) <= 0.45):
            continue
        try:
            boxes, cut = _cut_chars(ink, 0.10)
        except Exception:
            LOG.debug("多档阈值切字失败", exc_info=True)
            continue
        if len(boxes) != length:
            continue
        chars = [_norm_char(cut[y:y + h, x:x + w]) for x, y, w, h in boxes]
        offer(chars, boxes, cut)
    slid = _windows_by_char_width(gray, length)
    if slid is not None:
        chars, boxes = slid
        offer(chars, boxes, np.zeros(gray.shape, dtype=bool))
    return best


def _best_stroke_cut(crop_bgr, recognizer, length: int, prefer_dark: bool):
    """不合格的牌，用黑帽把暗笔画从光照里提出来再切。浅色字用白帽。

    切出的字数必须正好。省字加字母加序号，每个不低于 0.84、均值不低于 0.90 才返回。
    不过就留下原来的号码。
    """
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0 or length not in (7, 8):
        return None
    from vendor.b_plate.segment_chars import (
        _cut_chars, _norm_char, _normalize_size, otsu_threshold, to_gray)

    gray = to_gray(_normalize_size(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
    operation = cv2.MORPH_BLACKHAT if prefer_dark else cv2.MORPH_TOPHAT
    best = None
    best_sim = -1.0
    for size in (11, 17):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        hat = cv2.morphologyEx(gray, operation, kernel)
        levels = {int(np.percentile(hat, quantile)) for quantile in (60, 75)}
        levels.add(int(otsu_threshold(hat)))
        for threshold in sorted(levels):
            threshold = int(np.clip(threshold, 1, 254))
            ink = hat >= threshold
            if not (0.03 <= float(ink.mean()) <= 0.45):
                continue
            try:
                boxes, cut = _cut_chars(ink, 0.10)
            except Exception:
                LOG.debug("笔画帽切字失败", exc_info=True)
                continue
            if len(boxes) != length:
                continue
            chars = [_norm_char(cut[y:y + h, x:x + w]) for x, y, w, h in boxes]
            try:
                recognition = recognizer.recognize_chars(chars, layout="standard", top_k=3)
            except Exception:
                LOG.debug("笔画帽切分后识别失败", exc_info=True)
                continue
            if not _cut_passes(recognition, length):
                continue
            similarity = _mean_similarity(recognition)
            if similarity <= best_sim:
                continue
            best_sim = similarity
            best = (recognition, chars)
    return best


def _shift_quad(quad, left: float, right: float):
    """沿车牌长边把四角向外推。左缘多推一截，把被切掉的省字纳进来。"""
    pts = np.asarray(quad, dtype=np.float32).copy()
    if pts.shape != (4, 2):
        return None
    width = ((pts[1] - pts[0]) + (pts[2] - pts[3])) / 2.0
    pts[0] = pts[0] - width * left
    pts[3] = pts[3] - width * left
    pts[1] = pts[1] + width * right
    pts[2] = pts[2] + width * right
    return pts


def _best_wider_quad(image_bgr, det, backend, recognizer, length: int,
                     prefer_dark: bool, lift_red: bool, current: dict):
    """不合格的牌，把检测四边形在原图上向外扩，再矫正、再读。

    已矫正图上左右补边补不回框外的字。这里动的是原图上的四个角。
    新的一版必须是省字加字母加序号，而且整牌均值高于现在这一版，才换。
    现在没有分数，说明看不清，留空，不补一串号码。检测框不动。
    """
    if length not in (7, 8):
        return None
    old_mean = _mean_similarity(current or {})
    if old_mean <= 0:
        return None
    region = det.get("_region")
    if region is None or getattr(region, "washed", False) or not getattr(region, "quad", None):
        return None
    from vendor.b_plate.segment_chars import segment_plate
    from app.plate_utils import strip_plate_frame

    saved_quad = region.quad
    had_read = hasattr(region, "read_quad")
    saved_read = getattr(region, "read_quad", None)
    best = None
    best_mean = old_mean
    try:
        for left, right in ((0.16, 0.08), (0.28, 0.12)):
            shifted = _shift_quad(saved_quad, left, right)
            if shifted is None:
                continue
            region.quad = shifted.tolist()
            if had_read:
                region.read_quad = None
            try:
                warped = backend.rectify(image_bgr, det)
            except Exception:
                LOG.debug("外扩四边形后矫正失败", exc_info=True)
                continue
            if not isinstance(warped, np.ndarray) or warped.size == 0 or min(warped.shape[:2]) < 12:
                continue
            crop = strip_plate_frame(warped)
            try:
                seg = segment_plate(
                    crop, assume_bgr=True, prefer_dark_text=prefer_dark,
                    debug=False, min_char_width_ratio=0.10, lift_red=lift_red)
            except Exception:
                LOG.debug("外扩四边形后切字失败", exc_info=True)
                continue
            if seg.get("count") != length:
                continue
            try:
                recognition = recognizer.recognize_chars(
                    seg["chars"], layout="standard", top_k=3)
            except Exception:
                LOG.debug("外扩四边形后识别失败", exc_info=True)
                continue
            text = recognition.get("text") or ""
            if not _ordinary_serial(text, length):
                continue
            mean = _mean_similarity(recognition)
            if mean <= best_mean:
                continue
            best_mean = mean
            best = (recognition, seg["chars"])
    finally:
        region.quad = saved_quad
        if had_read:
            region.read_quad = saved_read
    return best


def _install_plate_cut(plate, seg, chosen) -> None:
    recognition, chars, boxes, binary = chosen
    plate["recognition"] = recognition
    plate["text"] = recognition.get("text", "") or ""
    plate["chars"] = chars
    plate["segmentation"]["boxes"] = [list(map(int, box)) for box in boxes]
    plate["segmentation"]["count"] = len(boxes)
    plate["segmentation"]["status"] = "ok"
    plate["segmentation"]["message"] = ""
    seg["count"] = len(boxes)
    if binary is not None:
        plate.setdefault("views", {})["binary"] = np.asarray(binary).astype(np.uint8) * 255


def _drop_border_digit(recognition: dict, recognizer) -> dict | None:
    """9 个字，开头是牌框切出来的一笔，后面紧跟省份和字母。

    这一笔和另一个字几乎一样分：可能是数字，也可能是半个汉字。
    拿掉它，剩下的 8 位再按民用牌把第三位上分差很小的 0 改回 D 或 F。
    """
    characters = list(recognition.get("characters") or [])
    if len(characters) != 9:
        return None
    lead = characters[0]
    label = lead.get("label") or ""
    margin = lead.get("margin")
    if margin is None or margin >= 0.03:
        return None
    runner = (lead.get("candidates") or [None, None])
    if len(runner) < 2 or not runner[1]:
        return None
    runner_label = runner[1].get("label") or ""
    digit_vs_hanzi = label.isascii() and label.isdigit() and not runner_label.isascii()
    hanzi_vs_stroke = (not label.isascii()) and runner_label.isascii()
    if not (digit_vs_hanzi or hanzi_vs_stroke):
        return None
    rest = [item.get("label") or "" for item in characters[1:]]
    if not (len(rest) == 8 and not rest[0].isascii()
            and rest[1].isascii() and rest[1].isalpha()):
        return None
    kept = recognizer._fill_energy_letter(characters[1:])
    updated = dict(recognition)
    updated["characters"] = kept
    updated["text"] = "".join(item.get("label", "") for item in kept)
    updated["character_count"] = 8
    updated["layout"] = "standard"
    return updated


def _drop_border_scrap(recognition: dict, recognizer, boxes) -> dict | None:
    """9 个字，最左边下沿是半截牌框，后面才是省份。

    这半截把省份挤到第二位，序号规则会把省份改成字母。半截明显矮于
    字行、而且落在字行下面时才拿掉。省份留在第一位，剩下的按 8 位民用牌处理。
    """
    characters = [dict(item) for item in (recognition.get("characters") or [])]
    if len(characters) != 9 or len(boxes) != 9:
        return None
    from vendor.c_char.labels import PROVINCES
    lead = characters[0].get("label") or ""
    province = characters[1].get("label") or ""
    if not (lead.isascii() and lead.isalpha() and province in PROVINCES):
        return None
    heights = [int(box[3]) for box in boxes]
    tops = [int(box[1]) for box in boxes]
    rest_h = sorted(heights[1:])
    rest_y = sorted(tops[1:])
    typical = rest_h[len(rest_h) // 2]
    row_top = rest_y[len(rest_y) // 2]
    if typical <= 0 or int(boxes[0][0]) > 4:
        return None
    # 半截不到正常字高的四分之三，并且整段落在字行下面，才是牌框而不是字。
    if heights[0] >= 0.75 * typical or tops[0] < row_top + 0.30 * typical:
        return None
    serial = characters[2].get("label") or ""
    if not (serial.isascii() and serial.isalpha()):
        return None
    kept = recognizer._fill_energy_letter(characters[1:])
    updated = dict(recognition)
    updated["characters"] = kept
    updated["text"] = "".join(item.get("label", "") for item in kept)
    updated["character_count"] = 8
    updated["layout"] = "standard"
    return updated


def _drop_leading_stroke(recognition: dict, recognizer, boxes) -> dict | None:
    """9 个字，开头是一笔完整高度、但比「1」还窄的数字，后面才是省份。

    这一笔是省字左边拆出去的竖画，不是字行里的字。并回省字会把空隙一起带上，
    省份反而认错，所以只把这一笔从字行里拿开。正常宽度的字不动。
    省份留在第一位，剩下的按 8 位民用牌处理。
    """
    characters = [dict(item) for item in (recognition.get("characters") or [])]
    if len(characters) != 9 or len(boxes) != 9:
        return None
    from vendor.c_char.labels import PROVINCES
    lead = characters[0].get("label") or ""
    province = characters[1].get("label") or ""
    serial = characters[2].get("label") or ""
    if not (lead.isascii() and lead.isdigit() and province in PROVINCES
            and serial.isascii() and serial.isalpha()):
        return None
    heights = [int(box[3]) for box in boxes]
    widths = [int(box[2]) for box in boxes]
    rest_h = sorted(heights[1:])
    rest_w = sorted(widths[1:])
    typical_h = rest_h[len(rest_h) // 2]
    typical_w = rest_w[len(rest_w) // 2]
    if typical_h <= 0 or typical_w <= 0:
        return None
    # 完整高度，所以不是下沿的半截牌框。窄于正常字宽的一半，才不是字行里的「1」。
    if heights[0] < 0.75 * typical_h or widths[0] >= 0.50 * typical_w:
        return None
    kept = recognizer._fill_energy_letter(characters[1:])
    updated = dict(recognition)
    updated["characters"] = kept
    updated["text"] = "".join(item.get("label", "") for item in kept)
    updated["character_count"] = 8
    updated["layout"] = "standard"
    return updated


def _join_split_province(recognition: dict, recognizer, boxes, binary):
    """9 个字，省字被切成左边窄竖画和右边半个字，两半都读成了数字或字母。

    右边那半还不是省份，不能按「拿掉窄竖画、省份留在第二位」处理。
    两半只隔几个像素，拼回去认成一个省份，剩下的仍是字母加序号时，
    才收成 8 位民用牌。第二位已经是省份的不并，避免把空隙带进完整的省字。
    """
    characters = [dict(item) for item in (recognition.get("characters") or [])]
    if len(characters) != 9 or len(boxes) != 9 or binary is None:
        return None
    lead = characters[0].get("label") or ""
    second = characters[1].get("label") or ""
    third = characters[2].get("label") or ""
    if not (lead.isascii() and lead.isdigit()
            and second.isascii() and second.isalpha()
            and third.isascii() and third.isalpha()):
        return None
    widths = [int(box[2]) for box in boxes]
    heights = [int(box[3]) for box in boxes]
    rest_w = sorted(widths[2:])
    rest_h = sorted(heights[2:])
    typical_w = rest_w[len(rest_w) // 2]
    typical_h = rest_h[len(rest_h) // 2]
    if typical_w <= 0 or typical_h <= 0:
        return None
    # 窄于正常字宽的一半，才不是字行里的「1」。右半也要比正常字窄，才是半个省字。
    if widths[0] >= 0.50 * typical_w or widths[1] >= 0.75 * typical_w:
        return None
    if heights[0] < 0.70 * typical_h:
        return None
    x0, y0, w0, h0 = (int(value) for value in boxes[0])
    x1, y1, w1, h1 = (int(value) for value in boxes[1])
    if x1 < x0:
        return None
    gap = x1 - (x0 + w0)
    if gap < -2 or gap > 8:
        return None
    overlap = min(y0 + h0, y1 + h1) - max(y0, y1)
    if h0 <= 0 or h1 <= 0 or overlap < 0.60 * min(h0, h1):
        return None
    bw = binary
    if getattr(bw, "ndim", 0) == 3:
        bw = cv2.cvtColor(bw, cv2.COLOR_BGR2GRAY)
    ink = np.asarray(bw) > 127
    top, left = max(0, min(y0, y1)), max(0, min(x0, x1))
    bottom = max(y0 + h0, y1 + h1)
    right = max(x0 + w0, x1 + w1)
    height, width = ink.shape[:2]
    glyph = ink[top:min(height, bottom), left:min(width, right)]
    if glyph.size == 0 or glyph.shape[0] < 4 or glyph.shape[1] < 4:
        return None
    from vendor.b_plate.segment_chars import _norm_char
    from vendor.c_char.labels import PROVINCES
    merged_img = _norm_char(glyph)
    rec = recognizer.recognize_chars([merged_img], layout="unrestricted", top_k=3)
    merged = dict((rec.get("characters") or [{}])[0])
    label = merged.get("label") or ""
    similarity = merged.get("similarity")
    if label not in PROVINCES or similarity is None or float(similarity) < 0.80:
        return None
    merged["position"] = 0
    rest = []
    for index, item in enumerate(characters[2:], start=1):
        kept_item = dict(item)
        kept_item["position"] = index
        rest.append(kept_item)
    kept = recognizer._fill_energy_letter([merged] + rest)
    text = "".join(item.get("label", "") for item in kept)
    if not _civilian_eight(text):
        return None
    updated = dict(recognition)
    updated["characters"] = kept
    updated["text"] = text
    updated["character_count"] = 8
    updated["layout"] = "standard"
    return updated, merged_img


def _split_wide_glyph(recognition, recognizer, boxes, binary, chars):
    """7 个字里有一块大约两倍宽，中间有一道浅缝。

    两个字粘成一块时，整牌换阈值常常切不开。只在序号位上、比旁边的字
    宽出一倍、而且缝里的墨明显更少时，从这道缝切开。新的 8 位民用牌
    平均分要到 0.90，并且高于现在这 7 位，才换。读得稳的 7 位不动。
    """
    characters = list(recognition.get("characters") or [])
    if (len(characters) != 7 or len(boxes) != 7 or binary is None
            or len(chars) != 7):
        return None
    widths = [int(box[2]) for box in boxes]
    others = sorted(widths)
    # 最宽的那块先拿开，用剩下的中位宽度当正常字宽。
    wide_index = max(range(7), key=lambda index: widths[index])
    if wide_index < 2:
        return None
    rest = sorted(width for index, width in enumerate(widths) if index != wide_index)
    typical = rest[len(rest) // 2]
    if typical <= 0 or widths[wide_index] < 1.80 * typical:
        return None
    bw = binary
    if getattr(bw, "ndim", 0) == 3:
        bw = cv2.cvtColor(bw, cv2.COLOR_BGR2GRAY)
    ink = np.asarray(bw) > 127
    x, y, w, h = (int(value) for value in boxes[wide_index])
    height, width = ink.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    roi = ink[y0:min(height, y + h), x0:min(width, x + w)]
    if roi.size == 0 or roi.shape[1] < 8:
        return None
    columns = roi.sum(axis=0)
    left = int(roi.shape[1] * 0.30)
    right = int(roi.shape[1] * 0.70)
    if right <= left:
        return None
    cut = left + int(np.argmin(columns[left:right]))
    if float(np.median(columns)) <= 0 or columns[cut] > 0.40 * float(np.median(columns)):
        return None
    from vendor.b_plate.segment_chars import _norm_char
    left_img = _norm_char(roi[:, :cut])
    right_img = _norm_char(roi[:, cut:])
    new_chars = list(chars[:wide_index]) + [left_img, right_img] + list(chars[wide_index + 1:])
    try:
        rec = recognizer.recognize_chars(new_chars, layout="standard", top_k=3)
    except Exception:
        LOG.debug("切开宽字识别失败", exc_info=True)
        return None
    text = rec.get("text") or ""
    new_sim = _mean_similarity(rec)
    if (not _civilian_eight(text) or new_sim < 0.90
            or new_sim <= _mean_similarity(recognition)):
        return None
    x1 = x0 + cut
    left_box = [x0, y0, cut, int(roi.shape[0])]
    right_box = [x1, y0, int(roi.shape[1]) - cut, int(roi.shape[0])]
    new_boxes = [list(box) for box in boxes[:wide_index]]
    new_boxes += [left_box, right_box]
    new_boxes += [list(box) for box in boxes[wide_index + 1:]]
    return rec, new_chars, new_boxes


def _fill_faint_gap(recognition, recognizer, boxes, chars, crop_bgr):
    """7 个字里有一处空档，淡字没有被切出来。

    整牌换阈值时，淡字仍可能低于旁边的字。只在序号里比正常字还宽的那一处
    空档里，找比局部背景更暗的笔画，省份和字母之间的圆点不补。空档里没有
    这种笔画就不补。补上之后必须是 8 位民用牌，平均分仍要到 0.90。淡字会把
    平均分拉低一点，比原来的 7 位低过 0.03 就不换。
    """
    characters = list(recognition.get("characters") or [])
    if (len(characters) != 7 or len(boxes) != 7 or len(chars) != 7
            or crop_bgr is None):
        return None
    widths = [int(box[2]) for box in boxes]
    heights = [int(box[3]) for box in boxes]
    median_width = float(np.median(widths))
    median_height = float(np.median(heights))
    if median_width < 8 or median_height < 8:
        return None
    gaps = [
        int(right[0]) - (int(left[0]) + int(left[2]))
        for left, right in zip(boxes, boxes[1:])
    ]
    serial = [(index, gap) for index, gap in enumerate(gaps) if index >= 2]
    if len(serial) < 2:
        return None
    gap_index, gap = max(serial, key=lambda item: item[1])
    others = [item for index, item in serial if index != gap_index]
    other_median = float(np.median(others))
    if not (1.15 * median_width <= gap <= 1.80 * median_width):
        return None
    if gap < other_median + 24:
        return None
    left, right = boxes[gap_index], boxes[gap_index + 1]
    x0 = int(left[0]) + int(left[2])
    x1 = int(right[0])
    y0 = min(int(left[1]), int(right[1]))
    y1 = max(int(left[1]) + int(left[3]), int(right[1]) + int(right[3]))
    if x1 - x0 < 8 or y1 <= y0:
        return None
    from vendor.b_plate.segment_chars import _norm_char, _normalize_size, to_gray
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    gray = to_gray(_normalize_size(rgb))
    height, width = gray.shape[:2]
    band = gray[max(0, y0):min(height, y1), max(0, x0):min(width, x1)]
    if band.size == 0 or band.shape[1] < 8:
        return None
    blur = cv2.GaussianBlur(band, (0, 0), 8)
    darker = blur.astype(np.int16) - band.astype(np.int16)
    # 平坦空档的最暗像素也只是噪声。要有一截明显暗过背景的笔画才补。
    if float(np.percentile(darker, 95)) < 10:
        return None
    ink = band.astype(np.float32) / (blur.astype(np.float32) + 1.0) <= 0.94
    cols = np.flatnonzero(ink.any(axis=0))
    rows = np.flatnonzero(ink.any(axis=1))
    if len(cols) < 3 or len(rows) < 3:
        return None
    glyph = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if glyph.shape[0] < 0.55 * median_height:
        return None
    if not (0.25 * median_width <= glyph.shape[1] <= 1.80 * median_width):
        return None
    new_chars = list(chars[:gap_index + 1]) + [_norm_char(glyph)]
    new_chars.extend(chars[gap_index + 1:])
    try:
        rec = recognizer.recognize_chars(new_chars, layout="standard", top_k=3)
    except Exception:
        LOG.debug("空档补字识别失败", exc_info=True)
        return None
    text = rec.get("text") or ""
    sim = _mean_similarity(rec)
    current = _mean_similarity(recognition)
    if not _civilian_eight(text) or sim < 0.90 or sim < current - 0.03:
        return None
    slot = [x0, y0, x1 - x0, y1 - y0]
    new_boxes = [list(box) for box in boxes[:gap_index + 1]]
    new_boxes.append(slot)
    new_boxes.extend(list(box) for box in boxes[gap_index + 1:])
    return rec, new_chars, new_boxes


def _tighten_read_box(image_bgr, region, plate, rectify_plate):
    """字已经是 8 位民用牌，框却比字行空出一圈。

    字行外面先留一圈边，再把多余的空白收回去。读数不动，也不把框收到笔画上。
    小窗里切出来的、照白补回来的，框和这张矫正图对不上，不动。
    """
    if region is None or getattr(region, "read_quad", None) is not None:
        return None
    if getattr(region, "washed", False):
        return None
    boxes = [tuple(int(v) for v in box) for box in (plate.get("segmentation") or {}).get("boxes") or []]
    binary = (plate.get("views") or {}).get("binary")
    if binary is None or len(boxes) != 8:
        return None
    height, width = binary.shape[:2]
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[0] + box[2] for box in boxes)
    y1 = max(box[1] + box[3] for box in boxes)
    char_w, char_h = x1 - x0, y1 - y0
    if char_w < 8 or char_h < 8:
        return None
    # 字行四周留边：宽留字宽的一成，高留字高的将近两成。只收回这圈外面的空白。
    keep_x, keep_y = 0.10 * char_w, 0.18 * char_h
    left = max(0.0, x0 - keep_x)
    right = max(0.0, (width - x1) - keep_x)
    top = max(0.0, y0 - keep_y)
    bottom = max(0.0, (height - y1) - keep_y)
    if left + right + top + bottom < 1:
        return None
    try:
        rectified = rectify_plate(image_bgr, region)
        inverse = np.linalg.inv(rectified.transform)
    except Exception:
        LOG.debug("按字行收回空框失败", exc_info=True)
        return None
    crop_h, crop_w = rectified.image.shape[:2]
    plate_crop = plate.get("crop")
    if plate_crop is None or plate_crop.shape[0] != crop_h or plate_crop.shape[1] != crop_w:
        return None
    scale_x, scale_y = crop_w / float(width), crop_h / float(height)
    corners = np.array([
        [left * scale_x, top * scale_y],
        [(width - right) * scale_x, top * scale_y],
        [(width - right) * scale_x, (height - bottom) * scale_y],
        [left * scale_x, (height - bottom) * scale_y],
    ], dtype=np.float32).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(corners, inverse).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(mapped.astype(np.float32))
    image_h, image_w = image_bgr.shape[:2]
    x, y = max(0, int(x)), max(0, int(y))
    w, h = min(image_w - x, int(w)), min(image_h - y, int(h))
    if w < 20 or h < 8:
        return None
    old = plate.get("bbox") or [0, 0, 0, 0]
    old_w, old_h = int(old[2]), int(old[3])
    if w * h >= old_w * old_h:
        return None
    return [x, y, w, h]


def _close_energy_stroke(recognition, recognizer, chars):
    """8 位民用牌的第三位不是 D 或 F，竖画断了一小截。

    只把这一笔合上再认。D 或 F 必须自己排到第一，而且比现在这个字更像，才换。
    不靠放宽 0.05 把第二名扶上去。
    """
    characters = [dict(item) for item in (recognition.get("characters") or [])]
    if len(characters) != 8 or len(chars) < 3:
        return None
    text = "".join(item.get("label") or "" for item in characters)
    if not _civilian_eight(text):
        return None
    slot = characters[2]
    if slot.get("label") in ("D", "F"):
        return None
    current = slot.get("similarity")
    if current is None:
        return None
    from vendor.b_plate.segment_chars import _norm_char, morph
    ink = np.asarray(chars[2]) > 127
    try:
        read = recognizer.recognize_char(_norm_char(morph(ink, 3, "close")), None, top_k=3)
    except Exception:
        LOG.debug("合上第三位笔画失败", exc_info=True)
        return None
    label = read.get("label")
    similarity = read.get("similarity")
    if label not in ("D", "F") or similarity is None or similarity <= current:
        return None
    slot["label"] = label
    slot["similarity"] = similarity
    slot["margin"] = read.get("margin")
    slot["candidates"] = read.get("candidates") or []
    slot["status"] = "needs_review"
    characters[2] = slot
    new_text = "".join(item.get("label") or "" for item in characters)
    if not _civilian_eight(new_text):
        return None
    updated = dict(recognition)
    updated["characters"] = characters
    updated["text"] = new_text
    updated["character_count"] = 8
    return updated


def _drop_glare_fragment(recognition: dict, recognizer, boxes, norm) -> dict | None:
    """9 个字，最左边是一块没有墨迹的红光，后面才是省份。

    这不是窄竖画，也不是落在字行下面的半截牌框。红光把省份挤到第二位，
    序号规则会把省份改成字母，前两位就没有汉字，整牌被丢掉。
    真字再淡也有深色笔画；这块只有红光时才拿掉。省份留在第一位，
    剩下的按 8 位民用牌处理。读不成 8 位民用牌就不动。
    """
    characters = [dict(item) for item in (recognition.get("characters") or [])]
    if len(characters) != 9 or len(boxes) != 9 or norm is None:
        return None
    from vendor.c_char.labels import PROVINCES
    lead = characters[0].get("label") or ""
    province = characters[1].get("label") or ""
    serial = characters[2].get("label") or ""
    if not (lead.isascii() and lead.isalpha() and province in PROVINCES
            and serial.isascii() and serial.isalpha()):
        return None
    if int(boxes[0][0]) > 4:
        return None
    x, y, w, h = (int(value) for value in boxes[0])
    if w <= 0 or h <= 0:
        return None
    height, width = norm.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    roi = norm[y0:min(height, y + h), x0:min(width, x + w)]
    if roi.size == 0 or roi.ndim != 3 or roi.shape[2] < 3:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(roi)
    redder = ((red.astype(np.int16) > green.astype(np.int16) + 15)
              & (red.astype(np.int16) > blue.astype(np.int16) + 15))
    # 同一块牌上的真字最浅也到灰度 131，而且不发红。红光最暗也有 160，一多半像素是红的。
    if int(gray.min()) < 140 or float(redder.mean()) < 0.40:
        return None
    kept = recognizer._fill_energy_letter(characters[1:])
    text = "".join(item.get("label", "") for item in kept)
    if not _civilian_eight(text):
        return None
    updated = dict(recognition)
    updated["characters"] = kept
    updated["text"] = text
    updated["character_count"] = 8
    updated["layout"] = "standard"
    return updated


def _drop_rare_serial(recognition: dict, recognizer, glyphs) -> dict | None:
    """普通绿牌的序号只有字母和数字。

    半个省字或粘在一起的笔画常被认成藏、警这类少见字。序号位改回字母或数字，
    省份仍留在第一位。
    """
    characters = [dict(item) for item in (recognition.get("characters") or [])]
    if len(characters) < 2:
        return None
    from vendor.c_char.labels import DIGITS, LETTERS
    changed = False
    for index, item in enumerate(characters):
        if index == 0 or index >= len(glyphs):
            continue
        label = item.get("label") or ""
        if index == 1:
            if label.isascii() and label.isalpha():
                continue
            allowed = LETTERS
        else:
            if label.isascii():
                continue
            allowed = DIGITS + LETTERS
        replacement = recognizer._read(
            [glyphs[index]], lambda _pos, allowed=allowed: allowed, 3)
        if not replacement or not (replacement[0].get("label") or ""):
            continue
        replacement[0]["position"] = index
        characters[index] = replacement[0]
        changed = True
    if not changed:
        return None
    if len(characters) == 8:
        characters = recognizer._fill_energy_letter(characters)
    updated = dict(recognition)
    updated["characters"] = characters
    updated["text"] = "".join(item.get("label", "") for item in characters)
    updated["character_count"] = len(characters)
    updated["layout"] = "standard"
    return updated


def _washed_read_ok(text: str) -> bool:
    """反光补回来的框，读数要像一块牌：7 到 9 个字，前两位里有汉字。

    只剩一串数字、对不上省份的，是反光把字切散了，不留下。
    """
    if not (7 <= len(text) <= 9):
        return False
    return any(not ch.isascii() for ch in text[:2])


def _one_insertion(shorter: str, longer: str) -> bool:
    """longer 比 shorter 只多一个字符，其余字符顺序不变。"""
    return _inserted_char(shorter, longer) is not None


def _inserted_char(shorter: str, longer: str) -> str | None:
    """longer 只比 shorter 多出来的那一个字符。对不上时返回 None。"""
    if len(longer) != len(shorter) + 1:
        return None
    index = 0
    extra = None
    for char in longer:
        if index < len(shorter) and char == shorter[index]:
            index += 1
        elif extra is None:
            extra = char
        else:
            return None
    if extra is None or index != len(shorter):
        return None
    return extra


def _adds_glyphs(old_boxes, new_boxes) -> bool:
    """第二次去框只能补上缺的字。原来的字框都还在，总数不超过 8 个，才换用新结果。"""
    if not old_boxes or not new_boxes or len(new_boxes) <= len(old_boxes) or len(new_boxes) > 8:
        return False

    def overlaps(old, new) -> bool:
        ox, oy, ow, oh = old
        nx, ny, nw, nh = new
        overlap_x = min(ox + ow, nx + nw) - max(ox, nx)
        overlap_y = min(oy + oh, ny + nh) - max(oy, ny)
        return overlap_x >= 0.5 * min(ow, nw) and overlap_y >= 0.4 * min(oh, nh)

    matched = set()
    for old in old_boxes:
        found = None
        for index, new in enumerate(new_boxes):
            if index not in matched and overlaps(old, new):
                found = index
                break
        if found is None:
            return False
        matched.add(found)
    return True


def _plate_is_small(bbox) -> bool:
    """原图上大约 70×25 的牌。矫正会把小牌放大，所以看检测框，不看矫正后的图。"""
    if bbox is None or len(bbox) < 4:
        return False
    width, height = int(bbox[2]), int(bbox[3])
    if width < height:
        width, height = height, width
    return 48 <= width <= 110 and 16 <= height <= 42 and width / max(height, 1) >= 2.0


def _progress(cb, stage: str, fraction: float, detail: str = "") -> None:
    if cb is None:
        return
    try:
        cb(stage, max(0.0, min(1.0, fraction)), detail)
    except Exception:
        LOG.debug("进度回调异常", exc_info=True)


class PlatePipeline:
    """可复用的识别流水线。初始化只加载一次字符库，之后可被 GUI 工作线程复用。"""

    def __init__(self, library_path: str | Path | None = None, backend=None):
        from vendor.c_char.recognize_chars import CharacterRecognizer

        self.library_path = Path(library_path) if library_path else LIBRARY_PATH
        if not self.library_path.is_file():
            raise UserError("library_missing", f"字符库文件缺失：{self.library_path.name}",
                            str(self.library_path))
        try:
            self.recognizer = CharacterRecognizer(self.library_path)
        except Exception as exc:
            raise UserError("library_invalid", f"字符库加载失败：{exc}", repr(exc)) from exc
        small_path = self.library_path.with_name("library_small.npz")
        self.small_recognizer = None
        if small_path.is_file():
            try:
                self.small_recognizer = CharacterRecognizer(small_path)
            except Exception as exc:
                LOG.warning("小字库未加载，小牌仍用主字库：%s", exc)
        self.backend = backend or load_backend()
        self.library_samples = len(getattr(self.recognizer, "labels", []))
        self.library_classes = len(getattr(self.recognizer, "class_indices", {}))

    # -------------------------------------------------------------- 对外接口
    def recognize_file(self, path: str | Path, progress=None) -> dict:
        _progress(progress, "读取图片", 0.02, Path(path).name)
        t_read = time.perf_counter()
        image = read_image_bgr(path)
        read_ms = elapsed_ms(t_read)
        result = self.recognize_image(image, source=str(path), progress=progress)
        result["timings"]["read_ms"] = read_ms
        result["timings"]["total_ms"] = round(
            result["timings"].get("total_ms", 0.0) + read_ms, 1)
        return result

    def recognize_image(self, image_bgr: np.ndarray, source: str = "", progress=None) -> dict:
        t_all = time.perf_counter()
        h, w = image_bgr.shape[:2]
        warnings: list[str] = []
        plates: list[dict] = []
        rejected = 0

        _progress(progress, "检测车牌", 0.05, f"{w}×{h}")
        t_detect = time.perf_counter()
        try:
            detections = self.backend.detect(image_bgr)
        except Exception as exc:
            LOG.exception("检测模块异常")
            return self._empty_result(source, w, h, t_all,
                                      error={"code": "detect_failed",
                                             "message": f"车牌检测失败：{exc}"})
        detect_ms = elapsed_ms(t_detect)

        if not detections:
            # 白牌贴在浅色背景上时，色块检测会落空。画面本身像一块近景牌就整图来认。
            detections = [{
                "bbox": (0, 0, w, h),
                "quad": None,
                "detect_score": 0.4,
                "plate_score": 0.4,
                "source": "full_frame",
                "_full_frame": True,
            }]

        total = len(detections)
        for i, det in enumerate(detections):
            base = 0.12 + 0.82 * (i / max(1, total))
            _progress(progress, "处理车牌", base, f"第 {i + 1}/{total} 块")
            try:
                plate = self._process_plate(image_bgr, det, i, progress, base, 0.82 / total)
            except Exception as exc:
                LOG.exception("车牌 #%d 处理失败", i + 1)
                warnings.append(f"第 {i + 1} 块车牌处理失败：{exc}")
                continue
            if plate is None:
                rejected += 1
                continue
            if det.get("_full_frame"):
                count = plate.get("segmentation", {}).get("count", 0)
                if plate.get("confidence", 0) < 0.55 or count < 5:
                    plate["_accepted"] = False
            if not plate.pop("_accepted", True):
                rejected += 1
                warnings.append(f"第 {i + 1} 个候选区域识别置信度低，按误检丢弃")
                continue
            plates.append(plate)

        for idx, plate in enumerate(plates, 1):
            plate["index"] = idx
        total_ms = elapsed_ms(t_all)
        timings = {"detect_ms": detect_ms, "total_ms": total_ms}
        if plates:
            timings["recognize_ms"] = round(sum(p["timings"]["total_ms"] for p in plates), 1)
        ok = bool(plates)
        error = None
        if not ok:
            error = {"code": "no_plate", "message": "未检测到车牌，请更换图片或确认车牌清晰完整"}
        _progress(progress, "完成", 1.0, f"共 {len(plates)} 块车牌")
        return {
            "ok": ok,
            "source": source,
            "image_size": (w, h),
            "plate_count": len(plates),
            "plates": plates,
            "rejected": rejected,
            "timings": timings,
            "warnings": warnings,
            "error": error,
        }

    # -------------------------------------------------------------- 单块车牌
    def _process_plate(self, image_bgr, det, index, progress, base, span):
        from vendor.b_plate.plate_color import classify_plate_color, is_dark_text_on_light_plate
        from vendor.b_plate.segment_chars import segment_plate

        t0 = time.perf_counter()
        plate = {
            "index": index + 1,
            "bbox": [int(v) for v in det["bbox"]],
            "quad": np.asarray(det.get("quad"), dtype=np.float32).tolist()
            if det.get("quad") is not None else None,
            "detect_score": float(det.get("detect_score", det.get("plate_score", 0.0))),
            "source": det.get("source", ""),
            "crop": None,
            "color": None,
            "segmentation": None,
            "recognition": None,
            "text": "",
            "confidence": 0.0,
            "warnings": [],
            "timings": {},
            "views": {},
            "chars": [],
        }

        t = time.perf_counter()
        rectified = self.backend.rectify(image_bgr, det)
        plate["timings"]["rectify_ms"] = elapsed_ms(t)
        crop = rectified
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 12:
            plate["warnings"].append("车牌矫正失败")
            plate["status"] = "rectify_failed"
            plate["timings"]["total_ms"] = elapsed_ms(t0)
            plate["_accepted"] = False
            return plate
        crop = strip_plate_frame(rectified)
        plate["crop"] = crop

        # ---- B：颜色
        _progress(progress, "颜色识别", base + span * 0.25, f"第 {index + 1} 块")
        t = time.perf_counter()
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        try:
            color = classify_plate_color(crop_rgb)
        except Exception as exc:
            LOG.warning("颜色识别失败: %s", exc)
            color = {"color": "unknown", "label": "无法判断", "confidence": 0.0, "detail": {}}
            plate["warnings"].append(f"颜色识别失败：{exc}")
        plate["color"] = color
        if color["color"] == "unknown":
            plate["warnings"].append("车牌颜色无法确定")
        plate["timings"]["color_ms"] = elapsed_ms(t)

        # ---- B：字符分割（取 40×20 字符图、位置和过程图）
        _progress(progress, "字符分割", base + span * 0.45, f"第 {index + 1} 块")
        t = time.perf_counter()
        prefer_dark = is_dark_text_on_light_plate(color["color"]) if color["color"] != "unknown" else None
        try:
            # 红字只出现在黑牌上。白牌和蓝牌上抬红会把暖色高光当成笔画。
            lift_red = color["color"] == "black"
            seg = segment_plate(crop, assume_bgr=True, prefer_dark_text=prefer_dark,
                                debug=True, min_char_width_ratio=0.10, lift_red=lift_red)
        except Exception as exc:
            LOG.exception("字符分割失败")
            plate["segmentation"] = {"count": 0, "status": "error", "boxes": [], "chars": [],
                                     "message": str(exc)}
            plate["status"] = "segment_failed"
            plate["warnings"].append(f"字符分割失败：{exc}")
            plate["recognition"] = {"text": "", "status": "segment_failed", "characters": []}
            plate["timings"]["segment_ms"] = elapsed_ms(t)
            plate["timings"]["total_ms"] = elapsed_ms(t0)
            plate["_accepted"] = False
            return plate
        if seg["count"] == 0:
            # 去框把整块牌抹掉时，退回没去框的矫正图。已经切出字的牌不走这里。
            for candidate in (rectified, strip_plate_frame(rectified, keep_interior=True)):
                try:
                    alt_seg = segment_plate(
                        candidate, assume_bgr=True, prefer_dark_text=prefer_dark,
                        debug=True, min_char_width_ratio=0.10, lift_red=lift_red)
                except Exception:
                    LOG.debug("未去框时分割失败", exc_info=True)
                    continue
                if 5 <= alt_seg["count"] <= 10:
                    crop = candidate
                    plate["crop"] = crop
                    seg = alt_seg
                    break
        elif seg["count"] not in (7, 8):
            try:
                alt_seg = segment_plate(
                    strip_plate_frame(rectified, keep_interior=True),
                    assume_bgr=True, prefer_dark_text=prefer_dark,
                    debug=True, min_char_width_ratio=0.10, lift_red=lift_red)
            except Exception:
                LOG.debug("保留框内笔画后分割失败", exc_info=True)
                alt_seg = None
            if alt_seg is not None and _adds_glyphs(seg["boxes"], alt_seg["boxes"]):
                crop = strip_plate_frame(rectified, keep_interior=True)
                plate["crop"] = crop
                seg = alt_seg
        # 矫正会把框向外扩一圈。旁边的深色车身被扩进来之后，整牌阈值把字粘成几块。
        # 绿牌和白牌切不到 7 个字时，退回检测框本身再切。只有收成 8 位民用牌才换上。
        region = det.get("_region")
        if (seg["count"] <= 6 and color["color"] in ("green", "white")
                and region is not None and not getattr(region, "washed", False)
                and getattr(region, "quad", None)):
            saved_quad = region.quad
            points = np.asarray(saved_quad, dtype=np.float32)
            center = points.mean(axis=0)
            factor = getattr(getattr(self.backend, "rectify_plate", None), "EXPAND", 1.12)
            region.quad = ((points - center) / float(factor) + center).tolist()
            try:
                tight_rect = self.backend.rectify(image_bgr, det)
            except Exception:
                LOG.debug("收回外扩失败", exc_info=True)
                tight_rect = None
            finally:
                region.quad = saved_quad
            if isinstance(tight_rect, np.ndarray) and tight_rect.size:
                # 去框有时会把收紧后的字一起抹掉。去框切不成 8 位，就用没去框的图。
                for tight_crop in (strip_plate_frame(tight_rect), tight_rect):
                    try:
                        tight_seg = segment_plate(
                            tight_crop, assume_bgr=True, prefer_dark_text=prefer_dark,
                            debug=True, min_char_width_ratio=0.10, lift_red=lift_red)
                    except Exception:
                        LOG.debug("收回外扩后分割失败", exc_info=True)
                        continue
                    if tight_seg["count"] != 8:
                        continue
                    try:
                        tight_rec = self.recognizer.recognize_chars(
                            tight_seg["chars"], layout="standard", top_k=3)
                    except Exception:
                        LOG.debug("收回外扩后识别失败", exc_info=True)
                        continue
                    tight_text = tight_rec.get("text", "") or ""
                    if (_civilian_eight(tight_text)
                            and _mean_similarity(tight_rec) >= 0.84):
                        crop = tight_crop
                        plate["crop"] = crop
                        seg = tight_seg
                        break
        plate["timings"]["segment_ms"] = elapsed_ms(t)
        plate["segmentation"] = {
            "count": seg["count"],
            "status": seg["status"],
            "boxes": [list(map(int, b)) for b in seg["boxes"]],
            "message": {
                "ok": "",
                "count_abnormal": f"分割出 {seg['count']} 个字符（常见为 7 或 8 个）",
                "no_char": "没有切出任何字符",
            }.get(seg["status"], ""),
        }
        plate["chars"] = seg["chars"]
        stages = seg.get("stages", {})
        if stages:
            norm = stages.get("norm")
            if norm is not None:
                plate["views"]["norm"] = cv2.cvtColor(norm, cv2.COLOR_RGB2BGR)
            bw = stages.get("bw")
            if bw is not None:
                plate["views"]["binary"] = (np.asarray(bw).astype(np.uint8) * 255)
        if seg["count"] == 0:
            length = {"green": 8, "blue": 7, "yellow": 7}.get(color.get("color"))
            chosen = None
            if (length is not None and prefer_dark is not None
                    and not (self.small_recognizer is not None and _plate_is_small(det.get("bbox")))):
                chosen = _best_plate_cut(plate.get("crop"), self.recognizer, length, bool(prefer_dark))
            if chosen is None:
                plate["warnings"].append("未切出字符，可能车牌模糊、反光或边框未去除")
                plate["recognition"] = {"text": "", "status": "no_characters", "characters": []}
                plate["status"] = "segment_empty"
                plate["timings"]["total_ms"] = elapsed_ms(t0)
                plate["_accepted"] = False
                return plate
            _install_plate_cut(plate, seg, chosen)
            seg["chars"] = plate["chars"]
            seg["boxes"] = [tuple(box) for box in plate["segmentation"]["boxes"]]
            seg["status"] = "ok"
            plate["_locked_cut"] = chosen
        if seg["status"] == "count_abnormal":
            plate["warnings"].append(f"字符数异常（{seg['count']} 个），识别结果仅供参考")

        # ---- C：字符识别
        _progress(progress, "字符识别", base + span * 0.75, f"第 {index + 1} 块")
        t = time.perf_counter()
        layout = "standard" if seg["count"] in (7, 8) else "unrestricted"
        use_small = self.small_recognizer is not None and _plate_is_small(det.get("bbox"))
        recognizer = self.small_recognizer if use_small else self.recognizer
        plate["char_library"] = "small" if use_small else "main"
        try:
            recognition = recognizer.recognize_chars(seg["chars"], layout=layout, top_k=3)
        except Exception as exc:
            LOG.exception("字符识别失败")
            recognition = {"text": "", "status": "recognize_failed",
                           "characters": [], "warnings": [str(exc)]}
            plate["warnings"].append(f"字符识别失败：{exc}")
        plate["timings"]["recognize_ms"] = elapsed_ms(t)
        plate["recognition"] = recognition
        plate["text"] = recognition.get("text", "") or ""

        sims = [c.get("similarity") for c in recognition.get("characters", [])
                if c.get("similarity") is not None]
        plate["confidence"] = round(float(np.mean(sims)), 3) if sims else 0.0
        if recognition.get("status") == "needs_review":
            plate["warnings"].append("部分字符匹配分数偏低，建议人工复核")
        if recognition.get("status") == "partial_failure":
            plate["warnings"].append("有字符无法提取特征，已用 ? 占位")

        # 字数不是 7 或 8 只说明牌型不常见，不因此把整块牌丢掉。
        # 只有几乎对不上字符库、或者切出来的块太少时，才当成误检。
        # 整牌 Otsu 会在反光处丢掉细笔画。不够 8 个字时，只有局部阈值刚好多出一个字才整牌换上。
        # 已经是 8 个字时，只替换分差明显更大的字母或数字。
        char_margins = [c.get("margin") for c in recognition.get("characters", [])
                        if c.get("margin") is not None]
        try_local = seg["count"] != 8 or (bool(char_margins) and min(char_margins) < 0.02)
        if try_local:
            try:
                local_seg = segment_plate(
                    crop, assume_bgr=True, prefer_dark_text=prefer_dark,
                    debug=True, min_char_width_ratio=0.10, lift_red=lift_red,
                    threshold="local")
            except Exception:
                LOG.debug("局部阈值分割失败", exc_info=True)
                local_seg = None
            local_rec = None
            if local_seg is not None and local_seg["count"] in (7, 8):
                try:
                    local_rec = recognizer.recognize_chars(
                        local_seg["chars"], layout="standard", top_k=3)
                except Exception:
                    LOG.debug("局部阈值识别失败", exc_info=True)
            current_text = plate["text"]
            local_text = local_rec.get("text", "") if local_rec is not None else ""
            # 局部阈值多切出一个字，而且原来的字都还在，才整牌换上。
            # 不能把本来读对的 7 位牌换成另一串 8 个字。
            inserted_one = (
                local_rec is not None
                and seg["count"] in (6, 7)
                and local_seg["count"] == 8
                and _one_insertion(current_text, local_text)
            )
            # 整牌阈值只剩两三块时，字是连在一起的。局部阈值切出完整 8 位才换上。
            rescued = (
                local_rec is not None
                and seg["count"] <= 4
                and local_seg["count"] == 8
                and _civilian_eight(local_text)
                and _mean_similarity(local_rec) >= 0.84
            )
            if inserted_one or rescued:
                seg = local_seg
                recognition = local_rec
                plate["segmentation"] = {
                    "count": seg["count"],
                    "status": seg["status"],
                    "boxes": [list(map(int, b)) for b in seg["boxes"]],
                    "message": "",
                }
                plate["chars"] = seg["chars"]
                plate["recognition"] = recognition
                plate["text"] = recognition.get("text", "") or ""
            elif (local_rec is not None and seg["count"] == 8
                  and local_seg["count"] == 8):
                changed = False
                if (len(current_text) == 8 and len(local_text) == 8
                        and current_text[1:] == local_text[1:]
                        and current_text[0] != local_text[0]
                        and not current_text[0].isascii()
                        and not local_text[0].isascii()):
                    current = recognition["characters"][0]
                    other = local_rec["characters"][0]
                    if (other.get("similarity") or 0) > (current.get("similarity") or 0) + 0.01:
                        recognition["characters"][0] = other
                        plate["chars"][0] = local_seg["chars"][0]
                        changed = True
                for index, (current, other) in enumerate(
                        zip(recognition["characters"], local_rec["characters"])):
                    if current.get("label") == other.get("label"):
                        continue
                    # 第三位的 D/F 是按 8 位牌的位置留下的。局部阈值常把这一笔抹成 0 或 T，不能改回去。
                    if (index == 2 and current.get("label") in ("D", "F")
                            and other.get("label") in ("0", "T")):
                        continue
                    # 序号里刚按分差从 T 改回的 0，也不要被局部阈值改回去。
                    if (index >= 3 and current.get("label") == "0"
                            and other.get("label") == "T" and current.get("from_zero_alt")):
                        continue
                    # 其余位置只在字母和数字之间换。单独一个省字换成另一个省，上面已经处理。
                    if not (current.get("label", "").isascii() and other.get("label", "").isascii()):
                        continue
                    current_margin = current.get("margin") or 0
                    other_margin = other.get("margin") or 0
                    current_sim = current.get("similarity") or 0
                    other_sim = other.get("similarity") or 0
                    if other_margin > current_margin + 0.01 and other_sim >= current_sim - 0.03:
                        recognition["characters"][index] = other
                        plate["chars"][index] = local_seg["chars"][index]
                        changed = True
                if changed:
                    plate["recognition"] = recognition
                    plate["text"] = "".join(
                        c.get("label", "") for c in recognition["characters"])
        # 字粘成 4 到 6 块时，整牌阈值切在牌面的深浅之间。
        # 已经读对的 7 位、8 位不重切。新结果必须仍是 8 位民用牌。
        if (4 <= seg["count"] <= 6 and plate.get("confidence", 0) >= 0.30
                and color["color"] in ("green", "white")
                and prefer_dark
                and not getattr(det.get("_region"), "washed", False)):
            separated = _separate_glued(plate.get("crop"), recognizer, True)
            if separated is not None:
                recognition, chars, boxes = separated
                seg = {
                    "count": 8,
                    "status": "ok",
                    "boxes": boxes,
                    "chars": chars,
                }
                plate["segmentation"] = {
                    "count": 8,
                    "status": "ok",
                    "boxes": [list(map(int, b)) for b in boxes],
                    "message": "",
                }
                plate["chars"] = chars
                plate["recognition"] = recognition
                plate["text"] = recognition.get("text", "") or ""
        # 7 位里少切了一个字时，同样换阈值、减底色。新的 8 位要到 0.90，
        # 并且高于现在这 7 位，才换。读得稳的 7 位牌不动。
        elif (seg["count"] == 7 and plate.get("confidence", 0) >= 0.30
                and color["color"] in ("green", "white")
                and prefer_dark
                and not getattr(det.get("_region"), "washed", False)):
            separated = _separate_glued(plate.get("crop"), recognizer, True)
            current_sim = _mean_similarity(plate.get("recognition") or {})
            new_sim = _mean_similarity(separated[0]) if separated is not None else 0.0
            if separated is not None and new_sim >= 0.90 and new_sim > current_sim:
                recognition, chars, boxes = separated
                seg = {
                    "count": 8,
                    "status": "ok",
                    "boxes": boxes,
                    "chars": chars,
                }
                plate["segmentation"] = {
                    "count": 8,
                    "status": "ok",
                    "boxes": [list(map(int, b)) for b in boxes],
                    "message": "",
                }
                plate["chars"] = chars
                plate["recognition"] = recognition
                plate["text"] = recognition.get("text", "") or ""
        # 照白补回的牌少一个数字时，原来的局部阈值会把光晕收成第九笔。
        # 笔画略收紧后如果刚好是 8 位民用牌、而且只多出一个字母或数字，才换上。
        if (getattr(det.get("_region"), "washed", False) and seg["count"] == 7
                and len(plate["text"]) == 7 and not plate["text"][0].isascii()
                and plate["text"][1].isascii() and plate["text"][1].isalpha()):
            try:
                tight_seg = segment_plate(
                    crop, assume_bgr=True, prefer_dark_text=prefer_dark,
                    debug=True, min_char_width_ratio=0.10, lift_red=lift_red,
                    threshold="local", local_c=6)
            except Exception:
                LOG.debug("收紧局部阈值失败", exc_info=True)
                tight_seg = None
            tight_rec = None
            if tight_seg is not None and tight_seg["count"] >= 8:
                boxes = list(tight_seg["boxes"])
                chars = list(tight_seg["chars"])
                # 行首行尾比中间的字窄很多的一笔是牌边，不是丢掉的数字。
                while len(boxes) > 8:
                    widths = sorted(box[2] for box in boxes)
                    typical = widths[len(widths) // 2]
                    if boxes[0][2] < 0.40 * typical:
                        boxes.pop(0)
                        chars.pop(0)
                    elif boxes[-1][2] < 0.40 * typical:
                        boxes.pop()
                        chars.pop()
                    else:
                        break
                tight_seg = dict(tight_seg)
                tight_seg["boxes"] = boxes
                tight_seg["chars"] = chars
                tight_seg["count"] = len(boxes)
            if tight_seg is not None and tight_seg["count"] == 8:
                try:
                    tight_rec = recognizer.recognize_chars(
                        tight_seg["chars"], layout="standard", top_k=3)
                except Exception:
                    LOG.debug("收紧局部阈值识别失败", exc_info=True)
            tight_text = tight_rec.get("text", "") if tight_rec is not None else ""
            inserted = _inserted_char(plate["text"], tight_text)
            if (tight_rec is not None and _civilian_eight(tight_text)
                    and inserted is not None and inserted.isascii()
                    and _mean_similarity(tight_rec) >= 0.84):
                seg = tight_seg
                recognition = tight_rec
                plate["segmentation"] = {
                    "count": 8,
                    "status": "ok",
                    "boxes": [list(map(int, b)) for b in tight_seg["boxes"]],
                    "message": "",
                }
                plate["chars"] = tight_seg["chars"]
                plate["recognition"] = recognition
                plate["text"] = tight_text
        trimmed = _drop_border_digit(plate["recognition"], recognizer)
        if trimmed is not None:
            plate["recognition"] = trimmed
            plate["text"] = trimmed.get("text", "") or ""
            if plate.get("chars"):
                plate["chars"] = plate["chars"][1:]
            seg["count"] = 8
            plate["segmentation"]["count"] = 8
            boxes = plate["segmentation"].get("boxes") or []
            if len(boxes) == 9:
                plate["segmentation"]["boxes"] = boxes[1:]
            if plate["segmentation"].get("status") == "count_abnormal":
                plate["segmentation"]["status"] = "ok"
                plate["segmentation"]["message"] = ""
        elif getattr(det.get("_region"), "washed", False):
            # 照白补回来的牌，省份还在，只是被左边一笔挤到了第二位。
            boxes_now = plate["segmentation"].get("boxes") or []
            scrap = _drop_border_scrap(
                plate["recognition"], recognizer, boxes_now)
            if scrap is None:
                scrap = _drop_leading_stroke(
                    plate["recognition"], recognizer, boxes_now)
            if scrap is None:
                scrap = _drop_glare_fragment(
                    plate["recognition"], recognizer, boxes_now,
                    (seg.get("stages") or {}).get("norm"))
            if scrap is not None:
                plate["recognition"] = scrap
                plate["text"] = scrap.get("text", "") or ""
                if plate.get("chars"):
                    plate["chars"] = plate["chars"][1:]
                seg["count"] = 8
                plate["segmentation"]["count"] = 8
                boxes = plate["segmentation"].get("boxes") or []
                if len(boxes) == 9:
                    plate["segmentation"]["boxes"] = boxes[1:]
                if plate["segmentation"].get("status") == "count_abnormal":
                    plate["segmentation"]["status"] = "ok"
                    plate["segmentation"]["message"] = ""

        color_name = (plate.get("color") or {}).get("color")
        washed = getattr(det.get("_region"), "washed", False)
        if color_name in ("green", "white"):
            # 窄竖画后面已经是省份时只拿掉这一笔，不并回省字。照白牌上面已经做过。
            if not washed and plate["segmentation"].get("count") == 9:
                scrap = _drop_leading_stroke(
                    plate["recognition"], recognizer,
                    plate["segmentation"].get("boxes") or [])
                if scrap is not None:
                    plate["recognition"] = scrap
                    plate["text"] = scrap.get("text", "") or ""
                    if plate.get("chars"):
                        plate["chars"] = plate["chars"][1:]
                    seg["count"] = 8
                    plate["segmentation"]["count"] = 8
                    boxes = plate["segmentation"].get("boxes") or []
                    if len(boxes) == 9:
                        plate["segmentation"]["boxes"] = boxes[1:]
                    if plate["segmentation"].get("status") == "count_abnormal":
                        plate["segmentation"]["status"] = "ok"
                        plate["segmentation"]["message"] = ""
            # 省字被切成两半、两半都不是汉字。已经认成省份的窄竖画不并回去。
            joined = _join_split_province(
                plate["recognition"], recognizer,
                plate["segmentation"].get("boxes") or [],
                (plate.get("views") or {}).get("binary"))
            if joined is not None:
                updated, glyph = joined
                plate["recognition"] = updated
                plate["text"] = updated.get("text", "") or ""
                chars_now = list(plate.get("chars") or [])
                if len(chars_now) == 9:
                    plate["chars"] = [glyph] + chars_now[2:]
                boxes_now = list(plate["segmentation"].get("boxes") or [])
                if len(boxes_now) == 9:
                    x0 = min(int(boxes_now[0][0]), int(boxes_now[1][0]))
                    y0 = min(int(boxes_now[0][1]), int(boxes_now[1][1]))
                    x1 = max(int(boxes_now[0][0]) + int(boxes_now[0][2]),
                             int(boxes_now[1][0]) + int(boxes_now[1][2]))
                    y1 = max(int(boxes_now[0][1]) + int(boxes_now[0][3]),
                             int(boxes_now[1][1]) + int(boxes_now[1][3]))
                    union = [x0, y0, x1 - x0, y1 - y0]
                    plate["segmentation"]["boxes"] = [union] + [
                        list(box) for box in boxes_now[2:]]
                plate["segmentation"]["count"] = 8
                seg["count"] = 8
                if plate["segmentation"].get("status") == "count_abnormal":
                    plate["segmentation"]["status"] = "ok"
                    plate["segmentation"]["message"] = ""
            if plate["segmentation"].get("count") == 7:
                split = _split_wide_glyph(
                    plate["recognition"], recognizer,
                    plate["segmentation"].get("boxes") or [],
                    (plate.get("views") or {}).get("binary"),
                    plate.get("chars") or [])
                if split is None and not washed:
                    split = _fill_faint_gap(
                        plate["recognition"], recognizer,
                        plate["segmentation"].get("boxes") or [],
                        plate.get("chars") or [],
                        plate.get("crop"))
                if split is not None:
                    rec, new_chars, new_boxes = split
                    plate["recognition"] = rec
                    plate["text"] = rec.get("text", "") or ""
                    plate["chars"] = new_chars
                    plate["segmentation"]["boxes"] = new_boxes
                    plate["segmentation"]["count"] = 8
                    seg["count"] = 8
                    if plate["segmentation"].get("status") == "count_abnormal":
                        plate["segmentation"]["status"] = "ok"
                        plate["segmentation"]["message"] = ""
        if color_name == "green" or washed:
            rare = _drop_rare_serial(
                plate["recognition"], recognizer, plate.get("chars") or [])
            if rare is not None:
                plate["recognition"] = rare
                plate["text"] = rare.get("text", "") or ""

        closed = _close_energy_stroke(
            plate["recognition"], recognizer, plate.get("chars") or [])
        if closed is not None:
            plate["recognition"] = closed
            plate["text"] = closed.get("text", "") or ""
        # 绿牌 8 位、蓝牌和黄牌 7 位才允许换号码。不过 0.84 / 0.90 就留下原来的号码。
        target = {"green": 8, "blue": 7, "yellow": 7}.get(color_name)
        if target is not None and prefer_dark is not None and plate.get("char_library") == "main":
            chosen = plate.pop("_locked_cut", None)
            if chosen is None:
                chosen = _best_plate_cut(
                    plate.get("crop"), recognizer, target, bool(prefer_dark))
            if chosen is not None:
                _install_plate_cut(plate, seg, chosen)
            elif not _cut_passes(plate.get("recognition") or {}, target):
                # 合格的牌不重切。不过门槛就留原来的号码。检测框不动。
                stroked = _best_stroke_cut(
                    plate.get("crop"), recognizer, target, bool(prefer_dark))
                if stroked is not None:
                    recognition, chars = stroked
                    plate["recognition"] = recognition
                    plate["text"] = recognition.get("text", "") or ""
                    plate["chars"] = chars
                if not _cut_passes(plate.get("recognition") or {}, target):
                    # 合格的牌不扩。比现在更清楚的省字加字母加序号才换。看不清不编号码。
                    wider = _best_wider_quad(
                        image_bgr, det, self.backend, recognizer, target,
                        bool(prefer_dark), bool(lift_red),
                        plate.get("recognition") or {})
                    if wider is not None:
                        recognition, chars = wider
                        plate["recognition"] = recognition
                        plate["text"] = recognition.get("text", "") or ""
                        plate["chars"] = chars
        for item in plate["recognition"].get("characters") or []:
            item.pop("from_zero_alt", None)
            item.pop("zero_alt", None)
        sims = [c.get("similarity") for c in plate["recognition"].get("characters", [])
                if c.get("similarity") is not None]
        if sims:
            plate["confidence"] = round(float(np.mean(sims)), 3)

        text = plate["text"].replace("?", "")
        accepted = bool(text) and plate["confidence"] >= 0.30 and seg["count"] >= 4
        region = det.get("_region")
        if accepted and getattr(region, "washed", False) and not _washed_read_ok(text):
            accepted = False
        plate["_accepted"] = accepted
        plate["status"] = "ok" if accepted else "low_confidence"
        if not accepted:
            plate["warnings"].append("识别结果置信度过低，判定为误检")
        elif (_civilian_eight(text) and color_name == "green"
              and hasattr(self.backend, "rectify_plate")):
            tightened = _tighten_read_box(
                image_bgr, region, plate, self.backend.rectify_plate.rectify_plate)
            if tightened is not None:
                plate["bbox"] = tightened
        plate["timings"]["total_ms"] = elapsed_ms(t0)
        return plate

    # -------------------------------------------------------------- 内部
    @staticmethod
    def _empty_result(source, w, h, t0, detect_ms=0.0, error=None) -> dict:
        return {
            "ok": False,
            "source": source,
            "image_size": (w, h),
            "plate_count": 0,
            "plates": [],
            "rejected": 0,
            "timings": {"detect_ms": detect_ms, "total_ms": elapsed_ms(t0)},
            "warnings": [],
            "error": error or {"code": "no_plate", "message": "未检测到车牌"},
        }


# ------------------------------------------------------------------ 序列化
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def result_to_json(result: dict) -> dict:
    """去掉 numpy 图像，只保留可写入 JSON 的字段（给 GUI 保存、评估复用）。"""
    out = dict(result)
    plates = []
    for p in result.get("plates", []):
        q = {k: v for k, v in p.items() if k not in ("crop", "chars", "views", "_accepted")}
        plates.append(_jsonable(q))
    out["plates"] = plates
    return _jsonable(out)
