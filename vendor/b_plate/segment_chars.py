# -*- coding: utf-8 -*-
"""
segment_chars.py —— 车牌字符分割

处理流程：
    车牌图 -> 尺寸归一化 -> 灰度 -> Otsu 二值化（自动判断极性）
          -> 去边框/铆钉/噪点 -> 形态学闭运算补断笔
          -> 垂直投影切分 -> 合并碎块/拆分粘连 -> 过滤小圆点
          -> 输出按从左到右排序的字符图 + 位置

输入：单块车牌彩色图（BGR 或 RGB）
输出：dict(chars=[图], boxes=[(x,y,w,h)], count=n, status='ok'/'count_abnormal'/'no_char')

说明：全部用 numpy + Pillow 实现，不依赖 OpenCV；函数名与 cv2 方案一一对应，
     若要换回 cv2，只需替换 otsu / morph / connected_components 三个函数。
"""

import numpy as np
from PIL import Image, ImageFilter

CHAR_W, CHAR_H = 20, 40          # 输出字符图的标准尺寸（给 C 同学使用）
STD_H = 140                      # 车牌归一化高度
MIN_FG_RATIO, MAX_FG_RATIO = 0.03, 0.45


# ---------------------------------------------------------------- 基础工具
def to_gray(img, lift_red=False):
    """RGB -> 灰度。黑牌上的红字（使、领）亮度很低，需要时单独抬起来。"""
    arr = np.asarray(img).astype(np.float32)
    if arr.ndim == 3:
        red, green, blue = arr[..., 0], arr[..., 1], arr[..., 2]
        luma = 0.299 * red + 0.587 * green + 0.114 * blue
        if lift_red:
            red_ink = ((red > green + 60) & (red > blue + 60)
                       & (red > 100) & (green < 110) & (blue < 110))
            luma = np.where(red_ink, np.maximum(luma, red * 0.9), luma)
        arr = luma
    return np.clip(arr, 0, 255).astype(np.uint8)


def otsu_threshold(gray):
    """Otsu 自适应阈值，返回阈值 t（前景=gray>t 或 gray<=t，由调用方决定极性）"""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    return _otsu_from_hist(hist)


def _otsu_from_hist(hist):
    total = hist.sum()
    if total <= 0:
        return 0
    sum_all = np.dot(np.arange(256), hist)
    w_b = np.cumsum(hist)
    sum_b = np.cumsum(hist * np.arange(256))
    w_f = total - w_b
    valid = (w_b > 0) & (w_f > 0)
    mean_b = np.divide(sum_b, w_b, out=np.zeros_like(sum_b), where=w_b > 0)
    mean_f = np.divide(sum_all - sum_b, w_f, out=np.zeros_like(sum_b), where=w_f > 0)
    var = np.zeros(256)
    var[valid] = w_b[valid] * w_f[valid] * (mean_b[valid] - mean_f[valid]) ** 2
    return int(np.argmax(var))


def binarize(gray, prefer_dark_text=None, inside_plate=False):
    """
    二值化并自动确定极性。
    prefer_dark_text: True=字符是深色；False=字符是浅色；None=按前景像素占比自动判断。
    返回 (bw, polarity)，bw 中 True 表示"字符像素"。
    """
    t = otsu_threshold(gray)
    dark = gray <= t                 # 深色像素
    ratio_dark = dark.mean()
    # 白框比绿牌亮很多时，第一次 Otsu 切在框和牌面之间，整块牌都变成前景。
    # 只在已经知道是深色字时，再在牌面内部切一刀，把笔画和绿底分开。
    if inside_plate and prefer_dark_text and ratio_dark > MAX_FG_RATIO:
        hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
        hist[t + 1:] = 0
        t2 = _otsu_from_hist(hist)
        strokes = gray <= t2
        if MIN_FG_RATIO <= float(strokes.mean()) <= MAX_FG_RATIO:
            return strokes, True

    if prefer_dark_text is None:
        prefer_dark_text = ratio_dark <= MAX_FG_RATIO

    if prefer_dark_text:
        bw = dark
        if not (MIN_FG_RATIO <= bw.mean() <= MAX_FG_RATIO):
            bw = ~dark
    else:
        bw = ~dark
        if not (MIN_FG_RATIO <= bw.mean() <= MAX_FG_RATIO):
            bw = dark

    return bw, bool(prefer_dark_text)


def morph(bw, size=3, op="close"):
    """形态学；用 PIL 的 Min/Max 滤波器实现（等价于 cv2.erode / cv2.dilate 的方核）"""
    im = Image.fromarray((bw * 255).astype(np.uint8), mode="L")
    if op == "close":
        im = im.filter(ImageFilter.MaxFilter(size)).filter(ImageFilter.MinFilter(size))
    elif op == "open":
        im = im.filter(ImageFilter.MinFilter(size)).filter(ImageFilter.MaxFilter(size))
    elif op == "dilate":
        im = im.filter(ImageFilter.MaxFilter(size))
    elif op == "erode":
        im = im.filter(ImageFilter.MinFilter(size))
    return np.array(im) > 127


def connected_components(bw):
    """
    两遍扫描 + 并查集的连通域标记。
    返回 (labels, n)，labels 中 0 表示背景，1..n 为连通域编号。
    """
    h, w = bw.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(h):
        row = bw[y]
        for x in range(w):
            if not row[x]:
                continue
            up = labels[y - 1, x] if y > 0 else 0
            left = labels[y, x - 1] if x > 0 else 0
            if up and left:
                labels[y, x] = min(up, left)
                union(up, left)
            elif up or left:
                labels[y, x] = up or left
            else:
                labels[y, x] = nxt
                parent.append(nxt)
                nxt += 1

    for y in range(h):
        for x in range(w):
            if labels[y, x]:
                labels[y, x] = find(labels[y, x])
    uniq = np.unique(labels)
    uniq = uniq[uniq > 0]
    remap = {int(v): i + 1 for i, v in enumerate(uniq)}
    for y in range(h):
        for x in range(w):
            if labels[y, x]:
                labels[y, x] = remap[int(labels[y, x])]
    return labels, len(uniq)


def component_boxes(labels, n):
    """连通域列表 [(id, x, y, w, h, area)]"""
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(labels == i)
        if len(xs) == 0:
            continue
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        out.append((i, int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1), int(len(xs))))
    return out


# ---------------------------------------------------------------- 主流程
def _normalize_size(img):
    """按高度归一化，保持长宽比（过高或过扁的车牌会被拉回合理范围）"""
    h, w = img.shape[:2]
    scale = STD_H / float(h)
    nw = max(1, int(round(w * scale)))
    pil = Image.fromarray(img.astype(np.uint8))
    return np.array(pil.resize((nw, STD_H), Image.LANCZOS))


def _glyphs_on_frame(bw):
    """外框连通域里，贴在框线上的那个字。先拆掉框线，再按笔画列收紧，丢掉拖出来的细尾巴。"""
    height, width = bw.shape
    labels, count = connected_components(bw)
    found = []
    for cid, x, y, ww, hh, area in component_boxes(labels, count):
        if not (ww > 0.45 * width and hh > 0.55 * height):
            continue
        comp = (labels == cid).copy()
        for row, fill in enumerate(comp.sum(axis=1)):
            if fill > 0.18 * width:
                comp[row, :] = False
        inner_labels, inner_count = connected_components(comp)
        for _, ix, iy, iww, ihh, iarea in component_boxes(inner_labels, inner_count):
            if ihh < 0.45 * height or iarea < 0.004 * height * width:
                continue
            piece = comp[iy:iy + ihh, ix:ix + iww]
            ink = np.flatnonzero(piece.sum(axis=0) > 0.18 * ihh)
            if len(ink) < 3:
                continue
            ix = int(ix + ink[0])
            iww = int(ink[-1] - ink[0] + 1)
            if iww < 0.035 * width or iww > 0.22 * width:
                continue
            found.append((ix, int(iy), iww, int(ihh)))
    return found


def _fill_frame_gaps(boxes, extras):
    """只在同一行两字之间的大空档里补回贴框的字，不在行首行尾另加碎块。"""
    if not boxes or not extras:
        return boxes, []
    placed = []
    kept = list(boxes)
    for row in _row_groups(boxes):
        ordered = sorted(row, key=lambda item: item[0])
        if len(ordered) < 2:
            continue
        widths = sorted(item[2] for item in ordered)
        heights = sorted(item[3] for item in ordered)
        typical_w = widths[len(widths) // 2]
        typical_h = heights[len(heights) // 2]
        if typical_w < 4:
            continue
        for extra in extras:
            ex, ey, ew, eh = extra
            center = ex + ew / 2.0
            if eh < 0.72 * typical_h or ew > 1.45 * typical_w:
                continue
            for left, right in zip(ordered, ordered[1:]):
                gap_start = left[0] + left[2]
                gap_end = right[0]
                if gap_end - gap_start < 0.80 * typical_w:
                    continue
                if not (gap_start - 2 <= center <= gap_end + 2):
                    continue
                band_top = min(left[1], right[1])
                band_bottom = max(left[1] + left[3], right[1] + right[3])
                ny = max(ey, band_top - 1)
                nb = min(ey + eh, band_bottom + 1)
                nx = max(ex, gap_start)
                nr = min(ex + ew, gap_end)
                if nb - ny < 0.72 * typical_h or nr - nx < 0.45 * typical_w:
                    continue
                if nr - nx > 1.45 * typical_w:
                    continue
                placed.append((int(nx), int(ny), int(nr - nx), int(nb - ny)))
                break
    if not placed:
        return boxes, []
    return kept + placed, placed


def _clean(bw):
    """去掉外框、铆钉和噪点。字本身可以贴着裁切边缘，不能因为贴边被整块删掉。"""
    h, w = bw.shape
    labels, n = connected_components(bw)
    keep = np.zeros_like(bw)
    for (cid, x, y, ww, hh, area) in component_boxes(labels, n):
        # 整圈外框：几乎铺满宽和高
        if ww > 0.45 * w and hh > 0.60 * h:
            continue
        # 角上的框块同时贴着两条边。字最多贴着一条裁切边。
        touches_x = x <= 1 or x + ww >= w - 1
        touches_y = y <= 1 or y + hh >= h - 1
        if touches_x and touches_y and ww < 0.25 * w:
            continue
        # 噪点
        if area < 0.0008 * h * w:
            continue
        # 铆钉和上下边线：又矮又贴着上下
        if hh < 0.22 * h and (y < 0.12 * h or y + hh > 0.88 * h):
            continue
        keep |= (labels == cid)
    return keep


def _project_segments(bw, min_gap=2):
    """垂直投影切分：返回 [(x0, x1)] 列区间"""
    col = bw.sum(axis=0)
    on = col > max(1, 0.02 * bw.shape[0])
    segs, start = [], None
    gap = 0
    for x, v in enumerate(on):
        if v:
            if start is None:
                start = x
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_gap:
                    segs.append((start, x - gap))
                    start = None
    if start is not None:
        segs.append((start, len(on) - 1))
    return segs


def _merge_and_split(segs, bw, target_w):
    """
    合并"笔画断裂"造成的相邻碎块（间距 ≤2px 且合并后不过宽），
    并拆分"字符粘连"造成的过宽块（宽度 > 1.45 标准宽）。
    """
    # 合并：仅当间隙极小，避免把小圆点、细窄字符并进前一个字符
    merged = []
    for (a, b) in segs:
        if merged:
            gap = a - merged[-1][1] - 1
            w_comb = b - merged[-1][0] + 1
            if gap <= 2 and w_comb <= 1.30 * target_w:
                merged[-1] = (merged[-1][0], b)
                continue
        merged.append((a, b))

    # 拆分：过宽块按标准宽等分，切点取投影局部最小处
    out = []
    for (x0, x1) in merged:
        w = x1 - x0 + 1
        if w > 1.45 * target_w:
            k = int(round(w / target_w))
            col = bw[:, x0:x1 + 1].sum(axis=0)
            cuts = [x0]
            for j in range(1, k):
                lo = x0 + int(w * j / k * 0.75)
                hi = x0 + int(w * j / k * 1.25)
                lo, hi = max(lo, x0 + 1), min(hi, x1)
                if hi <= lo:
                    cuts.append(x0 + int(w * j / k))
                else:
                    cuts.append(lo + int(np.argmin(col[lo - x0:hi - x0])))
            cuts.append(x1)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a > 2:
                    out.append((a, b))
        else:
            out.append((x0, x1))
    return out


def _boxes_from_components(bw):
    """字没有粘连、只是因为倾斜而在水平方向重叠时，连通域比垂直投影更准。"""
    height, width = bw.shape
    labels, count = connected_components(bw)
    raw = []
    for _, x, y, ww, hh, area in component_boxes(labels, count):
        if hh < 0.28 * height or ww < 3 or ww > 0.5 * width or area < 0.0015 * height * width:
            continue
        raw.append((int(x), int(y), int(ww), int(hh)))
    if len(raw) < 4:
        return []
    heights = sorted(box[3] for box in raw)
    typical = heights[len(heights) // 2]
    return [box for box in raw if box[3] >= 0.62 * typical]


def _row_target_width(bw, hanzi):
    """这一排自己的字宽。上排汉字接近行高，下排数字用本排已经分开的笔画。"""
    height = bw.shape[0]
    floor = (0.85 if hanzi else 0.50) * height
    widths = []
    for x0, x1 in _project_segments(bw):
        width = x1 - x0 + 1
        if width >= max(3, 0.18 * height):
            widths.append(width)
    solid = [width for width in widths if floor <= width <= 1.6 * floor]
    if solid:
        return float(np.median(solid))
    if len(widths) >= 3 and not hanzi:
        return float(np.median(widths))
    return floor


def _boxes_from_projection(bw, min_char_width_ratio, target_w=None):
    """对一张已经是单行的二值图做垂直投影，得到字符框。"""
    h = bw.shape[0]
    if target_w is None:
        target_w = 0.55 * h
    boxes = []
    for x0, x1 in _merge_and_split(_project_segments(bw), bw, target_w):
        sub = bw[:, x0:x1 + 1]
        ys = np.where(sub)[0]
        if len(ys) == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        hh, ww = y1 - y0 + 1, x1 - x0 + 1
        if hh < 0.32 * h or ww < max(3.0, min_char_width_ratio * target_w):
            continue
        boxes.append((int(x0), y0, int(ww), hh))
    return boxes


def _two_row_cut(bw):
    """双行牌上下两排字之间有一条空谷。单行牌不切。"""
    h, w = bw.shape
    if h < 24 or w / max(h, 1) >= 2.45:
        return None
    row = bw.mean(axis=1)
    kernel = max(3, h // 20)
    smooth = np.convolve(row, np.ones(kernel) / kernel, mode="same")
    lo, hi = int(h * 0.34), int(h * 0.66)
    if hi <= lo:
        return None
    valley = lo + int(np.argmin(smooth[lo:hi]))
    top_peak = float(smooth[:valley].max()) if valley > 2 else 0.0
    bot_peak = float(smooth[valley:].max()) if valley < h - 2 else 0.0
    if min(top_peak, bot_peak) < 0.04:
        return None
    if smooth[valley] > 0.55 * min(top_peak, bot_peak):
        return None
    return valley


def _row_groups(boxes):
    rows = []
    for box in sorted(boxes, key=lambda item: item[1]):
        y, h = box[1], box[3]
        placed = False
        for row in rows:
            ry = sum(item[1] for item in row) / len(row)
            rh = sum(item[3] for item in row) / len(row)
            overlap = min(y + h, ry + rh) - max(y, ry)
            if overlap > 0.5 * min(h, rh):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    return rows


def _drop_stubs(boxes):
    """同一行里明显更矮的碎块是铆钉或裁切残边，不是字。"""
    kept = []
    for row in _row_groups(boxes):
        if len(row) < 3:
            kept.extend(row)
            continue
        heights = sorted(item[3] for item in row)
        typical = heights[len(heights) // 2]
        kept.extend(item for item in row if item[3] >= 0.62 * typical)
    return kept


def _merge_short_row(boxes):
    """上排按上排自己的字宽把切开的笔画拼回去，不用下排数字的宽度。"""
    rows = _row_groups(boxes)
    if len(rows) != 2:
        return boxes
    short = min(rows, key=len)
    merged_rows = []
    for row in rows:
        row = sorted(row, key=lambda item: item[0])
        if len(row) < 2:
            merged_rows.extend(row)
            continue
        row_h = float(np.median([item[3] for item in row]))
        widths = sorted(item[2] for item in row)
        if row is short:
            whole = [item for item in widths if item >= 0.75 * row_h]
            typical = float(np.median(whole)) if whole else row_h * 0.90
        else:
            typical = float(np.median(widths))
        if typical < 4:
            merged_rows.extend(row)
            continue
        merged = [row[0]]
        for box in row[1:]:
            px, py, pw, ph = merged[-1]
            x, y, w, h = box
            gap = x - (px + pw)
            combined = x + w - px
            narrow = pw < 0.9 * typical and w < 0.9 * typical
            if -2 <= gap <= 3 and narrow and combined <= 1.45 * typical:
                top = min(py, y)
                merged[-1] = (px, top, combined, max(py + ph, y + h) - top)
                continue
            merged.append(box)
        merged_rows.extend(merged)
    return merged_rows


def _merge_broken_glyphs(boxes):
    """左右两半中间只隔几像素，而且拼起来不超过这一行里最宽的一块，才是一个被切开的字。"""
    merged_rows = []
    for row in _row_groups(boxes):
        row = sorted(row, key=lambda item: item[0])
        widest = max((item[2] for item in row), default=1)
        merged = []
        for box in row:
            if merged:
                px, py, pw, ph = merged[-1]
                x, y, w, h = box
                gap = x - (px + pw)
                combined = pw + max(gap, 0) + w
                if (0 <= gap <= 4 and combined <= widest
                        and pw < 0.7 * combined and w < 0.7 * combined):
                    ny = min(py, y)
                    nh = max(py + ph, y + h) - ny
                    merged[-1] = (px, ny, combined, nh)
                    continue
            merged.append(box)
        merged_rows.extend(merged)
    return merged_rows


def _reading_order(boxes):
    """同一行按从左到右，上一行排在下一行前面。同行 y 差一两个像素不能打乱左右顺序。"""
    rows = []
    for box in sorted(boxes, key=lambda item: item[1]):
        y, h = box[1], box[3]
        placed = False
        for row in rows:
            ry = sum(item[1] for item in row) / len(row)
            rh = sum(item[3] for item in row) / len(row)
            overlap = min(y + h, ry + rh) - max(y, ry)
            if overlap > 0.5 * min(h, rh):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: item[0]))
    return ordered


def _tighten_single_row(boxes):
    """单行上个别框被铆钉拉高时，收回同一条字带。双行上下不重叠，不动。"""
    if len(boxes) < 4:
        return boxes
    overlap = min(b[1] + b[3] for b in boxes) - max(b[1] for b in boxes)
    if overlap <= 0.5 * max(b[3] for b in boxes):
        return boxes
    tops = sorted(b[1] for b in boxes)
    bots = sorted(b[1] + b[3] for b in boxes)
    med_top, med_bot = tops[len(tops) // 2], bots[len(bots) // 2]
    band = max(8, med_bot - med_top)
    tightened = []
    for x, y, w, h in boxes:
        y1 = y + h
        if y < med_top - 0.12 * band:
            y = med_top
        if y1 > med_bot + 0.12 * band:
            y1 = med_bot
        if y1 - y > 4:
            tightened.append((x, y, w, y1 - y))
    return tightened or boxes


def _local_binarize(gray, c=4):
    """局部阈值。整牌一张 Otsu 会在反光处把细笔画抹掉，局部均值能留下这些笔画。

    c 越大，越暗的像素才算笔画。照白后几乎看不见的数字，c=4 会把光晕也收进来，
    笔画粘成另一个字；略收紧才能分开。
    """
    import cv2
    image = gray.astype(np.uint8)
    if int(image.max()) <= 1:
        image = image * np.uint8(255)
    binary = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 45, int(c))
    return binary > 0, True


def _cut_chars(bw, min_char_width_ratio):
    """从一张字符为真的二值图切出字符框。返回框和补回贴框笔画之后的图。"""
    # 贴在外框上的字会跟着整圈边框被删掉。先记下框里那个字，清框之后只补进字与字之间的空档。
    # 先去掉外框再闭运算。先闭运算会把字和外框粘成一块，随后整块被当成边框删掉。
    raw = bw
    stuck = _glyphs_on_frame(raw)
    bw = _clean(bw)
    bw = morph(bw, 3, "close")
    projected = _boxes_from_projection(bw, min_char_width_ratio)
    components = _boxes_from_components(bw)
    # 投影把倾斜但没有粘连的字并成几大块时，连通域反而一格一字。
    boxes = projected
    if 5 <= len(components) <= 10 and len(components) >= len(projected) + 2:
        boxes = components
    cut = _two_row_cut(bw)
    if cut is not None:
        top_bw, bottom_bw = bw[:cut], bw[cut:]
        top = _boxes_from_projection(
            top_bw, min_char_width_ratio, _row_target_width(top_bw, hanzi=True))
        bottom = [(x, y + cut, w, h) for x, y, w, h in _boxes_from_projection(
            bottom_bw, min_char_width_ratio, _row_target_width(bottom_bw, hanzi=False))]
        two_row = top + bottom
        # 上排按自己的字宽切开之后，块数可以比整牌七等分少。两排都有字就用这个切法。
        if len(top) >= 1 and len(bottom) >= 3 and 4 <= len(two_row) <= 8:
            boxes = two_row
    boxes = _tighten_single_row(boxes)
    boxes, restored = _fill_frame_gaps(boxes, stuck)
    for x, y, ww, hh in restored:
        bw[y:y + hh, x:x + ww] |= raw[y:y + hh, x:x + ww]
    boxes = _drop_stubs(boxes)
    boxes = _merge_broken_glyphs(boxes)
    boxes = _merge_short_row(boxes)
    boxes = _reading_order(boxes)
    return boxes, bw


def segment_plate(img, assume_bgr=False, prefer_dark_text=None, debug=False,
                  min_char_width_ratio=0.25, lift_red=False, threshold="otsu",
                  local_c=4):
    """
    分割单块车牌。

    参数
    ----
    img : 彩色车牌图（numpy 数组或 PIL.Image）
    assume_bgr : 输入是否为 BGR 顺序
    prefer_dark_text : 是否深色字符；None 表示自动判断
    debug : 为 True 时返回中间过程图
    min_char_width_ratio : 字符最小宽度 / 标准字符宽。默认 0.25 与 B 原实现一致；
        D 集成时传 0.10，避免数字“1”被当成噪点过滤掉（见 D 部分报告）。

    返回 dict：
        chars   : [numpy 数组]，按从左到右排序，已归一化到 CHAR_H x CHAR_W
        boxes   : [(x, y, w, h)]，原车牌坐标系
        count   : 字符个数
        status  : 'ok' / 'count_abnormal' / 'no_char'
        stages  : 中间过程图（debug=True 时）
    """
    if isinstance(img, Image.Image):
        img = np.array(img.convert("RGB"))
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if assume_bgr:
        img = img[..., ::-1]

    norm = _normalize_size(img)
    gray = to_gray(norm, lift_red=lift_red)

    if threshold == "local":
        bw, polarity = _local_binarize(gray, local_c)
    else:
        bw, polarity = binarize(gray, prefer_dark_text)
    boxes, bw = _cut_chars(bw, min_char_width_ratio)
    # 整牌只剩几块时，第一次阈值多半切在白框和绿底之间。牌面内部再切一刀，
    # 只有刚好得到 8 个字才换上。7 个字留给后面的局部阈值去补，避免盖掉本来能补对的牌。
    if (threshold == "otsu" and prefer_dark_text and len(boxes) <= 4):
        alt_bw, _ = binarize(gray, True, inside_plate=True)
        alt_boxes, alt_cut = _cut_chars(alt_bw, min_char_width_ratio)
        if len(alt_boxes) == 8:
            boxes, bw = alt_boxes, alt_cut

    chars = []
    for (x, y, ww, hh) in boxes:
        crop = bw[y:y + hh, x:x + ww]
        chars.append(_norm_char(crop))

    count = len(chars)
    if count == 0:
        status = "no_char"
    elif count in (7, 8):
        status = "ok"
    else:
        status = "count_abnormal"

    result = {"chars": chars, "boxes": boxes, "count": count, "status": status}
    if debug:
        result["stages"] = {"norm": norm, "gray": gray, "bw": bw, "polarity": polarity}
    return result


def _norm_char(crop):
    """字符图归一化到固定尺寸（保持长宽比，居中补边）"""
    h, w = crop.shape
    if h == 0 or w == 0:
        return np.zeros((CHAR_H, CHAR_W), dtype=np.uint8)
    scale = min((CHAR_H - 4) / h, (CHAR_W - 4) / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    im = Image.fromarray((crop * 255).astype(np.uint8), mode="L")
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("L", (CHAR_W, CHAR_H), 0)
    canvas.paste(im, ((CHAR_W - nw) // 2, (CHAR_H - nh) // 2))
    return np.array(canvas)


if __name__ == "__main__":
    import sys
    from PIL import Image as _I

    if len(sys.argv) < 2:
        print("用法: python segment_chars.py <车牌图片>")
        sys.exit(1)
    for p in sys.argv[1:]:
        arr = np.array(_I.open(p).convert("RGB"))
        r = segment_plate(arr, debug=True)
        print("%-28s 字符数=%d  状态=%s  极性=%s"
              % (p.split("/")[-1], r["count"], r["status"],
                 "深色字" if r["stages"]["polarity"] else "浅色字"))
        print("    boxes:", r["boxes"])
