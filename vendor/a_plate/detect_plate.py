# -*- coding: utf-8 -*-
"""
detect_plate.py —— A 模块：车牌检测与定位
==========================================
方法：颜色(HSV) + 边缘(Sobel) + 形态学 双通道候选 → 几何筛选 → 字符纹理验证 → 综合评分 → NMS 去重。
不依赖神经网络，可解释、离线可运行；蓝/黄/绿/白底车牌均覆盖。

对外接口（D 集成时只调用这一个函数）：
    detect_plates(image_bgr: np.ndarray) -> list[PlateRegion]
    * 坐标全部对应原图；无车牌时返回 []。
    * 结果按 score 降序排列。

独立运行：
    python detect_plate.py 图片路径 [--out 输出目录]
"""

import argparse
import math

import cv2
import numpy as np

from plate_common import (PlateRegion, load_image, save_image,
                          regions_to_json, order_quad)

# ---------------- 可调参数（E 调参时改这里，勿散落各处） ----------------
DETECT_LONG_SIDE = 1024      # 检测前把长边缩到该尺寸（坐标返回前会换算回原图）
MIN_PLATE_W = 60             # 原图中车牌最小宽度（像素），过小视为噪声
MIN_PLATE_H = 16             # 原图中车牌最小高度（像素）
RATIO_RANGE = (1.7, 4.8)     # 最终验收长宽比（标准牌 3.14，新能源 3.43）
RATIO_INIT = (1.6, 4.6)      # 初筛范围（与验收一致）
# 两行黄牌（大车、摩托、非机动车）可以接近正方形。别的颜色不放这么低。
YELLOW_MIN_RATIO = 1.02
IDEAL_RATIO = 3.2            # 评分用的理想长宽比
RATIO_SIGMA = 0.7            # 长宽比评分的高斯宽度（越小越偏好标准牌）
SCORE_THRESH = 0.45          # 综合得分阈值，低于则丢弃
NMS_IOU = 0.3                # 去重 IoU 阈值
MAX_PLATES = 8               # 单图最多返回车牌数（防误检爆炸）
FULL_WIDTH_FRAC = 0.95       # 候选框宽超过图宽该比例视为背景色带，拒绝

# HSV 底色范围（OpenCV H:0-179, S/V:0-255）。B 的颜色识别可参考但独立实现。
# 蓝色放宽 S/V 下限以覆盖阴影/褪色蓝牌（实测真实蓝牌可低至 S≈40,V≈85）。
COLOR_RANGES = {
    "blue":   [((95, 35, 40), (130, 255, 255))],
    "yellow": [((15, 90, 80), (35, 255, 255))],
    "green":  [((38, 50, 50), (90, 255, 255))],   # 新能源渐变绿的宽松范围
    "white":  [((0, 0, 160), (179, 55, 255))],
}
MIN_COLOR_RATIO = 0.30       # 底色覆盖率门槛：低于此值视为无明确牌色的背景纹理


def _color_masks(hsv: np.ndarray) -> dict:
    masks = {}
    for name, ranges in COLOR_RANGES.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        masks[name] = m
    return masks


def _edge_mask(gray: np.ndarray) -> np.ndarray:
    """竖直边缘密集区（车牌字符区特征）→ 形态学闭运算连成块。"""
    blur = cv2.bilateralFilter(gray, 9, 60, 60)
    sobel = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=3)
    sobel = cv2.convertScaleAbs(sobel)
    _, bw = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    w = gray.shape[1]
    kw, kh = max(9, int(w * 0.017)), max(3, int(w * 0.004))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (kw // 2, kh)))
    return opened


def _quad_norm(quad: np.ndarray):
    """规范化 quad：保证 0→1 为长边，返回 (quad, w, h, angle)。"""
    quad = np.asarray(quad, dtype=np.float32)
    e_top = np.linalg.norm(quad[1] - quad[0])
    e_left = np.linalg.norm(quad[3] - quad[0])
    if e_left > e_top:
        quad = np.roll(quad, -1, axis=0)
        e_top, e_left = e_left, e_top
    angle = math.degrees(math.atan2(quad[1][1] - quad[0][1],
                                    quad[1][0] - quad[0][0]))
    if angle > 90:
        angle -= 180
    if angle < -90:
        angle += 180
    return quad, float(e_top), float(e_left), float(angle)


def _rect_geometry(rect):
    """minAreaRect → (quad 排序角点, w_long, h_short, angle_deg)。"""
    return _quad_norm(order_quad(cv2.boxPoints(rect)))


def _rot_crop(img: np.ndarray, quad: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, m, (out_w, out_h))


def _mask_ratio_in_quad(mask: np.ndarray, quad: np.ndarray) -> float:
    """quad 区域内 mask 命中像素占比（颜色覆盖率）。"""
    crop = _rot_crop(mask, quad, 120, 40)
    return float(np.count_nonzero(crop)) / crop.size


def _refine_quad(mask: np.ndarray, quad: np.ndarray):
    """用底色掩码把粗候选框收紧到真实车牌边界。返回 (quad, 填充率)，失败返回 None。
    填充率 = 掩码轮廓面积 / 外接矩形面积；车牌≈0.95，与背景色块粘连时明显偏低。"""
    cw, ch = 160, 50
    dst = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]],
                   dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    crop = cv2.warpPerspective(mask, m, (cw, ch))
    crop = cv2.morphologyEx(crop, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)))
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(biggest)
    if area < 0.25 * cw * ch:
        return None
    rect = cv2.minAreaRect(biggest)
    fill = area / max(1.0, rect[1][0] * rect[1][1])
    box = cv2.boxPoints(rect)
    inv = np.linalg.inv(m)
    pts = np.hstack([box, np.ones((4, 1))]) @ inv.T
    return order_quad(pts[:, :2] / pts[:, 2:3]), float(fill)


def _edge_extent(ecrop: np.ndarray):
    """找边缘图中“字符区域”的行列范围。
    只保留连续 >=4 行/列的活跃带，排除背景色块边界这类孤立细线。"""
    h, w = ecrop.shape
    col = ecrop.mean(axis=0) / 255.0
    row = ecrop.mean(axis=1) / 255.0

    def extent(profile, min_run):
        active = profile > 0.10
        keep = np.zeros_like(active)
        run_start = None
        for i, a in enumerate(active):
            if a and run_start is None:
                run_start = i
            elif not a and run_start is not None:
                if i - run_start >= min_run:
                    keep[run_start:i] = True
                run_start = None
        if run_start is not None and len(active) - run_start >= min_run:
            keep[run_start:] = True
        idx = np.nonzero(keep)[0]
        return (int(idx[0]), int(idx[-1])) if len(idx) else None

    ce = extent(col, 4)
    re = extent(row, 4)
    if ce is None or re is None:
        return None
    return ce[0], ce[1], re[0], re[1]


def _tighten_by_texture(gray: np.ndarray, edge: np.ndarray, quad: np.ndarray):
    """候选框与背景色块粘连时，用字符边缘的活动范围反推整牌位置。
    字符带约占牌宽 95%，牌高按标准长宽比反推。返回收紧 quad 或 None。"""
    e_top = np.linalg.norm(quad[1] - quad[0])
    e_left = np.linalg.norm(quad[3] - quad[0])
    ratio = max(e_top, e_left) / max(1.0, min(e_top, e_left))
    cw = 240
    ch = max(30, int(round(cw / ratio)))
    dst = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]],
                   dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    ecrop = cv2.warpPerspective(edge, m, (cw, ch))
    # 闭运算连通字符笔画，避免行/列剖面稀疏导致字符带范围被低估
    ecrop = cv2.morphologyEx(ecrop, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    ext = _edge_extent(ecrop)
    if ext is None:
        return None
    x0, x1, y0, y1 = ext
    char_w, char_h = x1 - x0 + 1, y1 - y0 + 1
    if char_w > 0.92 * cw and char_h > 0.92 * ch:
        return None  # 边缘已铺满候选框，无需收紧
    # 字符带约占领牌宽 95%；牌高按标准长宽比反推（Sobel 对横笔画不敏感，
    # 直接用字符带高度会低估），并不小于字符带高度/0.55 以防切字
    pw = char_w / 0.95
    ph = max(pw / IDEAL_RATIO, char_h / 0.55)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx0 = max(0, cx - pw / 2)
    by0 = max(0, cy - ph / 2)
    bx1 = min(cw - 1, cx + pw / 2)
    by1 = min(ch - 1, cy + ph / 2)
    if (bx1 - bx0) * (by1 - by0) > 0.9 * cw * ch:
        return None
    box = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]],
                   dtype=np.float64)
    inv = np.linalg.inv(m)
    pts = np.hstack([box, np.ones((4, 1))]) @ inv.T
    return order_quad(pts[:, :2] / pts[:, 2:3])


def _tighten_wide_by_chars(gray: np.ndarray, quad: np.ndarray):
    """宽条颜色候选（车牌与同色草丛/背景粘成宽条）专用：
    滑动窗口用连通域字符数定位车牌子区域，再外扩边距覆盖整牌两端字符。
    仅对 ratio>4.6 的宽条调用。返回收紧 quad 或 None。"""
    e_top = np.linalg.norm(quad[1] - quad[0])
    e_left = np.linalg.norm(quad[3] - quad[0])
    ratio = max(e_top, e_left) / max(1.0, min(e_top, e_left))
    cw = 240
    ch = max(30, int(round(cw / ratio)))
    dst = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]],
                   dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    gcrop = cv2.warpPerspective(gray, m, (cw, ch))
    best, best_score = None, 0.0
    for s in (0.95, 0.8, 0.65):
        wh = int(ch * s)
        ww = int(wh * 4.0)  # 新能源宽牌长宽比可达 4+
        if ww > cw or wh < 18:
            continue
        area_frac = (ww * wh) / (cw * ch)
        for y in range(0, ch - wh + 1, max(2, ch // 8)):
            for x in range(0, cw - ww + 1, max(2, cw // 20)):
                win = gcrop[y:y + wh, x:x + ww]
                cc = _cc_char_count(win)
                # 绿牌笔画连在一起时连通域很少，但竖直投影仍有一串字峰。
                evidence = cc
                if cc < 5:
                    bands = _char_band_count(win)
                    if not (8 <= bands <= 16):
                        continue
                    evidence = bands
                sc = math.exp(-((evidence - 9.0) / 3.0) ** 2) * (0.7 + 0.3 * area_frac)
                if sc > best_score:
                    best_score, best = sc, (x, y, ww, wh)
    if best is None:
        return None
    x, y, ww, wh = best
    bx0 = max(0, x - ww * 0.10)
    by0 = max(0, y - wh * 0.15)
    bx1 = min(cw - 1, x + ww * 1.12)
    by1 = min(ch - 1, y + wh * 1.15)
    box = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64)
    inv = np.linalg.inv(m)
    pts = np.hstack([box, np.ones((4, 1))]) @ inv.T
    return order_quad(pts[:, :2] / pts[:, 2:3])


def _find_plate_window(gray: np.ndarray, green_mask: np.ndarray, quad: np.ndarray):
    """绿牌和车身粘在一起时，整块的连通域数是 0。

    只在这块里面找。窗必须有车牌的大小和一串字峰，绿底也要实。
    找不到就仍然丢掉这块，不把车身收成车牌。
    """
    height, width = gray.shape[:2]
    xs, ys = quad[:, 0], quad[:, 1]
    pad_y = int(0.22 * max(1.0, ys.max() - ys.min()))
    pad_x = int(0.08 * max(1.0, xs.max() - xs.min()))
    x0 = max(0, int(np.floor(xs.min())) - pad_x)
    y0 = max(0, int(np.floor(ys.min())) - pad_y)
    x1 = min(width, int(np.ceil(xs.max())) + pad_x)
    y1 = min(height, int(np.ceil(ys.max())) + pad_y)
    if x1 - x0 < 120 or y1 - y0 < 40:
        return None
    band = gray[y0:y1, x0:x1]
    mask = green_mask[y0:y1, x0:x1]
    crop_h, crop_w = band.shape
    best_score, best = 0.0, None
    heights = []
    for scale in (0.28, 0.4, 0.55, 0.75, 0.95):
        wh = int(crop_h * scale)
        if wh >= 36:
            heights.append(wh)
    for wh in sorted(set(heights)):
        for aspect in (2.8, 3.2, 3.6):
            ww = int(wh * aspect)
            if ww < 110 or ww > crop_w or wh > crop_h:
                continue
            step_x = max(8, ww // 8)
            step_y = max(6, wh // 6)
            for top in range(0, crop_h - wh + 1, step_y):
                for left in range(0, crop_w - ww + 1, step_x):
                    window = band[top:top + wh, left:left + ww]
                    green = float(np.count_nonzero(mask[top:top + wh, left:left + ww])) / (ww * wh)
                    if green < 0.45:
                        continue
                    bands = _char_band_count(window)
                    if not (8 <= bands <= 16):
                        continue
                    count = _cc_char_count(window)
                    if count < 3 and bands < 12:
                        continue
                    evidence = bands if count < 5 else (bands + count) / 2.0
                    # 同样有字峰时，取更大的那块。小窗放大后也会凑出一串峰。
                    score = math.exp(-((evidence - 11.0) / 3.5) ** 2) * green * ww * wh
                    if score > best_score:
                        best_score = score
                        best = (left, top, ww, wh)
    if best is None:
        return None
    left, top, ww, wh = best
    ax, ay = x0 + left, y0 + top
    return np.array([[ax, ay], [ax + ww - 1, ay],
                     [ax + ww - 1, ay + wh - 1], [ax, ay + wh - 1]], dtype=np.float32)


def _ring_color(masks: dict, quad: np.ndarray) -> str:
    """用候选框外环（牌面底色所在）判定底色线索，避免白色字符干扰。"""
    best, best_r = "unknown", 0.2
    for name, m in masks.items():
        crop = _rot_crop(m, quad, 120, 40)
        ring = np.concatenate([crop[:5].ravel(), crop[-5:].ravel(),
                               crop[:, :5].ravel(), crop[:, -5:].ravel()])
        r = float(np.count_nonzero(ring)) / ring.size
        if name != "white" and r > best_r:
            best, best_r = name, r
        elif name == "white" and r > max(best_r, 0.5):
            best, best_r = name, r
    return best


def _texture_score(gray_crop: np.ndarray) -> float:
    """字符纹理得分 0~1：车牌字符在水平方向产生多次明暗跳变。"""
    g = cv2.resize(gray_crop, (160, 50))
    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    col = np.abs(sx).mean(axis=0)
    if col.max() < 1e-3:
        return 0.0
    col = col / col.max()
    active = col > 0.25
    transitions = int(np.count_nonzero(active[1:] != active[:-1]))
    coverage = float(active.mean())
    # 7~8 个字符大约产生 12~20 次跳变；过少=空白/纯色块，过多=栅格噪声
    t_score = 1.0 if 10 <= transitions <= 34 else max(0.0, 1.0 - abs(transitions - 20) / 20.0)
    c_score = min(1.0, coverage / 0.45)
    return 0.7 * t_score + 0.3 * c_score


def _char_band_count(gray_crop: np.ndarray) -> int:
    """估计字符峰数：车牌 7~8 个字符（汉字多笔画会拆出多峰，实测 8~14）。
    广告牌大字、字符碎片(≤4峰)、纯色块(0~1峰) 会被过滤。"""
    g = cv2.resize(gray_crop, (200, 60))
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) > bw.size / 2:
        bw = cv2.bitwise_not(bw)  # 统一为“字符=白”
    col = bw[9:51, 6:194].mean(axis=0) / 255.0  # 去上下边框带、左右边缘
    col = np.convolve(col, np.ones(3) / 3, mode="same")
    peaks = []
    for i in range(1, len(col) - 1):
        if col[i] >= col[i - 1] and col[i] > col[i + 1] and col[i] > 0.30:
            peaks.append(i)
    merged = []
    for p in peaks:
        if merged and p - merged[-1] < 8:
            if col[p] > col[merged[-1]]:
                merged[-1] = p
        else:
            merged.append(p)
    return len(merged)


def _cc_char_count(gray_crop: np.ndarray) -> int:
    """连通域字符计数：统计字符形状的连通域个数。
    真实车牌 7~8 个字符（汉字断笔会略多，实测 6~10）；
    背景色块/广告牌大字/字符碎片通常 ≤2，据此区分。"""
    g = cv2.resize(gray_crop, (200, 60))
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) > bw.size / 2:
        bw = cv2.bitwise_not(bw)  # 统一为“字符=白”
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    cnt = 0
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if 0.30 * 60 <= h <= 0.95 * 60 and 3 <= w <= 45 and w < 1.4 * h and a > 40:
            cnt += 1
    return cnt


def _char_layout_ok(gray_crop: np.ndarray) -> bool:
    """字符带高度验证：排除“字符只占中间一小段”的整块广告牌/车身文字。
    真实车牌紧贴裁剪时字符带可铺满牌高（跨度≈1.0），故只设下限不设上限。
    用字符行（前景占比>0.06）的跨度衡量；纯背景或字符占比过低的区域被排除。"""
    g = cv2.resize(gray_crop, (200, 60))
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) > bw.size / 2:
        bw = cv2.bitwise_not(bw)
    row = bw.mean(axis=1) / 255.0
    idx = np.nonzero(row > 0.06)[0]
    if not len(idx):
        return False
    span_frac = (idx[-1] - idx[0] + 1) / len(row)
    return span_frac >= 0.40


def _candidates_from_mask(mask: np.ndarray, close_kw: int, close_kh: int):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kw, close_kh))
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.minAreaRect(c) for c in contours
            if cv2.contourArea(c) > 150]


def _iou_quad_bbox(b1, b2) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    iy = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    inter = ix * iy
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def detect_plates(image_bgr: np.ndarray, verbose: bool = False) -> list:
    """检测图中所有车牌。返回 list[PlateRegion]，坐标对应原图，无车牌返回 []。
    verbose=True 时打印每个候选的筛选过程（调试用）。"""
    def log(msg):
        if verbose:
            print("   ", msg)
    if image_bgr is None or image_bgr.size == 0:
        return []
    h0, w0 = image_bgr.shape[:2]
    scale = min(1.0, DETECT_LONG_SIDE / max(h0, w0))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale) if scale < 1.0 else image_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    masks = _color_masks(hsv)
    edge = _edge_mask(gray)

    kw = max(9, int(small.shape[1] * 0.015))
    kh = max(3, int(small.shape[1] * 0.004))
    # 颜色通道用更小的闭运算核：车牌底色本身连通，核太大会把邻近同色背景并入
    ckw, ckh = max(5, int(small.shape[1] * 0.006)), max(3, int(small.shape[1] * 0.003))
    raw = []  # (rect, channel, color_name)
    for name, m in masks.items():
        for r in _candidates_from_mask(m, ckw, ckh):
            raw.append((r, "color", name))
    for r in _candidates_from_mask(edge, kw, kh):
        raw.append((r, "edge", None))

    results = []
    for rect, channel, cname in raw:
        quad, w, h, angle = _rect_geometry(rect)
        tag = f"{channel}/{cname} bbox~({int(quad[:,0].min()/scale)},{int(quad[:,1].min()/scale)},{int(w/scale)},{int(h/scale)})"
        if h < 5:
            continue
        ratio = w / h
        # 颜色通道允许宽条（车牌与同色背景粘连）进入，后续用字符窗口收紧
        upper = 6.5 if channel == "color" else RATIO_INIT[1]
        lower = YELLOW_MIN_RATIO if channel == "color" and cname == "yellow" else RATIO_INIT[0]
        if not (lower <= ratio <= upper):
            log(f"{tag} 拒绝:长宽比{ratio:.2f}")
            continue
        if abs(angle) > 45:  # 过大倾角暂不支持（报告中说明局限）
            log(f"{tag} 拒绝:倾角{angle:.1f}")
            continue
        ow, oh = w / scale, h / scale
        if ow < MIN_PLATE_W or oh < MIN_PLATE_H:
            log(f"{tag} 拒绝:尺寸{ow:.0f}x{oh:.0f}")
            continue

        # 宽条颜色候选：用字符窗口搜索收紧到车牌子区域
        if channel == "color" and ratio > RATIO_RANGE[1]:
            wq = _tighten_wide_by_chars(gray, quad)
            if wq is None:
                log(f"{tag} 拒绝:宽条无字符窗口")
                continue
            quad, w, h, angle = _quad_norm(wq)
            ratio = w / h
            if not (RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]):
                log(f"{tag} 拒绝:宽条收紧后长宽比{ratio:.2f}")
                continue

        # 颜色覆盖率（各底色取最大）
        color_ratios = {n: _mask_ratio_in_quad(m, quad) for n, m in masks.items()}
        best_color = max(color_ratios, key=color_ratios.get)
        color_ratio = color_ratios[best_color]

        # 用底色掩码收紧候选框。新能源牌左黄右绿，只按面积最大的一种颜色收紧会切掉另一半。
        fill = 1.0
        plate_mask = None
        for name, mask in masks.items():
            if name == "white" or color_ratios[name] < 0.08:
                continue
            plate_mask = mask if plate_mask is None else cv2.bitwise_or(plate_mask, mask)
        if color_ratio > 0.30 and plate_mask is not None:
            refined = _refine_quad(plate_mask, quad)
            if refined is not None:
                rq, fill = refined
                rq, e_top, e_left, a2 = _quad_norm(rq)
                if min(e_top, e_left) >= 5:
                    r2 = max(e_top, e_left) / min(e_top, e_left)
                    if (RATIO_RANGE[0] <= r2 <= RATIO_RANGE[1]
                            and e_top / scale >= MIN_PLATE_W
                            and e_left / scale >= MIN_PLATE_H
                            and cv2.contourArea(rq.astype(np.float32))
                            >= 0.35 * cv2.contourArea(quad.astype(np.float32))):
                        quad, w, h, ratio, angle = rq, e_top, e_left, r2, a2

        # 掩码填充率低（L形粘连）或候选过宽（实心同色背景并入）→ 用字符边缘范围反推整牌
        if fill < 0.82 or ratio > 4.2:
            tq = _tighten_by_texture(gray, edge, quad)
            if tq is not None:
                tq, e_top, e_left, a2 = _quad_norm(tq)
                if min(e_top, e_left) >= 5:
                    r2 = max(e_top, e_left) / min(e_top, e_left)
                    if (RATIO_RANGE[0] <= r2 <= RATIO_RANGE[1]
                            and e_top / scale >= MIN_PLATE_W
                            and e_left / scale >= MIN_PLATE_H):
                        quad, w, h, ratio, angle = tq, e_top, e_left, r2, a2

        # 收紧后按严格长宽比/尺寸/倾角验收（初筛宽松，此处把关）
        lower = YELLOW_MIN_RATIO if cname == "yellow" else RATIO_RANGE[0]
        if not (lower <= ratio <= RATIO_RANGE[1]):
            log(f"{tag} 拒绝:收紧后长宽比{ratio:.2f}")
            continue
        if w / scale < MIN_PLATE_W or h / scale < MIN_PLATE_H or abs(angle) > 45:
            log(f"{tag} 拒绝:收紧后尺寸/倾角")
            continue

        # 收紧后重新统计颜色；底色线索用外环判定（白色字符不算底色）
        color_ratios = {n: _mask_ratio_in_quad(m, quad) for n, m in masks.items()}
        best_color = max(color_ratios, key=color_ratios.get)
        color_ratio = color_ratios[best_color]
        hint = _ring_color(masks, quad)
        # 外环落在白框上时认不出底色，但框内已经有大片蓝、黄或绿。
        if hint == "unknown" and color_ratio >= 0.45 and best_color in ("blue", "yellow", "green"):
            hint = best_color

        # 底色覆盖率门槛：真实车牌必有明确底色，无明确牌色的多为背景纹理
        if color_ratio < MIN_COLOR_RATIO or hint == "unknown":
            log(f"{tag} 拒绝:底色覆盖{color_ratio:.2f}/hint={hint}")
            continue
        # 白牌候选须有黑色字符结构，排除白色引擎盖/天空/保险杠等纯色背景。
        # 绿牌被照白之后笔画不低于 100，这块轮廓往往只剩右侧数字。
        # 只在同样亮的区域里把笔画补回去；补不成整牌就仍然丢掉。
        washed = False
        if hint == "white":
            gcrop = _rot_crop(gray, quad, 120, 40)
            dark_frac = float(np.count_nonzero(gcrop < 100)) / gcrop.size
            if not (0.06 <= dark_frac <= 0.55):
                extended = None
                if dark_frac < 0.06 and abs(angle) <= 12:
                    extended = _extend_washed_quad(gray, quad)
                if extended is None:
                    log(f"{tag} 拒绝:白底暗字占比{dark_frac:.2f}不符")
                    continue
                quad, w, h, angle = _quad_norm(extended)
                ratio = w / h
                tag = (f"{channel}/{cname} bbox~({int(quad[:,0].min()/scale)},"
                       f"{int(quad[:,1].min()/scale)},{int(w/scale)},{int(h/scale)})")
                if not (RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]):
                    log(f"{tag} 拒绝:反光补全后长宽比{ratio:.2f}")
                    continue
                if w / scale < MIN_PLATE_W or h / scale < MIN_PLATE_H:
                    log(f"{tag} 拒绝:反光补全后尺寸")
                    continue
                washed = True

        crop = _rot_crop(gray, quad, 160, 50)
        cc = _cc_char_count(crop)
        bands = _char_band_count(crop)
        # 只放行比例像单行绿牌、底色也实的框。大方块即使字峰多也不从这里进。
        merged_green = (
            cc < 3
            and hint == "green"
            and color_ratio >= 0.50
            and 2.8 <= ratio <= 4.4
            and 8 <= bands <= 16
        )
        from_window = False
        blurred = False
        parent_quad = quad.copy()
        parent_ratio = ratio
        parent_color = color_ratio
        emit_parent = None
        if cc < 3 and not merged_green and not washed:
            # 整块绿连着车身时字数是 0。只在块里再找一块真正有字的窗。
            # 这种窗只用来补没有框的牌，不能换掉已经留下的框。
            found = None
            if hint == "green" and color_ratio >= 0.28 and w * h >= 120 * 40:
                found = _find_plate_window(gray, masks["green"], quad)
            if found is None:
                log(f"{tag} 拒绝:连通域字符{cc}<3 (hint={hint})")
                continue
            quad, w, h, angle = _quad_norm(found)
            ratio = w / max(h, 1.0)
            if not (RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]):
                log(f"{tag} 拒绝:窗内长宽比{ratio:.2f}")
                continue
            if w / scale < MIN_PLATE_W or h / scale < MIN_PLATE_H:
                continue
            color_ratio = _mask_ratio_in_quad(masks["green"], quad)
            if color_ratio < 0.45:
                log(f"{tag} 拒绝:窗内绿底{color_ratio:.2f}")
                continue
            hint = "green"
            crop = _rot_crop(gray, quad, 160, 50)
            cc = _cc_char_count(crop)
            bands = _char_band_count(crop)
            # 车身广告和电话号码也能凑出几个峰。字峰稀时仍要 5 个连通域。
            # 模糊绿牌的笔画会粘成一块，连通域掉到 5 以下，字峰却还排满整行。
            # 窗只用来确认这块绿牌里有一行字。框用外层整牌，不用窗切出来的一小段。
            # 外层不像一块牌时不收。这种框只在整张图没有任何框时补一块。
            if not (8 <= bands <= 16) or not _char_layout_ok(crop):
                log(f"{tag} 拒绝:窗内字符 cc={cc} bands={bands}")
                continue
            if cc < 5 and bands < 9:
                log(f"{tag} 拒绝:窗内字符 cc={cc} bands={bands}")
                continue
            if cc < 5:
                if not (2.4 <= parent_ratio <= RATIO_RANGE[1] and parent_color >= 0.55):
                    log(f"{tag} 拒绝:模糊父框 ratio={parent_ratio:.2f} color={parent_color:.2f}")
                    continue
                blurred = True
                emit_parent = parent_quad
            from_window = True
        if hint == "white" and cc < 5 and not washed:
            log(f"{tag} 拒绝:白牌字符{cc}<5 (hint={hint})")
            continue  # 白牌须有清晰多字符，排除白色背景弱纹理
        if not (4 <= bands <= 18):
            log(f"{tag} 拒绝:字符峰{bands} (cc={cc},hint={hint})")
            continue
        if not _char_layout_ok(crop):
            log(f"{tag} 拒绝:字符布局 (cc={cc},hint={hint})")
            continue
        texture = _texture_score(crop)
        edge_density = float(np.count_nonzero(
            _rot_crop(edge, quad, 120, 40))) / (120 * 40)
        # 单行牌长宽比约 3.1，双行牌约 2.0。两种都是合法牌型，不把双行打成接近 0。
        ideal_ratio = 2.0 if ratio < 2.4 else IDEAL_RATIO
        ratio_score = math.exp(-((ratio - ideal_ratio) / RATIO_SIGMA) ** 2)
        # 字符数得分：7~8 字符最理想，连通域计数接近该值加分
        cc_score = math.exp(-((cc - 7.5) / 3.0) ** 2)

        if channel == "color":
            # 颜色通道：底色覆盖率、长宽比、字符结构是车牌的最强证据
            score = (0.35 * min(1.0, color_ratio / 0.55)
                     + 0.15 * texture
                     + 0.25 * ratio_score
                     + 0.15 * cc_score
                     + 0.10 * min(1.0, edge_density / 0.35))
        else:
            # 边缘通道：必须有颜色或纹理支持，否则容易把广告牌/散热格栅当车牌
            support = max(min(1.0, color_ratio / 0.45), texture)
            score = (0.25 * support
                     + 0.15 * texture
                     + 0.30 * ratio_score
                     + 0.15 * cc_score
                     + 0.15 * min(1.0, edge_density / 0.35))
            if support < 0.40:
                log(f"{tag} 拒绝:边缘支持{support:.2f}")
                continue

        if score < SCORE_THRESH:
            log(f"{tag} 拒绝:得分{score:.2f} (bands={bands},hint={hint})")
            continue
        # 模糊补漏的字证据更弱，分数贴着 0.45 的多半是车尾和贴纸。
        # 真牌这一路的分数都更高，门槛只加在这一路上。
        if blurred and score < 0.56:
            log(f"{tag} 拒绝:模糊得分{score:.2f}")
            continue
        log(f"{tag} 接受:得分{score:.2f} bands={bands} hint={hint} ratio={ratio:.2f}")

        # 模糊绿牌的字峰是在小窗里数的。外层整牌拿来定位，小窗拿来切字。
        read_quad = None
        if emit_parent is not None:
            read_quad = quad.copy()
            quad, w, h, angle = _quad_norm(emit_parent)
            ratio = w / max(h, 1.0)
        # 换算回原图坐标
        quad0 = quad / scale
        x, y = quad0[:, 0].min(), quad0[:, 1].min()
        bw, bh = quad0[:, 0].max() - x, quad0[:, 1].max() - y
        x = max(0, int(math.floor(x)))
        y = max(0, int(math.floor(y)))
        bw = min(w0 - x, int(math.ceil(bw)))
        bh = min(h0 - y, int(math.ceil(bh)))
        # 横跨整图且很矮的色带才是草地或保险杠。近景整牌本身就会占满画面宽度。
        if bw > FULL_WIDTH_FRAC * w0 and bh < 0.25 * h0:
            log(f"{tag} 拒绝:全图宽色带 bw={bw}/{w0} bh={bh}/{h0}")
            continue
        # 连笔放行的框只用来补漏检，后面不替换已经留下的框。
        stored_cc = max(cc, 7) if merged_green else cc
        # 从大块绿里挖出来的窗只补漏检，重叠时不能换掉已经留下的框。
        rescued = merged_green or from_window
        region = PlateRegion(bbox=(x, y, bw, bh),
                             quad=quad0.tolist(),
                             angle=angle, score=score, color_hint=hint)
        if washed:
            region.washed = True
        if blurred:
            region.lonely = True
        if read_quad is not None:
            region.read_quad = (read_quad / scale).tolist()
        results.append((region, channel, stored_cc, rescued))

    # NMS 去重 + 双向包含关系去重（碎片框可能得分更高先入列）
    # 重叠时优先保留颜色通道的几何（底色掩码给出整牌边界，边缘通道常只覆盖字符区）
    # 模糊补漏的窗排在最后，图里已经有框就丢掉，避免再添一块误框。
    results.sort(key=lambda t: (getattr(t[0], "lonely", False), t[3], -t[0].score))
    kept = []
    for r, rch, rcc, rescued in results:
        dup = False
        if getattr(r, "lonely", False) and kept:
            continue
        if rescued and any(_iou_quad_bbox(r.bbox, k.bbox) > NMS_IOU for k, _, _, _ in kept):
            continue
        for j, (k, kch, kcc, _) in enumerate(kept):
            if _iou_quad_bbox(r.bbox, k.bbox) > NMS_IOU:
                rw, rh = r.bbox[2], r.bbox[3]
                kw, kh = k.bbox[2], k.bbox[3]
                same_row = abs(rh - kh) < 0.35 * max(rh, kh, 1)
                # 同一行里更宽、分数接近的框是整牌，窄框往往只盖住一种底色。
                if same_row and rw > kw * 1.2 and r.score >= k.score * 0.75 and not rescued:
                    r.score = max(r.score, k.score)
                    kept[j] = (r, rch, rcc, False)
                elif same_row and kw > rw * 1.2 and k.score >= r.score * 0.75:
                    pass
                elif rch == "color" and kch == "edge" and not rescued:
                    r.score = max(r.score, k.score)
                    kept[j] = (r, rch, rcc, False)
                dup = True
                break
            cx, cy = r.bbox[0] + r.bbox[2] / 2, r.bbox[1] + r.bbox[3] / 2
            kx, ky, kw2, kh2 = k.bbox
            ra, ka = r.bbox[2] * r.bbox[3], kw2 * kh2
            if kx <= cx <= kx + kw2 and ky <= cy <= ky + kh2 and ra < 0.6 * ka:
                dup = True  # r 是已保留大框内的碎片
                break
            kcx, kcy = kx + kw2 / 2, ky + kh2 / 2
            rx, ry, rw2, rh2 = r.bbox
            if rx <= kcx <= rx + rw2 and ry <= kcy <= ry + rh2 and ka < 0.6 * ra and not rescued:
                kept[j] = (r, rch, rcc, False)  # 已保留的是碎片，用更大的完整框替换
                dup = True
                break
        if not dup:
            kept.append((r, rch, rcc, rescued))
        if len(kept) >= MAX_PLATES:
            break

    # 抑制相对主牌极小且字符少的碎片（如车身小贴纸），保留正常多车牌
    if len(kept) > 1:
        max_area = max(r.bbox[2] * r.bbox[3] for r, _, _, _ in kept)
        kept = [(r, ch, cc, rescued) for r, ch, cc, rescued in kept
                if not (cc < 6 and r.bbox[2] * r.bbox[3] < 0.2 * max_area)]
    kept_regions = [r for r, _, _, _ in kept]
    return [_extend_short_green(image_bgr, r) for r in kept_regions]


def _extend_washed_quad(gray: np.ndarray, quad: np.ndarray):
    """反光把绿牌照成白底时，轮廓常常只剩下右侧数字。

    往左右沿竖直笔画补。补出去的一列必须仍和这块一样亮，否则会顺着车身的棱走出去。
    补完还要有一整排字峰。补不成就返回 None，调用方继续丢掉这块。
    """
    quad = np.asarray(quad, dtype=np.float32)
    x0 = int(round(float(quad[:, 0].min())))
    y0 = int(round(float(quad[:, 1].min())))
    x1 = int(round(float(quad[:, 0].max())))
    y1 = int(round(float(quad[:, 1].max())))
    height, width = gray.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    w, h = x1 - x0, y1 - y0
    if h < 12 or w < 40:
        return None
    band = gray[y0:y1]
    edge = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    edge = np.convolve(edge, np.ones(5) / 5, mode="same")
    inside = edge[x0:x1]
    if inside.size < 8:
        return None
    level = float(np.percentile(inside, 35))
    if level < 12:
        return None
    old_bands = _char_band_count(gray[y0:y1, x0:x1])
    if old_bands < 6:
        return None
    # 只补几乎被照白的牌。普通白字或车身的中等亮度不从这里进。
    fragment = gray[y0:y1, x0:x1]
    bright = float(np.median(fragment))
    if bright < 205 or float(np.count_nonzero(fragment > 200)) / fragment.size < 0.50:
        return None
    floor = bright - 55.0
    thresh = 0.50 * level
    gap_limit = max(6, int(0.16 * w))
    max_add = int(0.90 * w)

    def walk(start, step):
        last = start
        gap = 0
        added = 0
        i = start
        while added < max_add and 0 <= i + step < edge.size:
            i += step
            added += 1
            column = gray[y0:y1, i]
            on_plate = float(np.median(column)) >= floor and edge[i] >= thresh
            if on_plate:
                last = i
                gap = 0
            else:
                gap += 1
                if gap > gap_limit:
                    break
        return last

    bright_left = walk(x0, -1)
    # 省份的左半边有时已经不在白底上，亮度门会把它留在外面，剩下的半个字
    # 会被认成另一个省。紧挨着的强笔画再收一小段，笔画一断就停。
    # 这段如果把整牌糊成一块，就退回只按亮度补到的位置。
    shadow_left = bright_left
    extra_limit = max(4, int(0.12 * w))
    extra = 0
    stroke = max(thresh, 0.85 * level)
    while extra < extra_limit and shadow_left - 1 >= 0 and edge[shadow_left - 1] >= stroke:
        shadow_left -= 1
        extra += 1
    right = walk(min(edge.size - 1, x1 - 1), 1)

    def finish(edge_left, fixed_trim):
        grown = right - edge_left + 1
        if grown < w * 1.15 or grown > w * 1.85:
            return None
        # 补宽之后框会变得过扁。只向下上各补一点，补到普通单行牌的比例为止。
        # 高度按补全前的宽度算，避免后面收回左边时把字裁矮。
        target_h = int(round(grown / 3.8))
        pad = max(0, (target_h - h) // 2)
        pad = min(pad, int(0.40 * h))
        top = max(0, y0 - pad)
        bot = min(height, y1 + pad)
        span = max(0, x0 - edge_left)
        cap = max(4, int(0.06 * grown))
        if fixed_trim:
            # 收不回半个省字时，退回原来的固定比例，避免整块被丢掉后放出旁边的误框。
            quiet = min(span, cap)
        else:
            # 只跳过还没有竖直笔画的空白，避免把省份裁掉一半。
            quiet = 0
            while quiet < span and quiet < cap and edge[edge_left + quiet] < 0.85 * level:
                quiet += 1
        kept = edge_left + quiet
        new_w = right - kept + 1
        new_h = bot - top
        if new_w < 170 or new_h < 48 or not (2.6 <= new_w / max(new_h, 1) <= 4.6):
            return None
        crop = gray[top:bot, kept:right + 1]
        bands = _char_band_count(crop)
        if bands < max(12, old_bands) or bands > 16 or _cc_char_count(crop) < 5:
            return None
        return np.array(
            [[kept, top], [right, top], [right, bot - 1], [kept, bot - 1]],
            dtype=np.float32,
        )

    quad = finish(shadow_left, False)
    if quad is None and shadow_left != bright_left:
        quad = finish(bright_left, False)
    if quad is None:
        quad = finish(bright_left, True)
    return quad


def _extend_short_green(image_bgr: np.ndarray, region):
    """边缘轮廓常常只盖住绿牌右侧的数字。笔画还在左右延续时，把框补回整牌。

    只处理接近水平、长宽比偏短的绿牌。已经够宽的框、倾斜的框不动。
    """
    if region.color_hint != "green" or abs(region.angle) > 12:
        return region
    x, y, w, h = region.bbox
    if h < 16 or w / max(h, 1) >= 3.15:
        return region
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    y0, y1 = max(0, y), min(gray.shape[0], y + h)
    if y1 - y0 < 8 or x < 0 or x + w > gray.shape[1]:
        return region
    band = gray[y0:y1]
    edge = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    edge = np.convolve(edge, np.ones(7) / 7, mode="same")
    inside = edge[x:x + w]
    if inside.size < 8:
        return region
    level = float(np.percentile(inside, 35))
    if level < 1.0:
        return region
    thresh = 0.40 * level
    gap_limit = max(6, int(0.10 * w))
    max_add = int(0.75 * w)

    def walk(start, step):
        last = start
        gap = 0
        added = 0
        i = start
        while added < max_add and 0 <= i + step < edge.size:
            i += step
            added += 1
            if edge[i] >= thresh:
                last = i
                gap = 0
            else:
                gap += 1
                if gap > gap_limit:
                    break
        return last

    # 框里几乎没有字峰时，边缘会顺着车身走出去。这种框不补。
    old_bands = _char_band_count(gray[y0:y1, x:x + w])
    if old_bands < 6:
        return region
    left = walk(x, -1)
    right = walk(min(edge.size - 1, x + w - 1), 1)
    new_w = right - left + 1
    if new_w < w * 1.12 or new_w > w * 1.85:
        return region
    ratio = new_w / h
    if not (2.6 <= ratio <= 4.6):
        return region
    # 补上的一段要还有字。字峰掉了 3 个以上就是补进了车身。
    # 框已经不短时，字峰一个都不增加也不补：那是沿车身边沿往外走。
    new_bands = _char_band_count(gray[y0:y1, left:right + 1])
    if new_bands + 2 < old_bands:
        return region
    if new_bands <= old_bands and w / h >= 2.2:
        return region
    region.bbox = (int(left), int(y), int(new_w), int(h))
    region.quad = [[float(left), float(y)], [float(right), float(y)],
                   [float(right), float(y + h)], [float(left), float(y + h)]]
    return region


def draw_regions(image_bgr: np.ndarray, regions: list) -> np.ndarray:
    """在原图副本上画出检测框、序号、得分（供 GUI/报告/视频使用）。"""
    vis = image_bgr.copy()
    for i, r in enumerate(regions, 1):
        pts = np.array(r.quad, dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        x, y, w, h = r.bbox
        label = f"#{i} {r.color_hint} {r.score:.2f}"
        ty = max(20, y - 6)
        cv2.putText(vis, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description="A 模块：车牌检测定位独立示例")
    ap.add_argument("image", help="输入图片路径（支持中文路径）")
    ap.add_argument("--out", default="results", help="输出目录，默认 results/")
    args = ap.parse_args()

    img = load_image(args.image)
    regions = detect_plates(img)
    print(regions_to_json(regions, {"image": args.image}))
    save_image(f"{args.out}/detected.png", draw_regions(img, regions))
    print(f"标框图已保存: {args.out}/detected.png")


if __name__ == "__main__":
    main()