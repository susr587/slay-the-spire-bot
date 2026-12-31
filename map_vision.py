"""以已走房间和深色虚线确定可达路线，再核对闪烁图标或首领入口。"""
import cv2
import numpy as np

_LEFT, _TOP, _RIGHT = 260, 96, 992


def linked(ink, start, end, end_gap=21):
    """核对从已走圆圈外到目标边缘的整段深色虚线。不能把两端图标算作路。"""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    length = np.hypot(dx, dy)
    stop = length - end_gap
    # 普通房间上下紧邻时，圆圈和图标之间可能只露出一划。首领入口不适用。
    short_room = end_gap == 21 and 60 <= length <= 78 and abs(dx) <= 24
    if stop < 40 and not short_room:
        return False
    # 实测虚线会偏离两端中心连线约 13 像素。按短划的中心投影，检查沿途间距。
    left, top = max(0, int(min(x, end[0]))-24), max(0, int(min(y, end[1]))-24)
    patch = ink[top:int(max(y, end[1]))+25, left:int(max(x, end[0]))+25]
    _, _, stats, centers = cv2.connectedComponentsWithStats(patch)
    steps = []
    middle_dash = False
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:].tolist(), centers[1:]):
        if not (3 <= area <= 45 and max(w, h) <= 15):
            continue
        u, v = cx + left - x, cy + top - y
        along = (dx*u + dy*v) / length
        offset = abs(dx*v - dy*u) / length
        if 25 <= along <= stop and offset <= 16:
            steps.append(along)
            # 单划必须位于两端图标外、靠近连线中点，且是窄竖线，排除杂点和横笔。
            middle_dash = (short_room and abs(along - length/2) <= 6
                           and min(along, length-along) >= 28 and offset <= 8
                           and area >= 4 and 3 <= h <= 10 and w < h and w <= 4)
    if len(steps) == 1:
        return middle_dash
    if len(steps) < (2 if stop < 65 else 3):
        return False
    steps.sort()
    return (steps[0] <= 49 and steps[-1] >= stop-26 and steps[-1]-steps[0] >= 8
            and all(b-a <= 30 for a, b in zip(steps, steps[1:])))


def _next_room(ink, start, end):
    """只查上一排的直连房间，禁止横移、回头或隔层跳转。"""
    return (56 <= start[1] - end[1] <= 160 and abs(start[0] - end[0]) <= 245
            and linked(ink, start, end))


def _boss_emblem(gray):
    """在纸面上方找首领图案。去掉小虚线，以免它们和图案粘在一起。"""
    region = gray[_TOP:520, 460:820]
    ink = cv2.inRange(region, 0, 105)
    if cv2.countNonZero(ink) < 3500:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    ink[stats[labels, cv2.CC_STAT_AREA] < 65] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    boxes = [(x+460, y+_TOP, w, h) for x, y, w, h, area in
             cv2.connectedComponentsWithStats(joined)[2][1:].tolist()
             if 135 <= w <= 290 and 120 <= h <= 285 and y+_TOP < 260
             and abs(x + w/2 - 180) < 45 and .16 < area/(w*h) < .88]
    return boxes[0] if len(boxes) == 1 else None


def _boss_envelope(grays):
    """首领会在原地缩放。用多帧外框的并集排除动画，不能只遮最后一帧。"""
    boxes = [box for gray in grays if (box := _boss_emblem(gray)) is not None]
    if len(boxes)*2 < len(grays):
        return None
    x0 = min(x for x, y, w, h in boxes)
    y0 = min(y for x, y, w, h in boxes)
    x1 = max(x+w for x, y, w, h in boxes)
    y1 = max(y+h for x, y, w, h in boxes)
    return x0, y0, x1-x0, y1-y0


def _boss_link(ink, gray, box, start, center, inside):
    """沿路线找到首领轮廓的第一处实笔。矩形角落里仍可能有通往菱形首领的短划。"""
    x, y, w, h = box
    region = gray[y:y+h, x:x+w]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(region, 0, 105))
    outline = (labels != 0) & (stats[labels, cv2.CC_STAT_AREA] >= 65)
    dx, dy = center[0]-start[0], center[1]-start[1]
    length = np.hypot(dx, dy)
    if not (-320 < dy < -135 and 165 < length < 415):
        return False
    # 与旧矩形边界取交点，最多再向内寻找半个半径。不要穿过镂空中心。
    edge = 1 - 1/max(abs(dx)*2/w, abs(dy)*2/h)
    boundary = (start[0]+dx*edge, start[1]+dy*edge)
    # 长路线有足够的框外证据，不引入图案内部的装饰笔画。
    if length*edge >= 90 and linked(ink, start, boundary, end_gap=0):
        return True
    for u, v in np.rint(np.linspace(boundary, center, 160)[:80]).astype(int):
        if 0 <= u-x < w and 0 <= v-y < h and outline[v-y, u-x]:
            # 仅恢复独立的深色短划，排除浅色岔路和首领自身的线条。
            route = ink.copy()
            route[y:y+h, x:x+w] = np.where(outline, 0, inside)
            return linked(route, start, (int(u), int(v)), end_gap=0)
    return linked(ink, start, boundary, end_gap=0)


def _swings(values, amplitude):
    """至少看到一次上升和回落，忽略抗锯齿抖动和单向悬停放大。"""
    steps = np.diff(values)
    return (np.ptp(values) >= amplitude and steps.max() >= .1 * amplitude
            and steps.min() <= -.1 * amplitude)


def _pulses_in_place(tile):
    dark = tile < 80
    areas = dark.sum(axis=(1, 2))
    if areas.min() < 85 or areas.max() < 170:
        return False
    centers = [np.mean(np.nonzero(mask), axis=1) for mask in dark]
    if np.ptp(centers, axis=0).max() > 5:
        return False
    if _swings(areas, .15 * areas.max()):
        return True
    # 有些图标只改变明暗，比较每帧都存在的笔画。
    strokes = tile[:, dark.all(axis=0)]
    return strokes.shape[1] >= 85 and _swings(strokes.mean(axis=1), 16)


def _pulse_boxes(motion, low, x, y, w, h):
    """膨胀可能把两枚并排的图标粘在一起。只沿所有帧都留白的竖缝拆分。"""
    # 两个小图标合并后也可能没有超宽，不能把这个横长区域的中点当作房间。
    if w <= 84 and w < 1.7*h:
        return [(x, y, w, h)]
    columns = np.flatnonzero((low[y:y+h, x:x+w] < 80).any(axis=0))
    gaps = np.flatnonzero(np.diff(columns) >= 3)  # 至少两列纸面
    if len(gaps) != 1:
        return []
    cut = x + int(columns[gaps[0]]) + 1
    boxes = []
    for left, right in ((x, cut), (cut, x+w)):
        u, v, width, height = cv2.boundingRect(motion[y:y+h, left:right])
        boxes.append((left+u, y+v, width, height))
    return boxes


def _map_motion(grays, emblem):
    """返回闪烁图标和始终存在的深色笔画。地图在移动时返回 None。"""
    # 只比较纸面，排除时钟、鼠标停放区和右侧图例。
    sequence = np.stack([gray[_TOP:, _LEFT:_RIGHT] for gray in grays])
    low = sequence.min(axis=0)
    high = sequence.max(axis=0)
    changed = high - low >= 18
    # 幕起点最下方的金色提示文字会淡入淡出。
    changed[680-_TOP:, 550-_LEFT:730-_LEFT] = False
    if emblem:
        x, y, w, h = emblem
        x, y = x - _LEFT, y - _TOP
        changed[max(0, y-6):y+h+6, x-6:x+w+6] = False
    if np.count_nonzero(changed) > 12000:
        return None

    # 将同一图标的轮廓和分离的笔画合在一起，位置取整个变化区域的中心。
    motion = (changed & (low < 80)).astype(np.uint8)
    joined = cv2.dilate(motion, np.ones((7, 7), np.uint8))

    def is_pulse(x, y, w, h):
        return (16 <= w <= 84 and 19 <= h <= 84
                and np.count_nonzero(motion[y:y+h, x:x+w]) >= 65
                and _pulses_in_place(sequence[:, y:y+h, x:x+w]))

    icons = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(joined)[2][1:].tolist():
        if not (16 <= w <= 168 and 19 <= h <= 84):
            continue
        if x == 0 or y == 0 or x+w == motion.shape[1] or y+h == motion.shape[0]:
            continue  # 被画面边缘截断
        boxes = _pulse_boxes(motion, low, x, y, w, h)
        if not boxes or not all(is_pulse(*box) for box in boxes):
            continue
        icons.extend((u + bw//2 + _LEFT, v + bh//2 + _TOP) for u, v, bw, bh in boxes)
        changed[y:y+h, x:x+w] = False
    # 除图标外，虚线与纸面应保持不动。滚动、弹窗或转场时整批作废。
    if np.count_nonzero(changed) > 200:
        return None
    return icons, high < 80


def _merchant_mark(gray):
    """只在图例的六个图标竖直等距排列时，取第二行的钱袋作参照。"""
    column = gray[218:520, 1010:1078]
    stats = cv2.connectedComponentsWithStats(cv2.inRange(column, 0, 80))[2]
    rows = sorted((y+h//2, x+w//2) for x, y, w, h, area in stats[1:].tolist()
                  if 14 <= w <= 36 and 15 <= h <= 32 and area >= 110)
    if (len(rows) != 6 or np.ptp([x for y, x in rows]) > 6
            or any(not 30 <= b[0]-a[0] <= 50 for a, b in zip(rows, rows[1:]))):
        return None
    y, x = rows[1]
    if x < 14 or x+14 >= column.shape[1]:
        return None
    return column[y-14:y+15, x-14:x+15]


def _matches_merchant(gray, mark, point):
    """可选图标会反复缩放，只在已确认的闪烁中心附近比对图例。"""
    x, y = point
    for radius in range(12, 33, 2):
        margin = radius + 5
        patch = gray[y-margin:y+margin, x-margin:x+margin]
        if patch.shape != (2*margin, 2*margin):
            continue
        scaled = cv2.resize(mark, (2*radius, 2*radius))
        if cv2.matchTemplate(patch, scaled, cv2.TM_CCOEFF_NORMED).max() >= .80:
            return True
    return False


def map_targets(frame, earlier=None):
    """实战传入同一地图的前几帧。单帧仅用于离线分析旧截图。"""
    height, width = frame.shape[:2]
    image = cv2.resize(frame, (1280, 720))
    grays = []
    if earlier is not None:
        for previous in earlier:
            if previous.shape != frame.shape:
                return []
            grays.append(cv2.cvtColor(cv2.resize(previous, (1280, 720)), cv2.COLOR_BGR2GRAY))
        if len(grays) < 2:
            return []
    grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    ink = cv2.inRange(image, (0, 0, 0), (88, 70, 65))
    # 排除顶部状态栏、左右边界和右侧图例。保留贴近下沿的当前层。
    ink[:_TOP] = 0
    ink[:, :_LEFT] = 0
    ink[:, _RIGHT:] = 0
    emblem = _boss_envelope(grays)
    if earlier is not None:
        motion = _map_motion(grays, emblem)
        if motion is None and len(grays) >= 8:
            # 移出纸面后悬停图标可能还在收缩。仅当最后六帧独立通过全部检查才采用。
            grays = grays[-6:]
            emblem = _boss_envelope(grays)
            motion = _map_motion(grays, emblem)
        if motion is None:
            return []
        pulses, stable = motion
        # 仅用每帧都在的笔画找当前位置圈。避免把放大中的图标当成已走节点。
        ink[_TOP:, _LEFT:_RIGHT][~stable] = 0
    if emblem:
        bx, by, bw, bh = emblem
        inside = ink[by:by+bh, bx:bx+bw].copy()
        ink[by:by+bh, bx:bx+bw] = 0
    components = cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
    rings, icons = [], []
    for x, y, w, h, area in components:
        center = (x + w // 2, y + h // 2)
        # 已走节点是直径约 52px 的空心圈。普通敌人图标会脉动至 42×41，
        # 深色面积约占 53%，不能把它当作当前位置。
        if 46 <= w <= 70 and 44 <= h <= 68 and 0.12 < area / (w*h) < 0.44:
            rings.append(center)
        elif 14 <= w <= 58 and 24 <= h <= 51 and area >= 135:
            icons.append(center)
    current = min(rings, key=lambda p: p[1], default=None)
    valid = []
    if current:
        # 多个已走圈可见时，先验证进入最高房间的路，不从更早的房间重新分叉。
        if len(rings) > 1 and not any(_next_room(ink, prev, current) for prev in rings):
            return []
        candidates = pulses if earlier is not None else icons
        valid = [p for p in candidates if _next_room(ink, current, p)]
        valid.sort(key=lambda p: abs(current[0] - p[0]))
    elif earlier is not None and not emblem:
        # 幕起点没有已走圈。纸面仍有深色路径时，当前位置可能在屏外。
        dashes = sum(130 < y < 680 and 3 <= a <= 45 and max(w, h) <= 15
                     and all(abs(x-px) > 35 or abs(y-py) > 35 for px, py in pulses)
                     for x, y, w, h, a in components)
        if dashes < 3:
            valid = sorted((p for p in pulses if p[1] >= 400), key=lambda p: abs(640-p[0]))
    if len(valid) > 1:
        # 只能在通过连线检查的分支内避开商人。
        mark = _merchant_mark(grays[-1])
        if mark is not None:
            valid.sort(key=lambda p: _matches_merchant(grays[-1], mark, p))
    if not valid and current and emblem:
        center = (bx + bw//2, by + bh//2)
        if _boss_link(ink, grays[-1], emblem, current, center, inside):
            valid.append(center)
    return [(round(x * width / 1280), round(y * height / 720)) for x, y in valid]
