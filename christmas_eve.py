#!/usr/bin/env python3
"""
Christmas Eve - phòng khách đêm Giáng sinh chạy ngay trong terminal.

Kỹ thuật:
  * Mỗi ký tự "▀" biểu diễn 2 pixel dọc (fg = pixel trên, bg = pixel dưới).
  * Scene được vẽ vào 2 lớp:  A (albedo - màu vật thể)  và  E (emissive - vật tự phát sáng).
  * Ánh sáng = ambient + ánh lửa lò sưởi (nhấp nháy) + ánh trăng, rồi cộng thêm bloom
    quanh các vật phát sáng (đèn, lửa, màn hình TV...) để có cảm giác "glow" như video.

Chạy:   python christmas_eve.py        (Ctrl+C để thoát)
Khuyến nghị terminal >= 100 cột x 39 dòng, hỗ trợ truecolor (Windows Terminal,
iTerm2, VS Code terminal, GNOME Terminal, kitty...). Nhỏ hơn thì scene tự thu nhỏ.
"""
import math
import os
import shutil
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------
# Hằng số bố cục (đơn vị: pixel logic, 1 dòng terminal = 2 pixel dọc)
# ----------------------------------------------------------------------------
W, H = 100, 76
FLOOR_Y = 56
HALF_BLOCK = "▀"

TREE_CX = 15
WX0, WX1, WY0, WY1 = 41, 58, 10, 34          # ô cửa sổ (phần nhìn ra ngoài)
FB_X0, FB_X1, FB_Y0, FB_Y1 = 77, 90, 42, 54  # lòng lò sưởi
FIRE_X0, FIRE_W, FIRE_H, FIRE_BOTTOM = 78, 11, 11, 52
TV_SX0, TV_SY0, TV_SW, TV_SH = 43, 37, 12, 8  # màn hình TV
RUG = (52, 66, 25, 7)                          # cx, cy, rx, ry

TREE_LIGHT_COLORS = [
    (1.00, 0.15, 0.10), (0.20, 1.00, 0.30), (1.00, 0.75, 0.25),
    (0.30, 0.50, 1.00), (1.00, 0.90, 0.70), (1.00, 0.40, 0.70),
]
GARLAND_COLORS = [
    (1.00, 0.20, 0.15), (0.25, 1.00, 0.35), (1.00, 0.85, 0.55), (1.00, 0.65, 0.20),
]

AMBIENT = np.array((0.40, 0.33, 0.42), np.float32)
FIRE_COLOR = np.array((1.55, 0.70, 0.26), np.float32)
MOON_COLOR = np.array((0.30, 0.42, 0.85), np.float32)


# ----------------------------------------------------------------------------
# Canvas: A = albedo, E = emissive
# ----------------------------------------------------------------------------
class Canvas:
    def __init__(self):
        self.A = np.zeros((H, W, 3), np.float32)
        self.E = np.zeros((H, W, 3), np.float32)

    def rect(self, x0, y0, x1, y1, col):
        xa, xb, ya, yb = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
        if xa < xb and ya < yb:
            self.A[ya:yb, xa:xb] = col
            self.E[ya:yb, xa:xb] = 0

    def glow(self, x0, y0, x1, y1, col):
        xa, xb, ya, yb = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
        if xa < xb and ya < yb:
            self.E[ya:yb, xa:xb] = col
            self.A[ya:yb, xa:xb] = 0

    def px(self, x, y, col):
        if 0 <= x < W and 0 <= y < H:
            self.A[y, x] = col
            self.E[y, x] = 0

    def gpx(self, x, y, col):
        if 0 <= x < W and 0 <= y < H:
            self.E[y, x] = col
            self.A[y, x] = 0


def lerp(a, b, t):
    return np.array(a, np.float32) * (1 - t) + np.array(b, np.float32) * t


# ----------------------------------------------------------------------------
# Vẽ các phần tĩnh của căn phòng
# ----------------------------------------------------------------------------
def paint_wall(c, rng):
    c.rect(0, 0, W, 3, (0.10, 0.06, 0.05))           # trần
    c.rect(0, 3, W, 4, (0.40, 0.25, 0.14))           # xà ngang
    xs = np.arange(W)
    board = xs // 5
    shade = 0.90 + 0.20 * (((board * 37) % 7) / 6.0)
    base = np.array((0.52, 0.33, 0.19), np.float32)
    wall = np.broadcast_to(base, (FLOOR_Y - 4, W, 3)).copy()
    wall *= shade[None, :, None]
    wall[:, xs % 5 == 0] *= 0.72                      # khe giữa các tấm ván
    wall += rng.normal(0, 0.022, (FLOOR_Y - 4, W, 1)).astype(np.float32)
    for x in range(2, W, 5):                          # đinh đóng ván
        for y in range(5 + (x * 7) % 11, FLOOR_Y - 4, 11):
            wall[y - 4, x] *= 0.75
    c.A[4:FLOOR_Y] = wall
    c.rect(0, FLOOR_Y - 2, W, FLOOR_Y, (0.34, 0.20, 0.11))   # len chân tường
    c.rect(0, FLOOR_Y - 2, W, FLOOR_Y - 1, (0.50, 0.31, 0.18))


def paint_floor(c, rng):
    yy = np.arange(FLOOR_Y, H)[:, None]
    xx = np.arange(W)[None, :]
    plank = xx // 6
    shade = 0.85 + 0.30 * (((plank * 53) % 5) / 4.0)
    depth = 0.80 + 0.30 * (yy - FLOOR_Y) / (H - FLOOR_Y)
    col = np.array((0.44, 0.24, 0.12), np.float32)
    fl = col[None, None, :] * (shade * depth)[..., None]
    fl[:, (xx[0] % 6) == 0] *= 0.60                   # khe dọc giữa các tấm
    joint = FLOOR_Y + 2 + ((plank[0] * 29) % 13)      # mối nối ngang
    for x in range(W):
        for jy in (joint[x], joint[x] + 7):
            if FLOOR_Y <= jy < H:
                fl[jy - FLOOR_Y, x] *= 0.65
    fl += rng.normal(0, 0.02, fl.shape[:2] + (1,)).astype(np.float32)
    c.A[FLOOR_Y:] = fl


def paint_rug(c):
    cx, cy, rx, ry = RUG
    yy, xx = np.mgrid[:H, :W]
    nx, ny = (xx - cx) / rx, (yy - cy) / ry
    r = np.sqrt(nx ** 2 + ny ** 2)
    ang = np.arctan2(ny, nx)
    inside = r <= 1.0
    col = np.zeros((H, W, 3), np.float32)
    fringe_alt = ((ang * 20 / (2 * math.pi)).astype(int) % 2) == 0
    col[:] = (0.62, 0.13, 0.13)
    col[(r > 0.93)] = (0.80, 0.68, 0.50)
    col[(r > 0.93) & fringe_alt] = (0.55, 0.12, 0.12)
    dots = ((ang * 15 / math.pi).astype(int) % 2 == 0) & (r > 0.84) & (r <= 0.90)
    col[dots] = (0.92, 0.72, 0.25)
    col[(r > 0.75) & (r <= 0.80)] = (0.86, 0.76, 0.56)
    body = (r > 0.30) & (r <= 0.75)
    col[body] = (0.50, 0.10, 0.12)
    pat = body & (((xx // 2 + yy) % 3) == 0)
    col[pat] = (0.64, 0.19, 0.15)
    col[(r > 0.19) & (r <= 0.30)] = (0.80, 0.60, 0.20)
    col[r <= 0.19] = (0.10, 0.14, 0.38)
    c.A[inside] = col[inside]
    c.E[inside] = 0


def paint_curtains(c):
    for xl, xr in ((34, 40), (59, 65)):
        for x in range(xl, xr):
            f = 0.70 + 0.30 * abs(math.sin((x - xl) * 1.25))
            for y in range(9, FLOOR_Y - 1):
                hem = 0.8 if y > FLOOR_Y - 5 else 1.0
                c.px(x, y, (0.62 * f * hem, 0.07 * f * hem, 0.09 * f * hem))
        c.rect(xl, 26, xr, 28, (0.85, 0.62, 0.18))    # dây buộc rèm
    c.rect(32, 7, 68, 9, (0.30, 0.20, 0.10))          # thanh treo rèm
    c.rect(31, 7, 33, 9, (0.80, 0.60, 0.20))
    c.rect(67, 7, 69, 9, (0.80, 0.60, 0.20))


def paint_window(c, rng):
    c.rect(WX0 - 1, WY0 - 1, WX1 + 1, WY1 + 1, (0.62, 0.46, 0.30))
    for y in range(WY0, WY1):
        t = (y - WY0) / (WY1 - WY0 - 1)
        c.glow(WX0, y, WX1, y + 1, lerp((0.02, 0.04, 0.14), (0.16, 0.26, 0.55), t))
    # trăng + quầng sáng
    mx, my = 54, 15
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            d = math.hypot(dx, dy)
            x, y = mx + dx, my + dy
            if not (WX0 <= x < WX1 and WY0 <= y < WY1):
                continue
            if d <= 2.7:
                c.gpx(x, y, (0.98, 0.96, 0.80))
            elif d <= 5.0:
                c.E[y, x] += np.array((0.10, 0.12, 0.22), np.float32) * (1 - (d - 2.7) / 2.3)
    c.gpx(mx - 1, my, (0.86, 0.84, 0.68))
    c.gpx(mx, my + 1, (0.88, 0.86, 0.70))
    # đồi xa
    for x in range(WX0, WX1):
        ys = int(26 + 2.2 * math.sin(x * 0.35 + 1.0) + 1.0 * math.sin(x * 0.9))
        c.glow(x, ys, x + 1, WY1, (0.30, 0.40, 0.70))
    # nhà nhỏ có đèn vàng
    c.glow(43, 26, 49, 30, (0.14, 0.10, 0.20))
    c.glow(44, 24, 48, 25, (0.90, 0.93, 1.00))
    c.glow(43, 25, 49, 26, (0.90, 0.93, 1.00))
    c.gpx(45, 27, (1.00, 0.82, 0.30))
    c.gpx(47, 23, (0.30, 0.26, 0.34))
    # cây thông ngoài trời
    for tx, ty in ((54, 22), (57, 24)):
        for i in range(6):
            half = i // 2
            c.glow(tx - half, ty + i, tx + half + 1, ty + i + 1, (0.04, 0.12, 0.20))
        c.gpx(tx, ty, (0.70, 0.78, 0.92))
    # đồi gần + nền tuyết
    for x in range(WX0, WX1):
        ys = int(29 + 1.8 * math.sin(x * 0.5 + 2.0))
        c.glow(x, ys, x + 1, WY1, (0.62, 0.72, 0.92))
        c.glow(x, 32, x + 1, WY1, (0.88, 0.92, 1.00))
    # song cửa
    c.rect(49, WY0, 51, WY1, (0.58, 0.42, 0.28))
    c.rect(WX0, 22, WX1, 24, (0.58, 0.42, 0.28))
    c.rect(WX0 - 3, WY1 + 1, WX1 + 3, WY1 + 3, (0.70, 0.52, 0.35))
    c.rect(WX0 - 3, WY1 + 1, WX1 + 3, WY1 + 2, (0.85, 0.66, 0.46))
    # mặt nạ vùng nhìn thấy bầu trời (để vẽ tuyết rơi)
    open_mask = np.zeros((H, W), bool)
    open_mask[WY0:WY1, WX0:WX1] = True
    open_mask[WY0:WY1, 49:51] = False
    open_mask[22:24, WX0:WX1] = False
    return open_mask


def paint_tv_cabinet(c):
    c.rect(36, 32, 63, FLOOR_Y, (0.30, 0.18, 0.10))
    c.rect(36, 32, 63, 34, (0.48, 0.30, 0.16))
    c.rect(36, 34, 37, FLOOR_Y, (0.42, 0.26, 0.14))
    c.rect(62, 34, 63, FLOOR_Y, (0.22, 0.13, 0.07))
    # TV
    c.rect(41, 35, 58, 47, (0.52, 0.50, 0.46))
    c.rect(41, 46, 58, 47, (0.33, 0.32, 0.30))
    c.rect(42, 36, 56, 46, (0.08, 0.08, 0.09))
    for y in (37, 39, 41, 43):
        c.rect(56, y, 58, y + 1, (0.30, 0.30, 0.30))
    # kệ + đầu video có đồng hồ
    c.rect(39, 47, 61, 48, (0.52, 0.34, 0.19))
    c.rect(38, 48, 62, 55, (0.07, 0.07, 0.09))
    c.rect(38, 48, 62, 49, (0.22, 0.22, 0.24))
    c.rect(39, 49, 44, 52, (0.02, 0.02, 0.03))
    c.rect(39, 50, 44, 51, (0.12, 0.12, 0.14))
    c.rect(44, 49, 62, 54, (0.01, 0.03, 0.02))
    font = {
        "1": ["010", "110", "010", "010", "111"],
        "2": ["111", "001", "111", "100", "111"],
        "0": ["111", "101", "101", "101", "111"],
    }
    green = (0.12, 0.95, 0.32)
    for ch, x0 in (("1", 45), ("2", 49), ("0", 55), ("0", 59)):
        for dy, row in enumerate(font[ch]):
            for dx, bit in enumerate(row):
                if bit == "1":
                    c.gpx(x0 + dx, 49 + dy, tuple(v * 0.8 for v in green))
    btn = [(0.85, 0.20, 0.20), (0.95, 0.50, 0.15), (0.90, 0.70, 0.20), (0.20, 0.40, 0.80),
           (0.85, 0.80, 0.70), (0.20, 0.70, 0.30), (0.85, 0.85, 0.80), (0.90, 0.30, 0.40),
           (0.95, 0.55, 0.15)]
    for i, col in enumerate(btn):
        c.gpx(40 + 2 * i, 54, tuple(v * 0.6 for v in col))


def paint_fireplace(c, rng):
    x0, x1, y0, y1 = 70, 98, 31, FLOOR_Y
    for y in range(y0, y1):
        row = (y - y0) // 3
        off = 3 if row % 2 else 0
        for x in range(x0, x1):
            if (y - y0) % 3 == 2 or (x - x0 + off) % 6 == 5:
                c.px(x, y, (0.30, 0.24, 0.21))
            else:
                v = 0.85 + 0.30 * rng.random()
                c.px(x, y, (0.58 * v, 0.21 * v, 0.15 * v))
    # viền đá + lòng lò
    c.rect(FB_X0 - 1, FB_Y0 - 1, FB_X1 + 1, FB_Y1, (0.55, 0.45, 0.40))
    c.rect(FB_X0, FB_Y0, FB_X1, FB_Y1, (0.07, 0.03, 0.02))
    for (x, y) in ((FB_X0, FB_Y0), (FB_X1 - 1, FB_Y0)):
        c.px(x, y, (0.55, 0.45, 0.40))
    # củi + chân đỡ
    c.rect(78, 51, 89, 54, (0.22, 0.11, 0.06))
    c.rect(78, 51, 89, 52, (0.34, 0.18, 0.09))
    c.rect(80, 49, 87, 51, (0.26, 0.13, 0.07))
    c.rect(80, 49, 87, 50, (0.38, 0.20, 0.10))
    c.rect(77, 50, 78, 54, (0.12, 0.12, 0.14))
    c.rect(89, 50, 90, 54, (0.12, 0.12, 0.14))
    # bệ lò
    c.rect(68, 54, 100, FLOOR_Y, (0.62, 0.55, 0.50))
    c.rect(68, 54, 100, 55, (0.80, 0.72, 0.64))
    # kệ lò sưởi
    c.rect(67, 29, 100, 32, (0.50, 0.30, 0.17))
    c.rect(67, 29, 100, 30, (0.70, 0.46, 0.28))
    c.rect(68, 31, 99, 32, (0.24, 0.13, 0.08))


def paint_stockings(c):
    def stocking(x, y, body, stripe=None):
        c.rect(x, y, x + 4, y + 1, (0.92, 0.92, 0.92))
        c.rect(x, y + 1, x + 3, y + 5, body)
        c.rect(x, y + 5, x + 5, y + 7, body)
        c.rect(x + 3, y + 6, x + 5, y + 7, (0.92, 0.92, 0.92))
        if stripe:
            for yy in (y + 2, y + 4):
                c.rect(x, yy, x + 3, yy + 1, stripe)
    stocking(73, 33, (0.78, 0.12, 0.14))
    stocking(82, 33, (0.12, 0.45, 0.22), (0.92, 0.92, 0.92))
    stocking(91, 33, (0.78, 0.12, 0.14))


def paint_candles(c):
    for x in (70, 95):
        c.rect(x, 24, x + 3, 29, (0.90, 0.85, 0.70))
        c.rect(x + 2, 24, x + 3, 29, (0.70, 0.64, 0.52))
        c.rect(x + 1, 23, x + 2, 24, (0.15, 0.10, 0.08))


def paint_wreath(c, rng, lights):
    cx, cy = 82, 17
    for y in range(cy - 8, cy + 8):
        for x in range(cx - 8, cx + 9):
            d = math.hypot(x - cx, (y - cy) * 1.02)
            if 3.7 <= d <= 6.4:
                v = 0.7 + 0.6 * rng.random()
                col = (0.04 * v, 0.26 * v, 0.09 * v)
                if rng.random() < 0.10:
                    col = (0.75, 0.10, 0.12)
                c.px(x, y, col)
    for k in range(7):
        a = k * 2 * math.pi / 7 + 0.4
        x, y = int(round(cx + 5.0 * math.cos(a))), int(round(cy + 5.0 * math.sin(a)))
        lights.append((x, y, GARLAND_COLORS[k % 4], rng.random() * 6.28, 1.0 + rng.random(), 0.6, 1.0))
    red, dark = (0.70, 0.10, 0.12), (0.45, 0.05, 0.08)
    c.rect(78, 22, 82, 25, red)
    c.rect(83, 22, 87, 25, red)
    c.rect(81, 22, 84, 25, dark)
    c.rect(80, 25, 82, 29, red)
    c.rect(83, 25, 85, 28, red)


def paint_garlands(c, rng, lights):
    # dây đèn trên trần
    for x in range(W):
        y = 4 + int(round(2.6 * math.sin(math.pi * ((x % 22) / 22.0))))
        c.px(x, y, (0.06, 0.12, 0.06))
    for k, x in enumerate(range(3, W - 1, 5)):
        y = 4 + int(round(2.6 * math.sin(math.pi * ((x % 22) / 22.0))))
        col = GARLAND_COLORS[k % 4]
        ph = k * 0.9
        lights.append((x, y + 1, col, ph, 1.6, 0.45, 1.0))
        lights.append((x, y + 2, col, ph, 1.6, 0.45, 0.8))
    # vòng lá + đèn dọc kệ lò sưởi
    for x in range(68, 99):
        y = 32 + int(round(1.4 * abs(math.sin(math.pi * (x - 68) / 10.0))))
        c.px(x, y, (0.05, 0.28, 0.10))
        c.px(x, y + 1, (0.03, 0.17, 0.07))
    for k, x in enumerate(range(70, 98, 4)):
        y = 32 + int(round(1.4 * abs(math.sin(math.pi * (x - 68) / 10.0)))) + 2
        lights.append((x, y, GARLAND_COLORS[(k + 1) % 4], k * 1.3, 1.4, 0.5, 1.0))


def paint_tree(c, rng, lights):
    cx = TREE_CX
    c.rect(cx - 2, 50, cx + 3, 55, (0.34, 0.19, 0.09))
    mask = np.zeros((H, W), bool)
    tiers = [(12, 21, 5), (18, 29, 8), (25, 38, 11), (33, 47, 14), (41, 53, 16)]
    for (yt, yb, mh) in tiers:
        for y in range(yt, yb):
            p = (y - yt) / max(1, yb - yt - 1)
            for side in (-1, 1):
                jag = int(rng.integers(-1, 2)) if rng.random() < 0.5 else 0
                half = int(1 + (mh - 1) * p) + jag
                half = max(1, half)
                for dx in range(0, half + 1):
                    x = cx + side * dx
                    if not (0 <= x < W):
                        continue
                    v = 0.75 + 0.5 * rng.random()
                    g = (0.05 * v, 0.21 * v, 0.08 * v)
                    if rng.random() < 0.22:
                        g = (0.09, 0.36, 0.13)
                    if y >= yb - 2:
                        g = tuple(q * 0.55 for q in g)
                    if side < 0 and dx > half * 0.3:
                        g = tuple(q * 1.12 for q in g)
                    c.px(x, y, g)
                    mask[y, x] = True
    # ngôi sao
    star = ["0001000", "0001000", "0011100", "1111111", "0111110", "0110110", "0100010"]
    for dy, row in enumerate(star):
        for dx, bit in enumerate(row):
            if bit == "1":
                c.gpx(cx - 3 + dx, 6 + dy, (1.00, 0.86, 0.25))
    # chọn vị trí đèn / bóng
    inner = mask.copy()
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    pts = np.argwhere(inner)
    rng.shuffle(pts)
    taken = []
    for (y, x) in pts:
        if all(max(abs(x - tx), abs(y - ty)) >= 3 for tx, ty in taken):
            taken.append((x, y))
        if len(taken) >= 80:
            break
    for i, (x, y) in enumerate(taken):
        if i < 9:      # bóng trang trí
            col = [(0.85, 0.15, 0.15), (0.90, 0.70, 0.20), (0.20, 0.35, 0.85)][i % 3]
            for dx in (0, 1):
                for dy in (0, 1):
                    if 0 <= x + dx < W and 0 <= y + dy < H:
                        c.px(x + dx, y + dy, tuple(v * (0.7 if (dx and dy) else 1.0) for v in col))
            c.px(x, y, tuple(min(1, v + 0.45) for v in col))
        else:
            col = TREE_LIGHT_COLORS[i % len(TREE_LIGHT_COLORS)]
            lights.append((x, y, col, rng.random() * 6.28, 1.2 + rng.random() * 2.3, 0.75, 1.1))
    return mask


def paint_presents(c):
    def box(x, y, w, h, body, rib):
        c.rect(x, y, x + w, y + h, body)
        c.rect(x, y, x + w, y + 1, tuple(min(1, v * 1.25) for v in body))
        c.rect(x + w - 1, y, x + w, y + h, tuple(v * 0.7 for v in body))
        mx = x + w // 2
        c.rect(mx, y, mx + 1, y + h, rib)
        my = y + h // 2
        c.rect(x, my, x + w, my + 1, rib)
        c.px(mx - 1, y - 1, rib)
        c.px(mx + 1, y - 1, rib)
        c.px(mx, y - 1, tuple(v * 0.8 for v in rib))
    box(20, 44, 8, 6, (0.10, 0.40, 0.20), (0.80, 0.15, 0.15))
    box(3, 46, 9, 9, (0.55, 0.10, 0.12), (0.85, 0.70, 0.50))
    box(11, 49, 8, 6, (0.15, 0.25, 0.60), (0.80, 0.80, 0.85))
    box(19, 50, 5, 5, (0.85, 0.85, 0.80), (0.20, 0.60, 0.30))
    box(23, 47, 9, 8, (0.80, 0.55, 0.15), (0.70, 0.12, 0.12))


def build_static(rng):
    c = Canvas()
    lights = []   # (x, y, color, phase, speed, depth, gain)
    paint_wall(c, rng)
    paint_floor(c, rng)
    paint_rug(c)
    paint_curtains(c)
    open_mask = paint_window(c, rng)
    c.E[WY0:WY1, WX0:WX1] *= 0.72          # dịu bớt ánh sáng cửa sổ
    paint_tv_cabinet(c)
    paint_fireplace(c, rng)
    paint_stockings(c)
    paint_candles(c)
    paint_wreath(c, rng, lights)
    paint_garlands(c, rng, lights)
    paint_tree(c, rng, lights)
    paint_presents(c)
    return c, lights, open_mask


# ----------------------------------------------------------------------------
# Hiệu ứng động
# ----------------------------------------------------------------------------
class Fire:
    """Lửa kiểu 'DOOM fire': nhiệt toả lên trên, nguội dần, lệch ngang ngẫu nhiên."""

    def __init__(self, rng, fh=FIRE_H, fw=FIRE_W):
        self.rng, self.fh, self.fw = rng, fh, fw
        self.heat = np.zeros((fh + 1, fw), np.float32)
        xs = np.arange(fw)
        c = (fw - 1) / 2
        self.edge = ((xs - c) / c) ** 2
        self.prof = 1.0 - 0.35 * self.edge
        self.acc = 0.0
        for _ in range(30):
            self.step()

    def step(self):
        r, h, fw = self.rng, self.heat, self.fw
        h[-1] = np.clip(self.prof * (0.80 + 0.30 * r.random(fw)), 0, 1)
        idx = np.arange(fw)
        for y in range(self.fh):
            sh = r.integers(-1, 2, fw)
            src = h[y + 1][np.clip(idx + sh, 0, fw - 1)]
            cool = r.random(fw) * 0.14 + 0.03 + 0.08 * self.edge
            h[y] = np.maximum(src - cool, 0)

    def update(self, dt):
        self.acc += dt
        while self.acc >= 1 / 16:
            self.acc -= 1 / 16
            self.step()

    @property
    def energy(self):
        return float(self.heat[:self.fh].mean())

    def colors(self):
        h = self.heat[:self.fh]
        r = np.clip(h * 2.6, 0, 1)
        g = np.clip(h * 2.6 - 0.9, 0, 1) * 0.95
        b = np.clip(h * 3.0 - 2.3, 0, 1) * 0.6
        col = np.stack([r, g, b], -1) * 1.15
        alpha = np.clip((h - 0.10) / 0.2, 0, 1)[..., None]
        return col * alpha, h > 0.10


def tv_program(k, t):
    h, w = TV_SH, TV_SW
    img = np.zeros((h, w, 3), np.float32)
    yy, xx = np.mgrid[:h, :w]
    if k == 0:      # đồi cỏ + mặt trời
        img[:] = (0.35, 0.65, 0.95)
        img[(xx - 9) ** 2 + (yy - 2) ** 2 <= 2.6] = (1.0, 0.88, 0.3)
        ground = 5 + np.sin(xx * 0.6)
        img[yy >= ground] = (0.25, 0.75, 0.30)
        cx = int((t * 1.2) % (w + 4)) - 2
        for dx in (0, 1, 2):
            if 0 <= cx + dx < w:
                img[1, cx + dx] = (0.95, 0.97, 1.0)
    elif k == 1:    # nền tím + ngọn nến
        img[:] = (0.32, 0.10, 0.48)
        img[3:8, 5:7] = (0.95, 0.95, 0.95)
        img[2, 5 + int(t * 6) % 2] = (1.0, 0.85, 0.30)
        img[1, 5] = (1.0, 0.60, 0.20) if math.sin(t * 9) > -0.3 else (0.32, 0.10, 0.48)
    elif k == 2:    # đêm tuyết
        img[:] = (0.05, 0.10, 0.32)
        img[6:, :] = (0.92, 0.95, 1.0)
        for i in range(9):
            fx = (i * 5 + int(math.sin(t * 1.5 + i) * 1.5)) % w
            fy = int(t * 3 + i * 3) % 6
            img[fy, fx] = (1.0, 1.0, 1.0)
    else:           # thanh màu cổ điển
        bars = [(.9, .9, .9), (.9, .9, .1), (.1, .9, .9), (.1, .9, .1),
                (.9, .1, .9), (.9, .1, .1), (.1, .1, .9)]
        for x in range(w):
            img[:, x] = bars[min(6, x * 7 // w)]
    img[1::2] *= 0.82   # scanlines
    return img


class Scene:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.rng = rng
        c, lights, self.open_mask = build_static(rng)
        self.A0, self.E0 = c.A, c.E
        # đèn nhấp nháy
        self.lx = np.array([l[0] for l in lights])
        self.ly = np.array([l[1] for l in lights])
        self.lcol = np.array([l[2] for l in lights], np.float32)
        self.lph = np.array([l[3] for l in lights], np.float32)
        self.lsp = np.array([l[4] for l in lights], np.float32)
        self.ldp = np.array([l[5] for l in lights], np.float32)
        self.lgain = np.array([l[6] for l in lights], np.float32)
        # sao trên trời
        pts = [(43, 12), (46, 14), (52, 11), (56, 19), (44, 19), (48, 17), (55, 13),
               (42, 16), (47, 12), (57, 17), (45, 20), (53, 20)]
        self.stars = [(x, y, rng.random() * 6.28) for x, y in pts]
        # tuyết rơi
        n = 46
        self.sx = rng.uniform(0, WX1 - WX0, n)
        self.sy = rng.uniform(0, WY1 - WY0, n)
        self.sv = rng.uniform(3.0, 7.0, n)
        self.sp = rng.uniform(0, 6.28, n)
        # lửa
        self.fire = Fire(rng)
        self.last_t = 0.0
        self.flick = 1.0
        # bản đồ ánh sáng tĩnh
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        d = np.sqrt(((xx - 83) / 36.0) ** 2 + ((yy - 50) / 24.0) ** 2)
        self.fire_map = (np.clip(1 - d, 0, 1) ** 1.5)[..., None]
        dm = np.sqrt(((xx - 49) / 20.0) ** 2 + ((yy - 24) / 26.0) ** 2)
        self.moon_map = (np.clip(1 - dm, 0, 1) ** 2)[..., None] * 0.22
        nx, ny = (xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)
        self.vig = (1.0 - 0.38 * (nx ** 2 * 0.8 + ny ** 2 * 0.5))[..., None]
        self.yy, self.xx = yy, xx

    # -- helpers --------------------------------------------------------
    @staticmethod
    def blur(a, r):
        k = 2 * r + 1
        p = np.pad(a, ((r, r), (r, r), (0, 0)))
        hsum = sum(p[:, i:i + W] for i in range(k)) / k
        return sum(hsum[i:i + H] for i in range(k)) / k

    def draw_cat(self, A, t):
        yy, xx = self.yy, self.xx
        orange = (0.90, 0.48, 0.16)
        light = (0.98, 0.78, 0.52)
        stripe = (0.62, 0.26, 0.08)
        ry = 2.6 + 0.35 * math.sin(t * 2.2)
        cy = 68.6 - ry
        body = ((xx - 69) / 8.0) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        A[body] = orange
        top = int(cy - ry + 0.5)
        for sx in (65, 68, 71, 74):
            for dy in (0, 1):
                if body[top + dy, sx]:
                    A[top + dy, sx] = stripe
        low = body & (yy > cy + ry * 0.45)
        A[low] = (0.95, 0.62, 0.30)
        # đầu + tai + mặt
        A[63:68, 58:64] = orange
        for (x, y) in ((58, 62), (59, 62), (62, 62), (63, 62), (58, 63), (63, 63)):
            A[y, x] = (0.80, 0.38, 0.12)
        A[65, 59] = A[65, 62] = (0.22, 0.09, 0.05)
        A[66, 60] = A[66, 61] = (0.95, 0.55, 0.52)
        A[67, 60] = A[67, 61] = light
        A[67:69, 63:66] = light
        # đuôi vẫy
        wag = math.sin(t * 3.0)
        for i in range(14):
            x = 76 - i
            lift = int(round(max(0.0, wag) * 2.0 * (i / 13.0) ** 2))
            A[69 - lift, x] = orange if i % 4 != 3 else stripe
            A[70 - lift, x] = (0.78, 0.38, 0.12)
        return A

    # -- khung hình -------------------------------------------------------
    def frame(self, t):
        dt = max(0.0, min(0.1, t - self.last_t))
        self.last_t = t
        fire = self.fire
        fire.update(dt)

        A = self.draw_cat(self.A0.copy(), t)
        E = self.E0.copy()

        # sao lấp lánh
        for x, y, ph in self.stars:
            b = 0.30 + 0.70 * (0.5 + 0.5 * math.sin(t * 2.0 + ph))
            E[y, x] = np.array((0.85, 0.90, 1.0), np.float32) * b

        # tuyết rơi (chỉ vẽ trên nền tối để thấy rõ)
        fx = (self.sx + 1.4 * np.sin(t * 1.3 + self.sp)) % (WX1 - WX0)
        fy = (self.sy + self.sv * t) % (WY1 - WY0)
        ix = (fx.astype(int) + WX0).clip(0, W - 1)
        iy = (fy.astype(int) + WY0).clip(0, H - 1)
        ok = self.open_mask[iy, ix] & (self.E0[iy, ix].mean(-1) < 0.62)
        E[iy[ok], ix[ok]] = (0.95, 0.97, 1.0)

        # đèn nhấp nháy: cây thông, dây đèn, vòng nguyệt quế...
        s = 0.5 + 0.5 * np.sin(t * self.lsp + self.lph)
        b = ((1 - self.ldp) + self.ldp * s ** 1.3) * self.lgain
        E[self.ly, self.lx] = self.lcol * b[:, None]

        # ngôi sao trên đỉnh cây thở nhẹ
        pulse = 0.92 + 0.08 * math.sin(t * 2.5)
        for dy, row in enumerate(("0001000", "0001000", "0011100", "1111111",
                                  "0111110", "0110110", "0100010")):
            for dx, bit in enumerate(row):
                if bit == "1":
                    E[6 + dy, TREE_CX - 3 + dx] = np.array((1.0, 0.86, 0.25), np.float32) * pulse

        # lửa
        fcol, fmask = fire.colors()
        ys = FIRE_BOTTOM - FIRE_H + 1
        reg = E[ys:ys + FIRE_H, FIRE_X0:FIRE_X0 + FIRE_W]
        reg[fmask] = fcol[fmask]
        # than hồng trên củi
        em = 0.55 + 0.45 * math.sin(t * 3.1)
        for (x, y) in ((78, 52), (88, 52), (80, 50), (86, 50), (83, 52)):
            E[y, x] = np.maximum(E[y, x], np.array((0.95, 0.35, 0.08), np.float32) * (0.6 + 0.4 * em))

        # nến
        for k, cx in enumerate((71, 96)):
            fl = math.sin(t * 8.0 + k * 2.0) + 0.5 * math.sin(t * 13.0 + k)
            E[22, cx] = (1.0, 0.88, 0.45)
            if fl > -0.6:
                E[21, cx] = np.array((1.0, 0.62, 0.20), np.float32) * (0.7 + 0.2 * fl)
            E[23, cx] = (0.95, 0.55, 0.18)

        # TV
        k = int(t // 4) % 4
        if (t % 4) < 0.22:
            screen = self.rng.random((TV_SH, TV_SW, 1)).astype(np.float32) * 0.75 + 0.1
            screen = np.repeat(screen, 3, -1)
        else:
            screen = tv_program(k, t)
        screen = screen * (0.88 + 0.06 * math.sin(t * 40.0))
        E[TV_SY0:TV_SY0 + TV_SH, TV_SX0:TV_SX0 + TV_SW] = screen
        # dấu ':' của đồng hồ nhấp nháy mỗi giây
        if int(t) % 2 == 0:
            E[50, 53] = E[52, 53] = (0.10, 0.76, 0.26)

        # ---- ánh sáng ----
        energy = fire.energy
        flick = 0.78 + 1.6 * (energy - 0.22) + 0.04 * math.sin(t * 23.0)
        self.flick += (flick - self.flick) * 0.6
        fl = float(np.clip(self.flick, 0.55, 1.35))
        L = AMBIENT + self.fire_map * (FIRE_COLOR * fl) + self.moon_map * MOON_COLOR
        img = A * L * self.vig + E

        # bloom quanh vật phát sáng
        b1 = self.blur(E, 1)
        b2 = self.blur(b1, 2)
        img = img + 0.32 * b1 + 0.50 * b2

        # tông màu nhẹ cho ấm hơn
        img = np.clip(img, 0.0, 1.0)
        return img ** 0.95


# ----------------------------------------------------------------------------
# Xuất ra terminal
# ----------------------------------------------------------------------------
def fit_to_terminal(grid, cols, rows):
    h, w, _ = grid.shape
    max_h = max(2, (rows - 1) * 2)
    s = min(cols / w, max_h / h, 1.0)
    if s < 1.0:
        nw = max(8, int(w * s))
        nh = max(8, int(h * s)) // 2 * 2
        ys = (np.arange(nh) * h / nh).astype(int)
        xs = (np.arange(nw) * w / nw).astype(int)
        grid = grid[ys][:, xs]
    return grid


def render_frame(grid, pad=""):
    """grid (H, W, 3) float [0,1], H chẵn. '▀': fg = pixel trên, bg = pixel dưới."""
    c = (np.clip(grid, 0, 1) * 255 + 0.5).astype(np.uint8)
    h = c.shape[0] - (c.shape[0] % 2)
    top = c[0:h:2].tolist()
    bot = c[1:h:2].tolist()
    lines = []
    for trow, brow in zip(top, bot):
        parts = [pad]
        last = None
        for (tr, tg, tb), (br, bg, bb) in zip(trow, brow):
            code = f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m"
            if code != last:
                parts.append(code)
                last = code
            parts.append(HALF_BLOCK)
        parts.append("\x1b[0m\x1b[K")
        lines.append("".join(parts))
    return "\n".join(lines)


def main():
    fps = 30.0
    frame_delay = 1.0 / fps
    scene = Scene()

    os.system("")                                   # bật ANSI trên Windows
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l\x1b[2J")        # màn hình phụ + ẩn con trỏ
    out.flush()

    t0 = time.perf_counter()
    last_size = None
    try:
        while True:
            loop_start = time.perf_counter()
            t = loop_start - t0

            cols, rows = shutil.get_terminal_size((100, 39))
            if (cols, rows) != last_size:
                out.write("\x1b[2J")
                last_size = (cols, rows)

            grid = fit_to_terminal(scene.frame(t), cols, rows)
            pad = " " * max(0, (cols - grid.shape[1]) // 2)
            header = f" Christmas Eve  |  t={t:6.1f}s  |  Ctrl+C de thoat "
            out.write("\x1b[?2026h\x1b[H" + header[:cols] + "\x1b[K\n"
                      + render_frame(grid, pad) + "\x1b[?2026l")
            out.flush()

            sleep_for = frame_delay - (time.perf_counter() - loop_start)
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        out.flush()


if __name__ == "__main__":
    main()