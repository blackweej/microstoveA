"""합성 측정대 영상 생성기. reference/sim.py에서 이식했다.

시제품과 다른 점 (§13.2):
- 접시 색은 필수 인자다. 시제품은 흰 접시가 기본이라 가림 수치가 운용 조건과 달랐다.
- API 4: 빨간 기준 원이 없다. 스케일은 접시 지름 PLATE_D_CM에서 나온다.
- cam_zoom은 카메라 높이 변화를 흉내 낸다(영상 중심 기준 확대, 1.02 = 2% 가까워짐).
- rng는 음식 모양을, noise_rng는 질감과 센서 잡음을 정한다. 같은 음식을 반복 촬영할 수 있다.
"""
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, shift as ndshift

W, H, SS = 640, 480, 4          # 출력 해상도, 초표본 배율
K = 16.0                        # px/cm (참값)
PLATE_D_CM = 24.0                # 접시 지름 (cm)
PCX, PCY, PR = 320.0, 240.0, PLATE_D_CM / 2 * K   # 접시 중심·반지름 (px)
MARGIN = 6                      # area.cfg plate_margin_px

# 초표본 좌표 (px 단위, 픽셀 중심)
yy, xx = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32)
xx = (xx + 0.5) / SS
yy = (yy + 0.5) / SS

PLATES = {"white": (235, 233, 228), "blue": (60, 105, 165)}
FOODS = ("pizza", "chicken", "yangnyeom", "dumpling", "rice")


def disk(cx, cy, r):
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def ellipse(cx, cy, a, b, th):
    c, s = np.cos(th), np.sin(th)
    dx, dy = xx - cx, yy - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def make_food(kind, rng):
    """음식 마스크(초표본)와 색 층을 돌려준다."""
    layers = []      # (mask, 색 또는 "speckle")
    if kind == "pizza":
        ang0 = rng.uniform(0, 2 * np.pi)
        R_ = 11 * K
        half = np.deg2rad(25)
        ax, ay = PCX - 4 * K * np.cos(ang0), PCY - 4 * K * np.sin(ang0)
        dx, dy = xx - ax, yy - ay
        rr = np.hypot(dx, dy)
        dang = np.angle(np.exp(1j * (np.arctan2(dy, dx) - ang0)))
        m = (rr <= R_) & (np.abs(dang) <= half)
        layers.append((m & (rr > R_ - 1.0 * K), (205, 150, 80)))
        layers.append((m & (rr <= R_ - 1.0 * K), (238, 195, 95)))
        for t in np.linspace(0.3, 0.8, 4):
            c = (ax + t * R_ * np.cos(ang0 + rng.uniform(-0.15, 0.15)),
                 ay + t * R_ * np.sin(ang0 + rng.uniform(-0.15, 0.15)))
            layers.append((m & disk(*c, 1.1 * K), (172, 40, 32)))
        return m, layers
    if kind in ("chicken", "yangnyeom"):
        col = (150, 92, 42) if kind == "chicken" else (168, 48, 34)
        m = np.zeros_like(xx, bool)
        for _ in range(5):
            for _try in range(50):
                rr_, aa = rng.uniform(0, 6.5 * K), rng.uniform(0, 2 * np.pi)
                e = ellipse(PCX + rr_ * np.cos(aa), PCY + rr_ * np.sin(aa), rng.uniform(2.2, 3.0) * K,
                            rng.uniform(1.6, 2.2) * K, rng.uniform(0, np.pi))
                if not (e & m).any():
                    break
            m |= e
        layers.append((m, col))
        return m, layers
    if kind == "dumpling":
        m = np.zeros_like(xx, bool)
        for _ in range(6):
            for _try in range(80):
                rr_, aa, th = rng.uniform(0, 6.5 * K), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
                cx, cy = PCX + rr_ * np.cos(aa), PCY + rr_ * np.sin(aa)
                e = ellipse(cx, cy, 2.0 * K, 1.4 * K, th)
                e &= (np.cos(th) * (yy - cy) - np.sin(th) * (xx - cx)) >= -0.3 * K    # 반달
                if not (e & m).any():
                    break
            m |= e
        layers.append((m, (232, 226, 210)))
        return m, layers
    if kind == "rice":
        m = np.zeros_like(xx, bool)
        for _ in range(25):
            rr_, aa = rng.uniform(0, 6 * K), rng.uniform(0, 2 * np.pi)
            m |= disk(PCX + rr_ * np.cos(aa), PCY + rr_ * np.sin(aa), rng.uniform(1.0, 2.0) * K)
        layers.append((m, "speckle"))
        return m, layers
    raise ValueError(kind)


def render(plate, food=None, rng=None, noise_rng=None, noise=2.0, blur=0.7, cam_zoom=1.0):
    """RGB uint8 영상과 음식 참 면적(cm², 카메라 이동 전 기준)을 돌려준다."""
    rng = rng or np.random.default_rng(0)
    noise_rng = noise_rng or rng
    img = np.empty((H * SS, W * SS, 3), np.float32)
    img[:] = (90, 90, 95)
    pm = disk(PCX, PCY, PR)
    img[pm] = PLATES[plate]
    fm = np.zeros_like(pm)
    if food:
        fm, layers = make_food(food, rng)
        fm &= pm
        # 그림자: 왼쪽 위 조명 → 오른쪽 아래로 4 px, 접시 위에서 0.72배
        sh = ndshift(fm.astype(np.float32), (4 * SS, 4 * SS), order=0) > 0.5
        sh = gaussian_filter(sh.astype(np.float32), 2 * SS) * (pm & ~fm)
        img *= (1 - 0.28 * sh)[..., None]
        for msk, col in layers:
            msk = msk & pm
            if isinstance(col, str):
                pal = np.array([(200, 150, 90), (240, 220, 150), (120, 160, 60), (200, 70, 45), (170, 120, 70)],
                               np.float32)
                blk = (np.floor(xx / 0.35) * 7919 + np.floor(yy / 0.35) * 104729).astype(np.int64) % 5
                img[msk] = pal[blk[msk]]
            else:
                tex = noise_rng.normal(0, 10, msk.sum())[:, None]
                img[msk] = np.clip(np.array(col, np.float32) + tex, 0, 255)
    if cam_zoom != 1.0:   # 카메라 높이 변화: 영상 중심 기준 확대 (조명 비네팅은 카메라가 아니라 조명에 붙어 있다고 둔다)
        c = np.array([H * SS / 2, W * SS / 2])
        img = np.stack([affine_transform(img[..., k], np.eye(2) / cam_zoom, offset=c - c / cam_zoom, order=1,
                                         mode="nearest") for k in range(3)], -1)
    # 조명 비네팅
    vig = 1 - 0.15 * ((xx - PCX) ** 2 + (yy - PCY) ** 2) / 300 ** 2
    img *= vig[..., None]
    # 센서 적분(초표본 평균) → 렌즈 흐림 → 잡음
    out = img.reshape(H, SS, W, SS, 3).mean(axis=(1, 3))
    out = gaussian_filter(out, (blur, blur, 0))
    out = np.clip(out + noise_rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    true_food = fm.sum() / SS ** 2 / K ** 2           # cm²
    return out, true_food


def area_config(**kw):
    """config/area.cfg에 해당하는 합성 장면용 값."""
    cfg = dict(plate_diameter_cm=PLATE_D_CM, plate_cx=PCX, plate_cy=PCY, plate_r=PR - MARGIN,
               plate_margin_px=MARGIN, plate_tol=0.005, chroma_tol=0.035, shade_lo=0.55, shade_hi=1.12,
               min_part_px=40, light_lo=0.80, light_hi=1.08, edge_tol=0.10, empty_tol=0.01)
    cfg.update(kw)
    return cfg
