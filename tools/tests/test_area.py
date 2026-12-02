"""§13.2 T-A1~A11: 합성 영상으로 면적 모듈 회귀를 감시한다. 접시를 안 적으면 파랑. API 4 (기준 원 없음)."""
import time

import numpy as np
import pytest

import foodcv as fc
import sim_area as sim

BIAS_48 = dict(pizza=4.2, chicken=5.9, yangnyeom=6.6, rice=4.5, dumpling=11.2)   # §4.8 파란 접시 %


def bgr(img):
    return img[..., ::-1]


def rng(seed):
    return np.random.default_rng(seed)


@pytest.fixture(scope="module")
def empty_blue():
    return sim.render("blue", rng=rng(1))[0]


@pytest.fixture
def meter(lib, empty_blue):
    m = fc.AreaMeter(lib, sim.area_config())
    assert m.calibrate(bgr(empty_blue)) == fc.AREA_OK
    return m


def test_a1_scale_from_plate(lib):
    """보정 12회: s = A_plate / N_plate가 참값 1/K²에서 1% 안, 보정 사이 흔들림 0.1% 이하."""
    errs = []
    for i in range(12):
        m = fc.AreaMeter(lib, sim.area_config())
        assert m.calibrate(bgr(sim.render("blue", rng=rng(40 + i))[0])) == fc.AREA_OK
        r = m.measure(bgr(sim.render("blue", rng=rng(90 + i))[0]))
        assert r.status == fc.AREA_EMPTY
        errs.append(r.scale * sim.K ** 2 - 1)
    assert max(abs(e) for e in errs) <= 0.01
    assert np.std(errs) <= 0.001


@pytest.mark.parametrize("food", [None, "pizza"])
@pytest.mark.parametrize("zoom", [0.98, 0.99, 1.01, 1.02])
def test_a2_camera_height(meter, food, zoom):
    """카메라가 1% 이상 가까워지거나 멀어지면 스케일이 틀리므로 AREA_PLATE_MOVED."""
    r = meter.measure(bgr(sim.render("blue", food=food, rng=rng(5), cam_zoom=zoom)[0]))
    assert r.status == fc.AREA_PLATE_MOVED, (zoom, r.status_name, r.plate_r)


@pytest.mark.parametrize("food", sim.FOODS)
def test_a4_a5_foods(meter, food):
    """T-A4: 전부 OK, 같은 음식 반복 표준편차 ≤ 1%. T-A5: 평균 치우침이 §4.8 ±1.5%p."""
    bias = []
    for i in range(10):
        img, true = sim.render("blue", food=food, rng=rng(100 + i))
        r = meter.measure(bgr(img))
        assert r.status == fc.AREA_OK, (food, i, r.status_name)
        bias.append((r.food_cm2 / true - 1) * 100)
    assert abs(np.mean(bias) - BIAS_48[food]) <= 1.5, np.mean(bias)

    areas = []
    for i in range(10):
        img, _ = sim.render("blue", food=food, rng=rng(7), noise_rng=rng(200 + i))
        r = meter.measure(bgr(img))
        assert r.status == fc.AREA_OK
        areas.append(r.food_cm2)
    assert np.std(areas) / np.mean(areas) <= 0.01


def test_a6_white_on_white(lib):
    m = fc.AreaMeter(lib, sim.area_config())
    assert m.calibrate(bgr(sim.render("white", rng=rng(1))[0])) == fc.AREA_OK
    for i in range(10):
        img, _ = sim.render("white", food="dumpling", rng=rng(60 + i))
        assert m.measure(bgr(img)).status == fc.AREA_EMPTY


def test_a7_empty_and_misplaced_calibration(lib, meter):
    assert meter.measure(bgr(sim.render("blue", rng=rng(6))[0])).status == fc.AREA_EMPTY
    img = sim.render("blue", rng=rng(8))[0]
    m = fc.AreaMeter(lib, sim.area_config())
    assert m.calibrate(bgr(np.roll(img, 12, 1))) == fc.AREA_PLATE_MOVED        # 접시가 cfg 자리에 없음
    m = fc.AreaMeter(lib, sim.area_config(plate_r=sim.PR - sim.MARGIN - 8))    # calib_tool 기록이 틀림
    assert m.calibrate(bgr(img)) == fc.AREA_PLATE_MOVED
    with pytest.raises(fc.FoodCVError):
        m.measure(bgr(img))


def test_a8_speed(meter):
    img = np.ascontiguousarray(bgr(sim.render("blue", food="chicken", rng=rng(9))[0]))
    meter.measure(img)
    t0 = time.perf_counter()
    for _ in range(10):
        meter.measure(img)
    assert (time.perf_counter() - t0) / 10 <= 0.050


def test_a9_lighting(meter):
    img = sim.render("blue", food="pizza", rng=rng(5))[0]
    scaled = lambda k: bgr(np.clip(img * k, 0, 255).astype(np.uint8))
    for k in (1.15, 1.2):
        assert meter.measure(scaled(k)).status == fc.AREA_LIGHT_CHANGED, k
    for k in (0.9, 1.05):
        assert meter.measure(scaled(k)).status == fc.AREA_OK, k


@pytest.mark.parametrize("food", [None, "chicken"])
def test_a10_plate_moved(meter, food):
    img = sim.render("blue", food=food, rng=rng(7))[0]
    for dx, dy in ((16, 0), (-16, 0), (0, 16), (0, -16)):
        r = meter.measure(bgr(np.roll(np.roll(img, dx, 1), dy, 0)))
        assert r.status == fc.AREA_PLATE_MOVED, (dx, dy, r.status_name)


@pytest.mark.parametrize("food", sim.FOODS)
def test_a11_calibrate_with_food(lib, food):
    m = fc.AreaMeter(lib, sim.area_config())
    img = sim.render("blue", food=food, rng=rng(100))[0]
    assert m.calibrate(bgr(img)) == fc.AREA_NOT_EMPTY
    with pytest.raises(fc.FoodCVError):
        m.measure(bgr(img))


def test_cfg_rejects_unset_values(tmp_path):
    p = tmp_path / "area.cfg"
    p.write_text("plate_diameter_cm = ?\nchroma_tol = 0.035\n", encoding="utf-8")
    with pytest.raises(ValueError):
        fc.read_area_cfg(str(p))
