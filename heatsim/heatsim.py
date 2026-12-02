"""전자레인지 가열 시뮬레이터: 음식이 목표 온도에 닿는 시간을 품질 한계와 함께 구하고, 실험 3회로 보정한다.

A파트(foodcv) 밖의 도구다. C파트 시간식 t = a'·x + b, x = (Σ A_i^γ)(T_f − T₀) (A_PART_SPEC §9)의 값을 낸다.

    python heatsim/heatsim.py                     # 시간표 (calibration.toml이 있으면 보정값 적용)
    python heatsim/heatsim.py --watt 1000
    python heatsim/heatsim.py plan                # 프로파일마다 실험 3회 조건 → tests_template.csv
    python heatsim/heatsim.py calibrate tests.csv # 실험 결과로 θ_P, θ_E 보정 → calibration.toml
    python heatsim/heatsim.py study               # 가상 실험: 3회 보정으로 충분한지 몬테카를로로 확인
    python heatsim/heatsim.py check               # 에너지·물 보존 자체 검사

모델 (두께 방향 1차원, 음식 가운데 기둥 + 모서리 기둥):
- 엔탈피법: 언 구간(T ≤ T_s), 녹는 구간(T_s–T_l, 융해열 w·L), 녹은 구간. 칸마다 재료가 다를 수 있다(피자 = 치즈 + 도우).
- 흡수 출력 P = P_rated · θ_P · η(m_eff). 언 칸과 마른 칸은 덜 먹는다. 출력은 윗면·아랫면에서 들어와
  침투 깊이 d_p로 줄어든다 (Lambert). 출력 단계(%)는 duty_period_s 주기로 켜고 끈다.
- 수분: 윗면 증발 j = θ_E · h_m (a_w ρ_v,sat(T) − ρ_v,air) (Lewis 상사), 안쪽 수분 이동(확산),
  100 °C를 넘는 에너지는 끓어서 날아간다. 물이 dry_ratio 밑으로 마른 칸은 100 °C 위로 오른다(탐).
- 모서리 기둥은 출력이 edge_factor배다. 탐은 모서리, 재료 상한(치즈 넘침)과 목표 온도는 가운데 기둥으로 본다.
  (모서리 치즈가 끓는 것은 보통이다. 가운데 치즈층까지 상한을 넘으면 기름이 갈라지고 넘친다)
- 끄고 stand_s 동안 전도·증발만 계산한 뒤 판정: 평균 ≥ T_f, 냉점(겉 skin_mm 뺀 안쪽) ≥ T_f − cold_margin, 품질 한계 안.
한계: 옆 방향 핫스팟은 edge_factor 하나로만 흉내 낸다. 용기·포장·김은 없다.
"""
import argparse
import copy
import csv
import itertools
import math
import os
import sys
import tomllib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T_REF = -40.0          # 엔탈피 0점 (°C)
H_FG = 2.26e6          # 물의 증발열 (J/kg)
R_V = 461.5            # 수증기 기체 상수 (J/kgK)
N_CELLS = 24


def rho_v_sat(T):
    """포화 수증기 밀도 (kg/m³), Magnus 식. 100 °C 위는 100 °C 값."""
    T = np.minimum(T, 100.0)
    return 610.94 * np.exp(17.625 * T / (T + 243.04)) / (R_V * (T + 273.15))


class Food:
    """두께 방향 칸마다 물성. layers는 위에서부터."""

    def __init__(self, cfg, p, n):
        ph = cfg["phase"]
        layers = p.get("layers") or [{"material": p["material"], "frac": 1.0}]
        frac = np.array([l["frac"] for l in layers], float)
        edges = np.cumsum(frac / frac.sum())
        idx = np.minimum(np.searchsorted(edges, (np.arange(n) + 0.5) / n), len(layers) - 1)
        mats = [cfg["material"][l["material"]] for l in layers]

        def col(key, default=None):
            return np.array([mats[i].get(key, default) for i in idx], float)

        self.names = [l["material"] for l in layers]
        self.layer = idx
        self.rho, self.w0 = col("rho"), col("water")
        self.ct, self.cf = col("c_thawed"), col("c_frozen")
        self.kt, self.kf = col("k_thawed"), col("k_frozen")
        self.dpt, self.dpf = col("dp_thawed_cm") / 100, col("dp_frozen_cm") / 100
        self.maxc = col("max_c", np.inf)
        self.Ts, self.Tl = ph["t_solidus"], ph["t_liquidus"]
        self.H1 = self.cf * (self.Ts - T_REF)
        self.H2 = self.H1 + self.w0 * ph["latent_j_kg"] + self.cf * (self.Tl - self.Ts)
        self.Hb = self.H_of_T(100.0)
        self.rho_mean = float(self.rho.mean())

    def H_of_T(self, T):
        return np.where(T <= self.Ts, self.cf * (T - T_REF),
               np.where(T < self.Tl, self.H1 + (T - self.Ts) / (self.Tl - self.Ts) * (self.H2 - self.H1),
                        self.H2 + self.ct * (T - self.Tl)))

    def T_of_H(self, H):
        return np.where(H <= self.H1, T_REF + H / self.cf,
               np.where(H < self.H2, self.Ts + (H - self.H1) / (self.H2 - self.H1) * (self.Tl - self.Ts),
                        self.Tl + (H - self.H2) / self.ct))

    def frozen(self, H):
        return np.clip((self.H2 - H) / (self.H2 - self.H1), 0, 1)


class Model:
    """두께 L(m), 질량 m(kg)인 음식 하나. theta = (θ_P 출력 배율, θ_E 증발 배율)."""

    def __init__(self, cfg, p, L, m, theta=(1.0, 1.0), n=N_CELLS):
        self.cfg, self.p, self.n = cfg, p, n
        self.f = f = Food(cfg, p, n)
        self.L, self.m = L, m
        self.dx = L / n
        self.area = m / (f.rho_mean * L)
        self.thP, self.thE = theta
        self.ov, self.ev = cfg["oven"], cfg["evap"]
        alpha = float((np.maximum(f.kf, f.kt) / (f.rho * np.minimum(f.cf, f.ct))).max())
        dt = min(0.25, 0.4 * self.dx ** 2 / max(alpha, self.ev["diff_m2_s"]))
        self.per_s = int(math.ceil(1 / dt))
        self.dt = 1.0 / self.per_s
        m0 = self.ov["load_m0_kg"]
        self._eta = lambda me: (1 - math.exp(-me / m0)) / (1 - math.exp(-1 / m0))
        self.hm = self.thE * self.ov["h_top"] / (1.2 * 1006 * 0.9)         # Lewis 상사, Le^(2/3) ≈ 0.9
        self.rv_air = self.ev["air_rh"] * float(rho_v_sat(np.float64(self.ov["t_air"])))
        self.cell_m = f.rho * self.dx                                      # kg/m² (칸마다)
        self.mpa = float(self.cell_m.sum())
        self.rho_if = 0.5 * (f.rho[1:] + f.rho[:-1])
        self.wdry = self.ev["dry_ratio"] * f.w0
        inner = (np.arange(n) + 0.5) * self.dx >= cfg["target"]["skin_mm"] / 1000
        self.inner = inner if inner.any() else np.ones(n, bool)           # 냉점을 찾는 칸

    def new(self, T0):
        return dict(H=self.f.H_of_T(float(T0)).astype(float), wat=self.f.w0.copy(), loss=0.0)

    def absorbed_w(self, s):
        f = self.f
        phi = f.frozen(s["H"])
        ratio = np.clip(s["wat"] / f.w0, 0.05, 1)
        frac = float(((1 - phi * (1 - self.ov["ice_absorb"])) * ratio * self.cell_m).sum()) / self.mpa
        return self.ov["rated_w"] * self.thP * self._eta(self.m * frac)

    def step(self, s, power_pa):
        """power_pa: 이 기둥에 들어가는 출력 (W/m²)."""
        f, dx, dt = self.f, self.dx, self.dt
        H, wat = s["H"], s["wat"]
        T = f.T_of_H(H)
        phi = f.frozen(H)
        k = f.kt + phi * (f.kf - f.kt)
        kh = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1])
        flux = kh * (T[1:] - T[:-1]) / dx
        q = np.zeros_like(H)
        q[:-1] += flux
        q[1:] -= flux
        q[0] -= self.ov["h_top"] * (T[0] - self.ov["t_air"])
        # 윗면 증발 j = θ_E h_m (a_w ρ_v,sat(T) − ρ_v,air)
        aw = min(1.0, wat[0] / (self.ev["aw_ref"] * f.w0[0]))
        j = max(0.0, self.hm * (float(rho_v_sat(T[0])) * aw - self.rv_air))
        j = min(j, max(wat[0] - self.wdry[0], 0.0) * self.cell_m[0] / dt)
        q[0] -= j * H_FG
        wflux = self.ev["diff_m2_s"] * self.rho_if * (wat[1:] - wat[:-1]) / dx     # kg/m²s
        dw = np.zeros_like(wat)
        dw[:-1] += wflux
        dw[1:] -= wflux
        dw[0] -= j
        if power_pa > 0:
            ratio = np.clip(wat / f.w0, 0.05, 1)
            dp = np.exp(np.log(f.dpt) + phi * (np.log(f.dpf) - np.log(f.dpt))) / ratio
            tau = dx / dp
            cum = np.concatenate(([0.0], np.cumsum(tau)))
            top = np.exp(-cum[:-1]) - np.exp(-cum[1:])
            rcum = np.concatenate(([0.0], np.cumsum(tau[::-1])))
            bot = (np.exp(-rcum[:-1]) - np.exp(-rcum[1:]))[::-1]
            w = top + bot
            q += power_pa * w / w.sum()
        H = H + dt * q / self.cell_m
        wat = wat + dt * dw / self.cell_m
        # 100 °C를 넘는 에너지는 물을 끓인다. 마른 칸은 그대로 오른다
        boil = np.clip(np.maximum(H - f.Hb, 0.0) / H_FG, 0.0, np.maximum(wat - self.wdry, 0.0))
        H = H - boil * H_FG
        wat = wat - boil
        return dict(H=H, wat=wat, loss=s["loss"] + j * dt + float((boil * self.cell_m).sum()))

    def on(self, t, level):
        if level >= 100:
            return True
        per = self.ov["duty_period_s"]
        return (t % per) < level / 100 * per

    def heat(self, T0, level, t_max, stop=None, edge=True):
        """1초마다 가운데 기둥 상태를 기록한다. 품질 위반(치즈 상한, 탐)이 처음 난 시각도 센다."""
        f, q = self.f, self.cfg["quality"]
        c = self.new(T0)
        e = self.new(T0) if edge else None
        snaps, viol, peak = [c], dict(maxc=None, burn=None), [float(f.T_of_H(c["H"]).max())]
        for sec in range(1, int(t_max) + 1):
            for k in range(self.per_s):
                P = self.absorbed_w(c) / self.area if self.on(sec - 1 + k * self.dt, level) else 0.0
                c = self.step(c, P)
                if e is not None:
                    e = self.step(e, P * q["edge_factor"])
            snaps.append(c)
            hot = -1e9
            for col in (c, e) if e is not None else (c,):
                T = f.T_of_H(col["H"])
                hot = max(hot, float(T.max()))
                if viol["maxc"] is None and col is c and (T > f.maxc).any():   # 치즈 넘침은 전체 층 기준
                    viol["maxc"] = sec
                if viol["burn"] is None and (T > q["burn_c"]).any():
                    viol["burn"] = sec
            peak.append(hot)
            if stop and stop(c):
                break
        return snaps, viol, peak

    def stand(self, s):
        for _ in range(int(round(self.cfg["target"]["stand_s"] * self.per_s))):
            s = self.step(s, 0.0)
        return s

    def report(self, s):
        T = self.f.T_of_H(s["H"])
        return dict(mean=float((T * self.cell_m).sum()) / self.mpa, tmin=float(T[self.inner].min()), core=float(T[self.n // 2]),
                    surf=float(T[0]), loss_pct=100 * s["loss"] / self.mpa, loss_g=s["loss"] * self.area * 1000)


def max_loss(cfg, p):
    return p.get("max_loss_pct", cfg["quality"]["max_loss_pct"])


def find_time(M, T0, T_f, level, t_max=1800):
    """끄고 stand 후 평균 ≥ T_f, 냉점 ≥ T_f − margin이 되는 가장 짧은 시간과 그때의 품질. 못 닿으면 None."""
    cold = T_f - M.cfg["target"]["cold_margin_c"]
    ok = lambda r: r["mean"] >= T_f and r["tmin"] >= cold
    # 가열 중 평균이 T_f + extra를 넘으면 멈추고, stand 뒤에도 목표 안이면 그 안에서 찾는다.
    # stand 동안 많이 식는 음식(얇고 잘 마르는 것)은 extra를 늘려 더 데운다.
    for extra in (10, 20, 35, None):
        stop = None if extra is None else             (lambda c, e=extra: (lambda r: r["mean"] >= T_f + e and r["tmin"] >= cold + 5)(M.report(c)))
        snaps, viol, peak = M.heat(T0, level, t_max, stop)
        cache = {}

        def after(i):
            if i not in cache:
                cache[i] = M.report(M.stand(snaps[i]))
            return cache[i]

        hi = len(snaps) - 1
        if ok(after(hi)):
            break
        if hi >= t_max:
            return None
    else:
        return None
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(after(mid)):
            hi = mid
        else:
            lo = mid
    r = dict(after(hi), t=hi, peak=max(peak[:hi + 1]))
    bad = []
    if viol["maxc"] is not None and viol["maxc"] <= hi:
        bad.append("치즈과열" if "cheese" in M.f.names else "상한초과")
    if viol["burn"] is not None and viol["burn"] <= hi:
        bad.append("탐")
    if r["loss_pct"] > max_loss(M.cfg, M.p):
        bad.append("마름")
    r["bad"] = bad
    return r


def cases(cfg, p):
    """(라벨, ΣA^γ, 두께 m, 질량 kg, 조각 면적, 개수) 목록. 크기 순."""
    if not p["uses_area"]:
        return [(f"{p['mass_g']:.0f} g", 1.0, p["thickness_cm"] / 100, p["mass_g"] / 1000, None, None)]
    rho = Food(cfg, p, N_CELLS).rho_mean
    out = []
    for a, n in itertools.product(p["piece_cm2"], p["count"]):
        m_piece = p["k_mass"] * a ** p["gamma"]                    # g
        out.append((f"{a:g} cm² × {n}", n * a ** p["gamma"], m_piece / 1000 / (rho * a * 1e-4),
                    n * m_piece / 1000, a, n))
    return sorted(out, key=lambda c: c[3])


def geometry(cfg, p, mass_g, piece_cm2=None, count=None):
    """실험에서 잰 질량으로 두께를 다시 구한다."""
    if not p["uses_area"]:
        return p["thickness_cm"] / 100
    return (mass_g / count) / 1000 / (Food(cfg, p, N_CELLS).rho_mean * piece_cm2 * 1e-4)


def key(p):
    return f"{p['class_id']}/{p['state']}"


def load_theta(path=os.path.join(HERE, "calibration.toml")):
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        return {k: (v["theta_P"], v["theta_E"]) for k, v in tomllib.load(f).items()}


def dial(t, step):
    return int(math.ceil(t / step) * step)


def mmss(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def choose_level(cfg, p, theta, n=N_CELLS):
    """대표 크기·대표 T0에서 품질을 지키는 가장 빠른 출력 단계. (단계, 결과, 단계별 결과)"""
    cs = cases(cfg, p)
    label, sA, L, m, a, cnt = cs[len(cs) // 2]
    T0 = cfg["target"]["rep_T0"][p["state"]]
    tried = []
    for level in cfg["oven"]["power_levels"]:
        r = find_time(Model(cfg, p, L, m, theta, n), T0, p["T_f"], level)
        tried.append((level, r))
        if r and not r["bad"]:
            return level, r, tried
    reached = [(lv, r) for lv, r in tried if r]
    lv, r = min(reached, key=lambda x: len(x[1]["bad"])) if reached else tried[0]
    return lv, r, tried


def run_profile(p, cfg, theta):
    T_f, step = p["T_f"], cfg["oven"]["dial_step_s"]
    tag = f"보정 θ_P={theta[0]:.3f} θ_E={theta[1]:.3f}" if theta != (1.0, 1.0) else "보정 전"
    print(f"\n=== {key(p)}  (T_f = {T_f} °C, {cfg['oven']['rated_w']:.0f} W, {tag}) ===")
    level, rep, tried = choose_level(cfg, p, theta)
    for lv, r in tried:
        if r is None:
            print(f"  출력 {lv:3d}%: 1800 s 안에 목표에 못 닿음")
        else:
            print(f"  출력 {lv:3d}%: {r['t']:4d}s  평균 {r['mean']:5.1f}  냉점 {r['tmin']:5.1f}  모서리 최고 {r['peak']:5.1f}"
                  f"  수분 −{r['loss_pct']:.1f}%  {'품질 OK' if not r['bad'] else '× ' + ','.join(r['bad'])}")
    print(f"  → 출력 {level}%로 시간표를 만든다")
    print(f"{'크기':>14} {'질량':>6} {'두께':>6} {'T0':>5} | {'시간':>5} {'다이얼':>6} | {'평균':>5} {'냉점':>5} {'모서리':>5} {'수분':>6} 품질")
    fit, rows = [], []
    for label, sA, L, m, a, cnt in cases(cfg, p):
        for T0 in p["T0"]:
            r = find_time(Model(cfg, p, L, m, theta), T0, T_f, level)
            head = f"{label:>14} {m * 1000:5.0f}g {L * 100:5.1f}cm {T0:5.0f} |"
            if r is None:
                print(head + "  1800 s 안에 목표에 못 닿음")
                continue
            rows.append((label, sA, L, m, T0, r))
            fit.append((sA * (T_f - T0), r["t"]))
            print(head + f" {r['t']:4d}s {mmss(dial(r['t'], step)):>6} | {r['mean']:5.1f} {r['tmin']:5.1f}"
                  f" {r['peak']:5.1f} {-r['loss_pct']:5.1f}% {'OK' if not r['bad'] else '× ' + ','.join(r['bad'])}")
    out = dict(name=key(p), level=level, rep=rep)
    if len(fit) >= 2 and np.ptp([x for x, _ in fit]) > 0:
        x, t = np.array(fit, float).T
        a_, b_ = np.polyfit(x, t, 1)
        pred = a_ * x + b_
        r2 = 1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        unit = "s/K" if not p["uses_area"] else f"s/(cm^{2 * p['gamma']:g}·K)"
        print(f"  C파트 시간식: a' = {a_:.4g} {unit}, b = {b_:.1f} s, R² = {r2:.4f}, 최대 잔차 {np.abs(t - pred).max():.1f} s"
              f"  (출력 {level}%)")
        out.update(a=a_, b=b_)
        cs = cases(cfg, p)
        out["err_dt"] = a_ * cs[len(cs) // 2][1] * cfg["target"]["sensor_err_c"]
    nbad = sum(1 for row in rows if row[5]["bad"])
    if nbad:
        print(f"  ! {nbad}/{len(rows)}개 조건에서 품질 한계를 넘는다 (큰 조각·두꺼운 음식). 출력을 더 낮추거나 t_max로 막을 것")
    return out


# ---------------- 실험 3회: 계획·보정·가상 실험 ----------------

def plan_tests(cfg, p, theta=(1.0, 1.0), n=N_CELLS):
    """보정용 실험 3회 조건. 면적 품목은 작은·중간·큰 크기를 예측 시간에, 정량 품목은 같은 제품을 예측 시간의
    0.75·1·1.25배로 돌린다. 시간이 달라야 출력(θ_P)과 증발(θ_E)이 갈린다."""
    level, rep, _ = choose_level(cfg, p, theta, n)
    T0 = cfg["target"]["rep_T0"][p["state"]]
    step = cfg["oven"]["dial_step_s"]
    cs = cases(cfg, p)
    tests = []
    if p["uses_area"]:
        for c in (cs[0], cs[len(cs) // 2], cs[-1]):
            label, sA, L, m, a, cnt = c
            r = find_time(Model(cfg, p, L, m, theta, n), T0, p["T_f"], level)
            t = dial(r["t"] if r else 600, step)
            tests.append(dict(class_id=p["class_id"], state=p["state"], piece_cm2=a, count=cnt,
                              mass_g=round(m * 1000, 1), T0=T0, level=level, time_s=t))
    else:
        label, sA, L, m, a, cnt = cs[0]
        t0 = rep["t"] if rep else 300
        for k in (0.75, 1.0, 1.25):
            tests.append(dict(class_id=p["class_id"], state=p["state"], piece_cm2="", count="",
                              mass_g=round(m * 1000, 1), T0=T0, level=level, time_s=dial(k * t0, step)))
    return tests


def seen_geometry(cfg, p, parts):
    """시스템이 본 조각 면적(cm², foodcv part_cm2)으로 운용과 똑같이 질량·두께를 정한다: m = k_mass · Σ A_i^γ."""
    A = np.asarray(parts, float)
    m = p["k_mass"] * float((A ** p["gamma"]).sum()) / 1000
    return (m / len(A)) / (Food(cfg, p, N_CELLS).rho_mean * float(A.mean()) * 1e-4), m


def test_geometry(cfg, p, test):
    """실험 한 줄의 (두께, 질량).
    시스템 값 기준(권장): 면적 품목은 parts_cm2(foodcv가 낸 조각 면적, ;로 구분), 정량 품목은 mass_g를 비워 프로파일 질량.
    저울 기준: mass_g에 잰 무게, 면적 품목은 piece_cm2 × count도 적는다."""
    parts = str(test.get("parts_cm2") or "").strip()
    if p["uses_area"] and parts:
        return seen_geometry(cfg, p, [float(v) for v in parts.split(";") if v.strip()])
    mass = str(test.get("mass_g") or "").strip()
    if not p["uses_area"]:
        m = float(mass) if mass else p["mass_g"]
        return p["thickness_cm"] / 100, m / 1000
    if not mass:
        raise ValueError(f"{key(p)}: 면적 품목은 parts_cm2 또는 mass_g + piece_cm2 + count가 필요하다")
    return geometry(cfg, p, float(mass), float(test["piece_cm2"]), int(test["count"])), float(mass) / 1000


def predict_test(cfg, p, test, theta, n=N_CELLS, geom=None):
    """실험 한 번의 예측: 정해진 시간 가열 → stand → (심부, 표면, 수분 손실 g)."""
    L, m = geom or test_geometry(cfg, p, test)
    M = Model(cfg, p, L, m, theta, n)
    snaps, _, _ = M.heat(float(test["T0"]), int(test["level"]), int(test["time_s"]), edge=False)
    return M.report(M.stand(snaps[-1]))


def calibrate(cfg, p, tests, n=N_CELLS):
    """θ_P, θ_E를 최소제곱으로 맞춘다. 약한 사전분포: θ_P ~ 1 ± 0.5, log θ_E ~ 0 ± 1.5."""
    from scipy.optimize import least_squares
    me = cfg["measure"]
    geoms = [test_geometry(cfg, p, t) for t in tests]

    def resid(th):
        r = []
        for t, g in zip(tests, geoms):
            pr = predict_test(cfg, p, t, tuple(th), n, g)
            r += [(pr["core"] - float(t["core_c"])) / me["core_sigma_c"],
                  (pr["surf"] - float(t["surface_c"])) / me["surface_sigma_c"],
                  (pr["loss_g"] - float(t["loss_g"])) / me["mass_sigma_g"]]
        return r + [(th[0] - 1) / 0.5, math.log(th[1]) / 1.5]

    sol = least_squares(resid, [1.0, 1.0], bounds=([0.3, 0.1], [3.0, 10.0]), diff_step=0.03, max_nfev=40)
    res = np.array(sol.fun[:-2]).reshape(-1, 3)
    return tuple(float(v) for v in sol.x), res


def perturb(cfg, rng):
    """study용 가짜 현실: ★ 값을 범위 안에서 흔든다. (설정, 증발 배율)"""
    s = cfg["study"]
    u = lambda k: rng.uniform(*s[k])
    t = copy.deepcopy(cfg)
    t["oven"]["rated_w"] *= u("rated")
    t["oven"]["ice_absorb"] *= u("ice_absorb")
    t["evap"]["diff_m2_s"] *= u("diff")
    fd, fc = u("dp"), u("c")
    for mat in t["material"].values():
        mat["dp_thawed_cm"] *= fd
        mat["dp_frozen_cm"] *= fd
        mat["c_thawed"] *= fc
        mat["c_frozen"] *= fc
    return t, u("evap")


def study(cfg, names, trials, seed=1, n=16):
    """프로파일마다 가짜 현실 trials개. 실험 3회에 측정 잡음을 넣고 두 방식으로 보정한 뒤, 운용처럼
    시스템 값(치우친 면적, IR T0)으로 작은·중간·큰 크기의 시간을 예측해 참과 비교한다.
      저울 기준: 실험 입력 = 저울 무게, 조각 면적 참값
      시스템 값 기준: 실험 입력 = foodcv 면적(치우침 포함), 정량 품목은 프로파일 질량
    둘 다 T0는 IR(고정 치우침 + 잡음)."""
    rng = np.random.default_rng(seed)
    me, s = cfg["measure"], cfg["study"]
    T_rep = cfg["target"]["rep_T0"]
    names_ = ("보정 전", "저울 기준 3회", "시스템 값 기준 3회")
    for p in cfg["profile"]:
        if key(p) not in names:
            continue
        tests = plan_tests(cfg, p, n=n)
        level = tests[0]["level"]
        cs = cases(cfg, p)
        grid = [cs[0], cs[len(cs) // 2], cs[-1]] if p["uses_area"] else [cs[0]]
        T0 = T_rep[p["state"]]
        desc = ", ".join(f"{t['mass_g']:.0f}g {t['time_s']}s" for t in tests)
        print(f"\n=== study {key(p)}: 실험 {len(tests)}회 ({desc}), 출력 {level}%, 가짜 현실 {trials}개 ===", flush=True)
        stats = {name: dict(dT=[], dt=[], under=0, n=0, nopred=0) for name in names_}
        miss = 0
        cold = p["T_f"] - cfg["target"]["cold_margin_c"]
        for k in range(trials):
            truth, ev = perturb(cfg, rng)
            th_true = (1.0, ev)
            a_bias = rng.uniform(*s["area_bias"])          # foodcv 면적 / 참 면적 (§4.8)
            k_fac = rng.uniform(*(s["k_mass"] if p["uses_area"] else s["unit_mass"]))
            ir_off = rng.uniform(*s["ir_bias"])            # IR 고정 치우침
            ir = lambda T: T + ir_off + rng.normal(0, s["ir_noise"])

            def true_geom(a, cnt):                         # 참 음식: 질량 = k_mass·k_fac·A^γ (정량 품목은 표기 질량 × k_fac)
                if not p["uses_area"]:
                    return p["thickness_cm"] / 100, p["mass_g"] * k_fac / 1000
                m_piece = p["k_mass"] * k_fac * a ** p["gamma"] / 1000
                return m_piece / (Food(truth, p, N_CELLS).rho_mean * a * 1e-4), m_piece * cnt

            def seen_geom(a, cnt):                         # 시스템이 보는 음식
                if not p["uses_area"]:
                    return p["thickness_cm"] / 100, p["mass_g"] / 1000
                return seen_geometry(cfg, p, [a * a_bias] * cnt)

            meas_scale, meas_sys = [], []
            for t in tests:
                a, cnt = (t["piece_cm2"], t["count"]) if p["uses_area"] else (None, None)
                T0_true = t["T0"] + rng.normal(0, 1.0)
                gt = true_geom(a, cnt)
                pr = predict_test(truth, p, dict(t, T0=T0_true), th_true, n, gt)
                obs = dict(t, T0=ir(T0_true), core_c=pr["core"] + rng.normal(0, me["core_sigma_c"]),
                           surface_c=pr["surf"] + rng.normal(0, me["surface_sigma_c"]),
                           loss_g=pr["loss_g"] + rng.normal(0, me["mass_sigma_g"]))
                meas_scale.append(dict(obs, mass_g=gt[1] * 1000 + rng.normal(0, me["mass_sigma_g"]), parts_cm2=""))
                if p["uses_area"]:
                    meas_sys.append(dict(obs, mass_g="", parts_cm2=";".join(f"{a * a_bias:.2f}" for _ in range(cnt))))
                else:
                    meas_sys.append(dict(obs, mass_g=""))
            th_s, _ = calibrate(cfg, p, meas_scale, n)
            th_y, _ = calibrate(cfg, p, meas_sys, n)
            for c in grid:
                label, sA, L, m, a, cnt = c
                Lt, mt = true_geom(a, cnt)
                rt = find_time(Model(truth, p, Lt, mt, th_true, n), T0, p["T_f"], level)
                if rt is None:
                    miss += 1
                    continue
                Ls, ms = seen_geom(a, cnt)
                T0_seen = ir(T0)
                for name, th in zip(names_, ((1.0, 1.0), th_s, th_y)):
                    st = stats[name]
                    st["n"] += 1
                    r = find_time(Model(cfg, p, Ls, ms, th, n), T0_seen, p["T_f"], level)
                    if r is None:                       # 모델이 "못 데움"이라고 함 → 시스템은 돌리지 않는다
                        st["nopred"] += 1
                        continue
                    Mt = Model(truth, p, Lt, mt, th_true, n)
                    snaps, _, _ = Mt.heat(T0, level, r["t"], edge=False)
                    got = Mt.report(Mt.stand(snaps[-1]))
                    st["dT"].append(got["mean"] - rt["mean"])         # 참 시간에 돌렸을 때와의 차이
                    st["dt"].append(r["t"] - rt["t"])
                    st["under"] += got["mean"] < p["T_f"] - 3 or got["tmin"] < cold - 3
            print(f"  현실 {k + 1}: 면적 ×{a_bias:.3f}, 질량 ×{k_fac:.2f}, IR {ir_off:+.1f} °C | 저울 θ=({th_s[0]:.3f}, {th_s[1]:.2f})"
                  f"  시스템 θ=({th_y[0]:.3f}, {th_y[1]:.2f})", flush=True)
        if miss:
            print(f"  (가짜 현실에서 1800 s 안에 목표에 못 닿은 {miss}개 조건은 뺐다)")
        for name, st in stats.items():
            if not st["dt"]:
                continue
            dT, dt = np.abs(st["dT"]), np.abs(st["dt"])
            extra = f", 모델이 '못 데움'으로 거절 {st['nopred']}" if st["nopred"] else ""
            print(f"  {name:>14}: 시간 오차 중앙 {np.median(dt):4.0f} s, 최대 {dt.max():4.0f} s | "
                  f"최종 평균 온도 차 중앙 {np.median(dT):4.1f} °C, 최대 {dT.max():4.1f} °C | "
                  f"덜 데워짐 {st['under']}/{st['n']}{extra}", flush=True)


def write_template(cfg, path):
    rows = []
    for p in cfg["profile"]:
        rows += plan_tests(cfg, p)
    cols = ["class_id", "state", "piece_cm2", "count", "parts_cm2", "mass_g", "T0", "level", "time_s",
            "core_c", "surface_c", "loss_g"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if c in ("mass_g", "T0") else r.get(c, "")) for c in cols})
    return rows


def self_check(cfg):
    """증발을 끄면 에너지가 보존되고, 켜면 물이 보존되어야 한다."""
    c = copy.deepcopy(cfg)
    c["oven"]["h_top"] = 0.0
    p = dict(material="mixed", uses_area=False)
    M = Model(c, p, 0.03, 0.45, (1.0, 0.0))
    s0 = M.new(5.0)
    P = M.absorbed_w(s0)
    s = s0
    for _ in range(60 * M.per_s):
        s = M.step(s, P / M.area)
    got = float(((s["H"] - s0["H"]) * M.cell_m).sum()) * M.area
    want = P * 60
    ok1 = abs(got / want - 1) < 1e-9
    print(f"에너지 보존 (증발 끔): 흡수 {want / 1000:.3f} kJ, 음식 증가 {got / 1000:.3f} kJ")
    M = Model(cfg, dict(material="mixed", uses_area=False), 0.03, 0.45)
    s0 = M.new(5.0)
    snaps, _, _ = M.heat(5.0, 100, 200)
    s = M.stand(snaps[-1])
    w0, w1 = float((s0["wat"] * M.cell_m).sum()), float((s["wat"] * M.cell_m).sum()) + s["loss"]
    ok2 = abs(w1 / w0 - 1) < 1e-9
    print(f"물 보존 (증발 켬, 200 s): 처음 {w0:.6f}, 남은 물 + 날아간 물 {w1:.6f} kg/m², 손실 {M.report(s)['loss_pct']:.2f}%")
    return ok1 and ok2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "plan", "calibrate", "study", "check"])
    ap.add_argument("tests", nargs="?", help="calibrate: 실험 결과 CSV")
    ap.add_argument("--cfg", default=os.path.join(HERE, "foods.toml"))
    ap.add_argument("--watt", type=float, help="정격 출력 덮어쓰기 (W)")
    ap.add_argument("--only", help="class_id 하나만")
    ap.add_argument("--trials", type=int)
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")      # cp949 콘솔에서 못 찍는 글자는 ?로
    with open(args.cfg, "rb") as f:
        cfg = tomllib.load(f)
    if args.watt:
        cfg["oven"]["rated_w"] = args.watt
    profiles = [p for p in cfg["profile"] if not args.only or p["class_id"] == args.only]

    if args.cmd == "check":
        return 0 if self_check(cfg) else 1
    if args.cmd == "plan":
        path = os.path.join(HERE, "tests_template.csv")
        rows = write_template(dict(cfg, profile=profiles), path)
        print("프로파일마다 3회. 시스템을 운용과 똑같이 돌려 나온 값을 입력으로 적는다 (치우침이 보정값에 흡수된다):")
        print("  parts_cm2 = foodcv measure_area의 part_cm2 (;로 구분, 면적 품목), T0 = 시스템 IR 값, mass_g는 비워 둔다.")
        print("가열 → 문 닫은 채 stand_s 기다림 → 심부(탐침, 가장 두꺼운 곳 한가운데)·표면(IR)·무게 감소를 잰다.")
        print("loss_g = 가열 전 − 후 무게(저울). 아래 무게는 크기를 고르는 기준일 뿐이다.\n")
        for r in rows:
            size = f"{r['piece_cm2']} cm² × {r['count']}" if r["piece_cm2"] != "" else ""
            print(f"  {r['class_id']}/{r['state']:8} {size:>14} 약 {r['mass_g']:5.0f} g, T0 {r['T0']:>4} °C, "
                  f"출력 {r['level']}%, {mmss(r['time_s'])}")
        print(f"\n→ {path}")
        return 0
    if args.cmd == "calibrate":
        with open(args.tests, encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r.get("core_c")]
        out = []
        for p in profiles:
            mine = [r for r in rows if r["class_id"] == p["class_id"] and r["state"] == p["state"]]
            if not mine:
                continue
            th, res = calibrate(cfg, p, mine)
            out.append((key(p), th, len(mine)))
            print(f"{key(p)}: θ_P = {th[0]:.3f}, θ_E = {th[1]:.3f} ({len(mine)}회)")
            for r, (ec, es, el) in zip(mine, res):
                print(f"   {r['time_s']:>4}s: 심부 {ec * cfg['measure']['core_sigma_c']:+5.1f} °C, "
                      f"표면 {es * cfg['measure']['surface_sigma_c']:+5.1f} °C, 무게 {el * cfg['measure']['mass_sigma_g']:+5.1f} g (예측 − 실측)")
        path = os.path.join(HERE, "calibration.toml")
        old = load_theta(path)
        old.update({k: th for k, th, _ in out})
        with open(path, "w", encoding="utf-8") as f:
            f.write("# heatsim.py calibrate가 쓴다. 실험 결과로 맞춘 출력·증발 배율\n")
            for k, (a, b) in old.items():
                f.write(f'\n["{k}"]\ntheta_P = {a:.4f}\ntheta_E = {b:.4f}\n')
        print(f"→ {path}")
        return 0
    if args.cmd == "study":
        names = [key(p) for p in profiles] if args.only else cfg["study"]["profiles"]
        study(cfg, names, args.trials or cfg["study"]["trials"])
        return 0

    thetas = load_theta()
    results = [run_profile(p, cfg, thetas.get(key(p), (1.0, 1.0))) for p in profiles]
    step = cfg["oven"]["dial_step_s"]
    print(f"\n=== 요약 ({cfg['oven']['rated_w']:.0f} W, 대표 크기·대표 T0, 다이얼 {step} s 단위) ===")
    for r in results:
        rep = r["rep"]
        if rep is None:
            print(f"{r['name']:>22}: 목표에 못 닿음")
            continue
        print(f"{r['name']:>22}: 출력 {r['level']:3d}% {mmss(dial(rep['t'], step)):>5}  수분 −{rep['loss_pct']:.1f}%  "
              f"모서리 {rep['peak']:.0f} °C  {'OK' if not rep['bad'] else '× ' + ','.join(rep['bad'])}"
              f"  (센서 ±{cfg['target']['sensor_err_c']:g} °C → ±{abs(r.get('err_dt', 0)):.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
