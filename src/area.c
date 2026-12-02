/* area.c — 접시 지름으로 정한 스케일로 음식 면적을 cm² 단위로 측정 (§4)
 *
 * reference/area.c에서 이식했다. API 4(2026-12-01)에서 빨간 기준 원을 뺐다.
 * 스케일은 자로 잰 접시 지름과 보정 때 센 접시 픽셀 수에서 나온다(§4.2-5).
 * 카메라 이동은 접시 가장자리 양쪽 띠와 가장자리 고리의 접시 픽셀 수로 잡는다(§4.3-2, §4.3-3).
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "internal.h"

#define FCV_PI 3.14159265358979323846
#define BETA_BINS 512               /* §4.3-1 히스토그램: β ∈ [0, 2) */
#define MIN_PLATE_PX 1000           /* §4.2-1, §4.3-1 */
#define BOX_RAD 15                  /* §4.2-2 조명 지도 상자 반지름 */
#define BAND_W 1.5f                 /* 테두리 띠 폭 (px) */

/* zone 비트: 안쪽 띠(ROI 테두리), 가장자리 고리, 바깥 띠 */
enum { Z_IN = 1, Z_RING = 2, Z_OUT = 4 };

typedef struct { double n, sx, sy, sxx, syy, sxy; int edge; } stat_t;

/* ---------------- 전역 상태: area_init에서만 할당 ---------------- */
static area_params P;
static int W, H, ready = 0, calibrated = 0;
static float *Sbg;                  /* S_bg(x,y) */
static double *I1, *I2;             /* 보정용 적분 영상 */
static float cbar_r, cbar_g;        /* c̄ */
static double scale_s, Rcal;        /* §4.2-5 s, R_cal */
static int Nring_cal;
static uint8_t *m1, *m2, *roi, *zone;
static int32_t *lab, *par, *cid;
static stat_t *st;

static void free_all(void) {
    free(Sbg); free(I1); free(I2); free(m1); free(m2); free(roi); free(zone);
    free(lab); free(par); free(cid); free(st);
    Sbg = 0; I1 = I2 = 0; m1 = m2 = roi = zone = 0; lab = par = cid = 0; st = 0;
    ready = calibrated = 0;
}

void area_free(void) { free_all(); }

int area_init(const area_params *p, int w, int h) {
    if (!p || w <= 0 || h <= 0 || p->plate_cm2 <= 0 || p->r <= BAND_W || p->plate_margin < BAND_W
        || p->plate_tol <= 0) return FCV_E_ARG;
    /* 바깥 띠까지 영상 안에 있어야 접시 픽셀을 빠짐없이 센다 (§4.2-5) */
    float rmax = p->r + 2 * p->plate_margin + BAND_W;
    if (p->cx - rmax < 0 || p->cx + rmax > w || p->cy - rmax < 0 || p->cy + rmax > h) return FCV_E_ARG;
    free_all();
    P = *p; W = w; H = h;
    size_t n = (size_t)w * h, nl = n / 2 + 2;
    Sbg = FCV_MALLOC(n * sizeof *Sbg);
    I1 = FCV_MALLOC((size_t)(w + 1) * (h + 1) * sizeof *I1);
    I2 = FCV_MALLOC((size_t)(w + 1) * (h + 1) * sizeof *I2);
    m1 = FCV_MALLOC(n); m2 = FCV_MALLOC(n); roi = FCV_MALLOC(n); zone = FCV_MALLOC(n);
    lab = FCV_MALLOC(n * sizeof *lab); par = FCV_MALLOC(nl * sizeof *par); cid = FCV_MALLOC(nl * sizeof *cid);
    st = FCV_MALLOC(nl * sizeof *st);
    if (!Sbg || !I1 || !I2 || !m1 || !m2 || !roi || !zone || !lab || !par || !cid || !st) {
        free_all(); return FCV_E_NOMEM;
    }
    float r_in = P.r - BAND_W, r_ring = P.r + 2 * P.plate_margin, r_out = r_ring + BAND_W;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float dx = x + 0.5f - P.cx, dy = y + 0.5f - P.cy, d2 = dx * dx + dy * dy;
        int i = y * w + x;
        roi[i] = d2 <= P.r * P.r;
        zone[i] = (uint8_t)((roi[i] && d2 > r_in * r_in ? Z_IN : 0)                       /* §4.2-3 안쪽 띠 */
                          | (d2 > P.r * P.r && d2 <= r_ring * r_ring ? Z_RING : 0)         /* §4.2-5 고리 */
                          | (d2 > r_ring * r_ring && d2 <= r_out * r_out ? Z_OUT : 0));    /* §4.2-3 바깥 띠 */
    }
    ready = 1;
    return FCV_OK;
}

static inline void rgb(const uint8_t *img, int stride, int fmt, int x, int y, int *R, int *G, int *B) {
    const uint8_t *q = img + (size_t)y * stride + 3 * x;
    if (fmt == FCV_PIX_BGR24) { *B = q[0]; *G = q[1]; *R = q[2]; } else { *R = q[0]; *G = q[1]; *B = q[2]; }
}

/* 8-연결 레이블링 (union-find 2패스). lab[i] = 1..n, st[1..n] = 모멘트 */
static int findr(int a) { while (par[a] != a) { par[a] = par[par[a]]; a = par[a]; } return a; }
static void unite(int a, int b) { a = findr(a); b = findr(b); if (a != b) { if (a < b) par[b] = a; else par[a] = b; } }

static int label(const uint8_t *m) {
    int next = 1;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x; lab[i] = 0;
        if (!m[i]) continue;
        int l = 0;
        int nb[4] = { x > 0 && m[i - 1] ? lab[i - 1] : 0,
                      y > 0 && x > 0 && m[i - W - 1] ? lab[i - W - 1] : 0,
                      y > 0 && m[i - W] ? lab[i - W] : 0,
                      y > 0 && x < W - 1 && m[i - W + 1] ? lab[i - W + 1] : 0 };
        for (int k = 0; k < 4; k++) if (nb[k]) { if (!l) l = nb[k]; else unite(l, nb[k]); }
        if (!l) { par[next] = next; l = next++; }
        lab[i] = l;
    }
    int n = 0;
    for (int a = 1; a < next; a++) cid[a] = 0;
    for (int a = 1; a < next; a++) { int r = findr(a); if (!cid[r]) cid[r] = ++n; cid[a] = cid[r]; }
    memset(st, 0, (size_t)(n + 1) * sizeof *st);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x; if (!lab[i]) continue;
        int c = lab[i] = cid[lab[i]];
        double fx = x + 0.5, fy = y + 0.5;
        st[c].n += 1; st[c].sx += fx; st[c].sy += fy;
        st[c].sxx += fx * fx; st[c].syy += fy * fy; st[c].sxy += fx * fy;
        if (zone[i] & Z_IN) st[c].edge = 1;
    }
    return n;
}

/* §4.3-8  F = N / (4π √det Σ),  Σ_xx += 1/12, Σ_yy += 1/12 */
static double fill_ratio(const stat_t *s) {
    double n = s->n, mx = s->sx / n, my = s->sy / n;
    double vxx = s->sxx / n - mx * mx + 1.0 / 12, vyy = s->syy / n - my * my + 1.0 / 12;
    double vxy = s->sxy / n - mx * my, det = vxx * vyy - vxy * vxy;
    return det > 0 ? n / (4 * FCV_PI * sqrt(det)) : 0;
}

/* ‖c − c̄‖ < τ_c */
static inline int plate_chroma(int R, int G, int B) {
    float S = (float)(R + G + B);
    if (S < 1) return 0;
    float dr = R / S - cbar_r, dg = G / S - cbar_g;
    return dr * dr + dg * dg < P.chroma_tol * P.chroma_tol;
}

/* §4.3-4  ‖c − c̄‖ < τ_c  ∧  β_lo ≤ S/S_bg ≤ β_hi  → 접시 */
static inline int is_plate(int R, int G, int B, int i) {
    float beta = (float)(R + G + B) / Sbg[i];
    return plate_chroma(R, G, B) && beta >= P.shade_lo && beta <= P.shade_hi;
}

static int fmt_ok(int fmt) { return fmt == FCV_PIX_BGR24 || fmt == FCV_PIX_RGB24; }

/* §4.2-3, §4.3-2 안쪽 띠는 접시, 바깥 띠는 접시 아님(§4.3-4 판정). 틀린 픽셀 비율이 둘 다 edge_tol 이하인가.
 * 색도만 보면 흰 접시와 회색 배경을 못 가른다(둘 다 무채색). β를 같이 봐야 한다 */
static int bands_ok(const uint8_t *img, int stride, int fmt, int which) {
    int off_in = 0, n_in = 0, on_out = 0, n_out = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, R, G, B;
        if (!(zone[i] & which)) continue;
        rgb(img, stride, fmt, x, y, &R, &G, &B);
        int pc = is_plate(R, G, B, i);
        if (zone[i] & Z_IN) { n_in++; off_in += !pc; } else { n_out++; on_out += pc; }
    }
    return off_in <= P.edge_tol * n_in && on_out <= P.edge_tol * n_out;
}

/* §4.2-5 가장자리 고리(r < d ≤ r + 2·margin)에서 §4.3-4 접시 판정을 통과한 픽셀 수 */
static int ring_count(const uint8_t *img, int stride, int fmt) {
    int n = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, R, G, B;
        if (!(zone[i] & Z_RING)) continue;
        rgb(img, stride, fmt, x, y, &R, &G, &B);
        n += is_plate(R, G, B, i);
    }
    return n;
}

/* §4.2 빈 접시로 보정: c̄, S_bg, s, R_cal, N_ring 저장 */
int area_calibrate(const uint8_t *img, int w, int h, int stride, int fmt) {
    if (!ready) return FCV_E_STATE;
    if (!img || w != W || h != H || stride < 3 * w || !fmt_ok(fmt)) return FCV_E_ARG;
    calibrated = 0;

    /* §4.2-1 접시 평균 색도 c̄ (ROI 전체)와 밝기 지도용 적분 영상 */
    double sr = 0, sg = 0, cnt = 0;
    memset(I1, 0, (size_t)(W + 1) * (H + 1) * sizeof *I1);
    memset(I2, 0, (size_t)(W + 1) * (H + 1) * sizeof *I2);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, R, G, B; rgb(img, stride, fmt, x, y, &R, &G, &B);
        double S = R + G + B, wgt = (roi[i] && S > 0) ? 1 : 0;
        if (wgt) { sr += R / S; sg += G / S; cnt += 1; }
        size_t j = (size_t)(y + 1) * (W + 1) + (x + 1);
        I1[j] = I1[j - 1] + I1[j - (W + 1)] - I1[j - (W + 1) - 1] + wgt * S;
        I2[j] = I2[j - 1] + I2[j - (W + 1)] - I2[j - (W + 1) - 1] + wgt;
    }
    if (cnt < MIN_PLATE_PX) return FCV_E_ARG;
    cbar_r = (float)(sr / cnt); cbar_g = (float)(sg / cnt);

    /* §4.2-2 가중 상자 평균 S_bg, 상자 반지름 BOX_RAD */
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int x0 = x - BOX_RAD < 0 ? 0 : x - BOX_RAD, x1 = x + BOX_RAD + 1 > W ? W : x + BOX_RAD + 1;
        int y0 = y - BOX_RAD < 0 ? 0 : y - BOX_RAD, y1 = y + BOX_RAD + 1 > H ? H : y + BOX_RAD + 1;
#define BOX(I) (I[(size_t)y1*(W+1)+x1] - I[(size_t)y0*(W+1)+x1] - I[(size_t)y1*(W+1)+x0] + I[(size_t)y0*(W+1)+x0])
        double sw = BOX(I2);
        Sbg[y * W + x] = sw > 0 ? (float)(BOX(I1) / sw) : 1.0f;
#undef BOX
    }

    /* §4.2-3 접시 가장자리가 ROI 테두리와 바깥 띠 사이에 있는가 (calib_tool 기록과 같은 자리).
     * 바깥 띠를 먼저 본다: 음식이 있으면 c̄가 틀어져 안쪽 띠가 먼저 실패하므로, 안쪽 띠는 빈 접시 확인 뒤에 본다 */
    if (!bands_ok(img, stride, fmt, Z_OUT)) return AREA_PLATE_MOVED;

    /* §4.2-4 빈 접시 확인: ROI에서 접시 판정에 실패한 비율 */
    double outside = 0, total = 0, Nroi = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, R, G, B;
        if (!roi[i]) continue;
        rgb(img, stride, fmt, x, y, &R, &G, &B);
        total += 1; outside += !is_plate(R, G, B, i);
        Nroi += is_plate(R, G, B, i);
    }
    if (outside > P.empty_tol * total) return AREA_NOT_EMPTY;
    if (!bands_ok(img, stride, fmt, Z_IN)) return AREA_PLATE_MOVED;

    /* §4.2-5  N_plate = N_ROI + N_ring,  s = A_plate / N_plate,  R_cal = √(N_plate/π) */
    Nring_cal = ring_count(img, stride, fmt);
    double Nplate = Nroi + Nring_cal;
    scale_s = P.plate_cm2 / Nplate;
    Rcal = sqrt(Nplate / FCV_PI);
    calibrated = 1;
    return AREA_OK;
}

static void morph(uint8_t *src, uint8_t *tmp, int dilate) {   /* §4.3-5 3×3 침식(0)/팽창(1), ROI 안에서만 */
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, v = dilate ? 0 : 1;
        if (!roi[i]) { tmp[i] = 0; continue; }
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            int xx = x + dx, yy = y + dy;
            int s = (xx >= 0 && xx < W && yy >= 0 && yy < H) ? src[yy * W + xx] : 0;
            if (dilate) v |= s; else v &= s;
        }
        tmp[i] = (uint8_t)v;
    }
    memcpy(src, tmp, (size_t)W * H);
}

/* §4.3-1 ROI에서 접시 색 픽셀의 β 중앙값이 범위 안인가 */
static int light_ok(const uint8_t *img, int stride, int fmt) {
    int hist[BETA_BINS] = {0}, cnt = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, R, G, B;
        if (!roi[i]) continue;
        rgb(img, stride, fmt, x, y, &R, &G, &B);
        if (!plate_chroma(R, G, B)) continue;
        int b = (int)((float)(R + G + B) / Sbg[i] * (BETA_BINS / 2));
        hist[b >= BETA_BINS ? BETA_BINS - 1 : b]++;
        cnt++;
    }
    if (cnt < MIN_PLATE_PX) return 0;
    int acc = 0, b = 0;
    while (b < BETA_BINS - 1 && (acc += hist[b]) * 2 < cnt) b++;
    float median = (b + 0.5f) / (BETA_BINS / 2);
    return median >= P.light_lo && median <= P.light_hi;
}

int area_measure(const uint8_t *img, int w, int h, int stride, int fmt, area_result *out) {
    if (!calibrated) return FCV_E_STATE;
    if (!img || !out || w != W || h != H || stride < 3 * w || !fmt_ok(fmt)) return FCV_E_ARG;
    memset(out, 0, sizeof *out);
    out->scale = (float)scale_s;

    /* §4.3-3  ΔR = (N_ring − N_ring,cal) / (2π R_cal) */
    double dR = (ring_count(img, stride, fmt) - Nring_cal) / (2 * FCV_PI * Rcal);
    out->plate_r = (float)(Rcal + dR);

    /* §4.3-1, §4.3-2, §4.3-3 이 검사들이 없으면 틀린 면적이 AREA_OK로 나간다 */
    if (!light_ok(img, stride, fmt)) { out->status = AREA_LIGHT_CHANGED; return FCV_OK; }
    if (!bands_ok(img, stride, fmt, Z_IN | Z_OUT)) { out->status = AREA_PLATE_MOVED; return FCV_OK; }
    if (fabs(dR) > P.plate_tol * Rcal) { out->status = AREA_PLATE_MOVED; return FCV_OK; }

    /* §4.3-4 음식 마스크 */
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, R, G, B;
        if (!roi[i]) { m1[i] = 0; continue; }
        rgb(img, stride, fmt, x, y, &R, &G, &B);
        m1[i] = !is_plate(R, G, B, i);
    }
    morph(m1, m2, 0); morph(m1, m2, 1);   /* §4.3-5 열림 */
    morph(m1, m2, 1); morph(m1, m2, 0);   /* §4.3-5 닫힘 */

    /* §4.3-6  A_i = s · N_i,  s = A_plate / N_plate. 내림차순 앞 16개를 삽입으로 유지한다 */
    int n = label(m1);
    int kept = 0;
    for (int c = 1; c <= n; c++) {
        if (st[c].n < P.min_part_px) continue;
        float a = (float)(st[c].n * scale_s), f = (float)fill_ratio(&st[c]);
        out->food_cm2 += a;
        out->touches_edge += st[c].edge;
        int k = kept < AREA_MAX_PARTS ? kept : AREA_MAX_PARTS - 1;
        if (kept >= AREA_MAX_PARTS && a <= out->part_cm2[k]) { kept++; continue; }
        while (k > 0 && out->part_cm2[k - 1] < a) {
            out->part_cm2[k] = out->part_cm2[k - 1];
            out->part_fill[k] = out->part_fill[k - 1];
            k--;
        }
        out->part_cm2[k] = a; out->part_fill[k] = f;
        kept++;
    }
    out->n_parts = kept;

    /* §4.3-7 경계 길이: 남긴 조각의 픽셀과 다른 레이블 이웃 사이의 변 수 × π/4 */
    long cracks = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int c = lab[y * W + x]; if (!c || st[c].n < P.min_part_px) continue;
        cracks += (x == 0 || lab[y * W + x - 1] != c) + (x == W - 1 || lab[y * W + x + 1] != c)
                + (y == 0 || lab[(y - 1) * W + x] != c) + (y == H - 1 || lab[(y + 1) * W + x] != c);
    }
    out->perim_px = (float)(cracks * FCV_PI / 4);
    out->status = kept == 0 ? AREA_EMPTY : AREA_OK;
    return FCV_OK;
}

/* 디버그: 마지막 레이블을 8비트로 내보낸다 (0 = 배경) */
int area_debug_labels(uint8_t *mask) {
    if (!ready) return FCV_E_STATE;
    if (!mask) return FCV_E_ARG;
    for (int i = 0; i < W * H; i++) mask[i] = (uint8_t)(lab[i] > 255 ? 255 : lab[i]);
    return FCV_OK;
}
