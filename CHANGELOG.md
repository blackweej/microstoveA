# CHANGELOG

## API 4 (2026-12-01)

빨간 기준 원을 뺐다. 스케일은 자로 잰 접시 지름에서 나온다. C파트가 영향을 받는다. 근거 수치는 `A_PART_SPEC.md` §4.10.

### 공개 헤더

- `FCV_API_VERSION` 3 → 4.
- `area_params`: `ref_cm2` → `plate_cm2`(접시 실제 면적). `plate_margin`, `plate_tol` 추가.
  `red_k`, `red_min`, `fill_tol`, `count_tol`, `ref_dilate` 삭제. 필드 순서가 바뀌었다.
- `area_result`: `ref_px`(int), `ref_fill` → `plate_r`(float, 이 영상에서 잰 접시 반지름 px). 뒤 필드의 오프셋이 바뀐다.
- `AREA_REF_MISSING`·`AREA_REF_CHANGED`·`AREA_REF_MERGED`(1–3)는 번호만 남고 더 나오지 않는다.

### 동작

- `area_calibrate`: 스케일 `s = A_plate / N_plate`(빈 접시의 접시 색 픽셀 수). 접시가 `area.cfg` 자리에 없으면
  `AREA_REF_MISSING` 대신 `AREA_PLATE_MOVED`.
- `area_measure`: 판정 순서가 조명 → 테두리 띠(안·밖) → 접시 반지름 변화(카메라 높이). 셋 다 `AREA_LIGHT_CHANGED`/`AREA_PLATE_MOVED`.
- 빨간 음식도 그냥 음식으로 센다. 기준 원 주변 제외 영역이 없어져 ROI 전체를 센다.
- 합성 영상 평균 치우침이 약 0.5%p 늘었다(스케일 +0.46%, §4.10). 시간 계수는 다시 학습한다.

### 파일 형식

- `area.cfg`: `ref_diameter_cm` → `plate_diameter_cm`(필수). `plate_margin_px`, `plate_tol` 추가. `red_k`, `red_min`, `fill_tol`, `count_tol`, `ref_dilate` 삭제.

### Python 래퍼·도구

- `AreaResult.ref_px`, `ref_fill` → `plate_r`.
- `calib_tool.py`는 `area.cfg`의 `plate_margin_px`를 읽어 `plate_r`을 쓴다.
- 버그 수정: 모델·레이아웃 경로를 Windows에서 ANSI 코드 페이지로 넘긴다(`c_path`). 전에는 UTF-8이라 한글이 든 경로에서 `FCV_E_FILE`이 났다.
- `sim_area.render()`: 기준 원 관련 인자(`D_cm`, `ref_ang`, `occl`, `food_touch_ref`, `touch_scale`, `food_gap_cm`) 삭제, `cam_zoom` 추가.

### C파트 요청

- 새 `foodcv.dll`·`tools/foodcv.py`·`config/area.cfg`를 같이 바꾼다(래퍼가 API 4를 확인한다).
- `AREA_REF_*` 안내 문구를 `AREA_PLATE_MOVED`(보정·측정) 안내로 바꾼다(§4.4).
- 학습 사진과 시간 계수 a′, b는 기준 원 없는 접시에서 다시 잰다.

## API 3 (2026-11-04)

C파트가 영향을 받는 변경이다. 근거 수치는 `A_PART_SPEC.md` §4.9.

### 공개 헤더

- `FCV_API_VERSION` 2 → 3.
- `area_*` status 추가: `AREA_LIGHT_CHANGED = 5`, `AREA_PLATE_MOVED = 6`, `AREA_NOT_EMPTY = 7`(보정 전용).
- `area_params` 뒤에 필드 추가: `light_lo`, `light_hi`, `edge_tol`, `empty_tol`.
- `area_result`에 `part_fill[AREA_MAX_PARTS]` 추가. `part_cm2` 바로 뒤에 들어가므로 뒤 필드의 오프셋이 바뀐다.
- `seg_grid_index(int seconds)` → `seg_grid_index(int seconds, int *index)`. 기존 "없음 = -1"이 `FCV_E_FILE`과 같았다.

### 동작

- 보정 후 빨강 판정에 `R ≥ red_k·G`를 추가했다. 파란 접시에서 가림을 못 잡던 문제를 고친다.
- 후보 없음에서 가장 큰 빨간 성분이 2.5·N_cal을 넘으면 `AREA_REF_MISSING` 대신 `AREA_REF_MERGED`를 낸다.
- `area_measure`에 조명 검사(§4.3-5a)와 접시 이동 검사(§4.3-5b)를 추가했다.
- `area_calibrate`가 빈 접시인지 확인한다(§4.2-8).
- 자리가 무효면 `seg_read`의 `seconds`는 -1이고, `seg_vote`는 이 결과를 집계에서 뺀다.

### 파일 형식

- `model.fcv` 버전 1 → 2. 해시 범위를 파일 앞부분 전체로 넓혔다.
- `config/display.quad` 추가, `display.layout`에 `fuse` 줄 추가, `area.cfg`에 키 4개 추가.

### Python 래퍼

- `FoodCV.__init__`에 `display_quad` 인자 추가.
- `read_display`는 `5 × fuse`장을 받고, STABLE이 아니면 seconds로 -1을 돌려준다.
- `grid_index`는 격자 밖이면 예외 없이 -1을 돌려준다.

### C파트 요청

- 새 status 세 개의 UI 안내를 넣는다(§4.4).
- 면적이 프로파일 `area_range_cm2` 밖이면 시간 계산을 막는다.
- 치킨 조각 합침 처리 방침을 A파트와 정한다(§10).
