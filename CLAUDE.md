# AtlasCopcoSim — GA VSD 컴프레서 시뮬레이터 + 예지보전 파이프라인

프로젝트 폴더 이름: `AtlasCopcoSim`

## 프로젝트 목표
아트라스콥코 GA VSD(오일 주입식 스크류, 가변속) 컴프레서를 PC에서 흉내 내는 시뮬레이터를 만들고,
Modbus TCP로 연결된 예지보전(PdM) 시스템을 개발·검증한다.
최종적으로는 시뮬레이터 자리에 실물 GA(Elektronikon 컨트롤러, SMART2NET+ 경유)를 연결해도
예지보전 쪽 코드를 수정 없이 재사용하는 것이 목표다.

## 지금까지 결정된 사항
- MATLAB/Simulink 라이선스 없음 → Python으로 직접 설계한다.
- 범용 오픈소스(TESPy, DWSIM, PDSim, Modelica)는 이 목적에 맞지 않아 쓰지 않는다.
- 대상 기종: GA VSD 오일 주입식 스크류 (아트라스콥코 주력 제품군). 시뮬레이터는 공개 자료가 가장 많은 **GA 75 VSD+**(공랭식, 7 bar)를 기준으로 한다.
- 시뮬레이터와 예지보전 시스템은 **Modbus TCP 하나로만** 연결한다. 그 외 공유 메모리·파일·직접 import 금지.
  - 유일한 예외: 학습 데이터 일괄 생성기(`datagen/`). 속도를 위해 Modbus 없이 시뮬레이터를 돌려 수집기와 같은 형식의 DB를 직접 쓴다.
    저장값은 수집기와 같은 변환 함수(`pdm.collector.to_record`)로 만들고, Modbus 경로와 값이 같은지 `tests/test_datagen.py`로 확인한다.
    수집기에 변환을 더할 때는 반드시 `to_record`에 넣는다. `simulator/`와 `pdm/`은 서로 import하지 않으며, 실시간 실행과 실물 연결은 Modbus만 쓴다.
- 정확한 열역학 해석이 아니라 "정상 운전의 모양"(신호 간 상관관계, 시간 응답, 잡음, 열화 추세)이 그럴듯하면 된다.
- 아트라스콥코 공식 PC 시뮬레이터는 공개되어 있지 않다.
- 현실적인 범위 (2026-12-18): 아트라스콥코의 도움(취급설명서 원본, 실물 레지스터 맵, SMART2SCADA 설치, 실물 데이터) 없이 할 수 있는 것은 **7단계(모델 비교)까지**이며, 이것이 시뮬레이터 프로젝트의 사실상 마지막 단계다.
  3단계의 남은 보정(아트라스콥코 자료가 필요한 값)과 8단계(실물 연결)는 미래 작업으로 둔다. 아트라스콥코 협조나 실물 접근이 생기면 다시 연다.

## 아키텍처
```
[시뮬레이터 PC — 가짜 GA VSD]
  운전 시나리오 (공장 공기 수요 프로필, 주위 온도)  ─┐
  고장 주입기 (열화 시나리오, 정답 라벨 로그)       ─┼─> 물리 모델 (컴프레서 본체 + VSD 제어 로직)
                                                  └─> Modbus TCP 서버 (레지스터 맵, = 실물의 SMART2NET+ 게이트웨이)
                                                            │  Modbus TCP
[예지보전 시스템]                                           ▼
  수집기 (Modbus 클라이언트, 1초 폴링) → 저장소 → 이상탐지/RUL 모델 → 대시보드·알람
```
- 컴프레서 역할 = 물리 모델 + Modbus TCP 서버.
- 운전 시나리오 = 공장 환경, 고장 주입기 = 시간과 마모.
- 예지보전 시스템(수집기, 저장소, 대시보드)은 실물에서 공장 안의 PC 한 대에 설치한다고 가정한다.

### 실물 연결 방법
`GA 75 VSD+ (Elektronikon) → SMART2NET+ → 공장 내부망(이더넷, Modbus TCP) → 공장 PC`
- 게이트웨이 SMART2NET+에 SMART2SCADA 라이선스를 더해 쓴다. Elektronikon이 PC와 직접 Modbus TCP로 통신하는 것이 아니다. 시뮬레이터는 둘을 하나로 합쳐 흉내 낸다.
- 리시버 탱크와 공장은 공기 배관으로만 이어지며 통신하지 않는다.
- 설치 후 매핑 문서와 CSV를 받는다. 항목마다 단위·데이터 형식·배율을 바꿀 수 있고, 없는 신호는 4-20 mA 센서 입력(옵션)으로 보완할 수 있다.
- 미확인: 보유 Elektronikon 모델의 지원 여부, 전력·토출량·진동 제공 여부, 원격 운전 ON/OFF 가능 여부.
- 출처: SMART2SCADA 데이터시트 2935 0222 20 (2021-11)

## 진행 상황
현재 목표는 7단계 완료다. 3단계의 "(미래 작업)" 항목과 8단계는 아트라스콥코 협조나 실물 접근이 생길 때 한다 (위 "현실적인 범위").
- [x] 1단계: 정상 운전 골격 (시뮬레이터, 수집기, 저장, 대시보드, ON/OFF 제어)
- [x] 2단계: 고장 주입
  - [x] 고장 주입기와 정답 라벨 로그 (`--faults`, `config/faults.yaml`, `data/labels/`)
  - [x] 대시보드 고장 시험 화면 (고장별 ON/OFF, 알람 리셋). 시뮬레이터 전용 Modbus 장치 100 사용, 고장 상태는 DB에 저장하지 않는다
  - [x] 통합 실행기 (`launcher.py`)
- [ ] 3단계: 기종 데이터 보정 (GA 75 VSD+). 값과 출처는 `config/ga_vsd.yaml`
  - [x] 토출량 범위, 전력 곡선, 압력 영향 (CAGI 성능표와 5% 이내, `tests/test_simulator.py`로 확인)
  - [x] 제어·보호 설정 (설정 압력, 정지·재기동 압력, 온도 경고 110 °C·정지 120 °C)
  - [ ] (미래 작업) 정상 운전 온도, 오일 압력, 진동, 정비 주기 (취급설명서 원본이나 실측 자료 필요)
  - [ ] (미래 작업) 실물 Elektronikon의 경고·정지 목록 확인과 반영 (필터 차압, 정비 주기 타이머, 모터 과부하 등). 지금 시뮬레이터 컨트롤러는 엘리먼트 출구 온도 경고·정지만 있어, 기준선 `controller`는 시뮬레이터 기준의 바닥선이다
  - 위 두 항목은 아트라스콥코 자료를 구하기 어렵다. 그래서 목표를 "정확한 값"에서 "값이 틀려도 실물에서 동작함을 미리 증명"으로 바꾼다 (2026-12-17 검토). 이상탐지·RUL은 절대값을 외우지 않게 되어 있고(정상 거동 모델, 기계별 0점 보정), 실물에서는 어차피 8단계에서 실물 정상 데이터로 다시 맞춘다
  - [ ] (미래 작업) 현장 보유 기계에서 직접 읽기. 아트라스콥코를 거치지 않는다
    - Elektronikon 화면: 측정값 메뉴(엘리먼트 출구 온도 등 현재값), 설정 메뉴(경고·정지 기준값과 지연, 정비 계획 타이머·주기). 화면 사진으로 정상 온도·경고 목록·정비 주기를 한 번에 확인할 수 있을 가능성이 크다
    - 현장 정비 기록(정비 업체 보고서, 교체 이력): 실제 정비 주기와 고장 이력
    - 며칠간 하루 몇 번 화면 값을 손으로 적어도 정상 온도 범위를 확인할 수 있다. 확인한 값은 `config/ga_vsd.yaml`에 [현장] 출처로 적는다
  - [ ] (미래 작업) 공개 자료·표준으로 범위 잡기: 진동은 ISO 20816-3(구 10816-3) 구역 경계, 정상 온도는 응축 방지를 위한 토출 온도 범위, 정비 주기는 브로슈어·오일 데이터시트. 값 하나가 아니라 범위로 두고 `variation.yaml`에서 랜덤화한다(v2). 원문을 확인한 뒤 `[자료]`로 적는다
  - [ ] (미래 작업) 보호 항목을 설정 표로 일반화 (`config/protection.yaml` 같은 형식: 신호, 경고/정지, 기준값, 지연, 코드, 출처). 지금 `simulator/controller.py`에 박힌 엘리먼트 온도 경고·정지(101, 201)를 표로 옮기고, 정비 타이머·진동(ISO)·오일 압력 저하를 "임시·출처"를 붙여 넣는다. `controller` 기준선과 `warning`·`limit` 이벤트가 바뀌므로 v2 데이터 때 함께 한다
  - [ ] 가상 실물 재보정 시험. **v1 데이터가 있는 PC에서 한다** (이 클라우드 환경에는 `data/`가 없다. 핵심 시험은 저장소의 `models/nbm_v3.json`만 있어도 되지만, 생성 데이터가 약 10 GB이고 v1 `test` 대조 시험에는 v1이 필요하다)
    - 목적: 시뮬레이터의 추정값(정상 온도, 오일 압력, 진동)이 실물과 달라도 "실물 정상 데이터 N일로 다시 맞추면 탐지가 된다"를 숫자로 보이고, 필요한 N일을 정한다. 8단계 "실물 정상 데이터로 다시 맞춤" 절차의 사전 검증이다
    - 참고 측정: 지금 시뮬레이터 정상 운전은 엘리먼트 출구 약 59 °C, 오일 약 50 °C다 (개체 5, 48시간. 밸브 열림 50~62 °C 때문). 실물은 이보다 높을 가능성이 커서 "뜨거운 기계"를 시험 종류에 넣는다
    - 가상 실물 종류: 학습 범위 밖으로 기준값 자체를 옮긴 기계. 종류마다 처음 보는 개체 3대 (개체 900~917)
      | 구분 | 옮기는 값 (`ga_vsd.yaml` 기준) | 흉내 내는 불확실성 |
      |---|---|---|
      | `pr_same` | 없음 (대조군) | 가정이 맞을 때 재보정이 해가 되지 않는지 |
      | `pr_hot` | `thermal.valve_open_start_c`·`valve_open_full_c` +20 (출구 약 79 °C) | 정상 운전 온도 |
      | `pr_gap` | `thermal.oil_flow_capacity_kw_k` ×0.7 (출구-오일 온도 차 약 1.4배) | 오일 유량·온도 차 |
      | `pr_oil` | `pneumatic.oil_circuit_dp_bar` ×2 (오일 압력 약 0.6 bar 낮음) | 오일 압력 |
      | `pr_vib` | `vibration.base_mm_s` ×2.5, `speed_gain_mm_s`·`load_gain_mm_s` ×1.5 | 진동 (설치 기초, 센서 위치) |
      | `pr_all` | 위 넷을 모두 | 모든 값이 다른 실물 |
    - 구현할 것
      1. `simulator/variation.py`에 `apply_shift(ga_vsd, shift)`: `{경로: {scale: 배율} | {add: 값}}`. 개체 간 차이(`make_unit`)보다 먼저 적용해 rel 흔들림은 옮긴 값 기준이 되게 한다. 경로 찾기는 `_apply`와 같은 함수로 묶는다
      2. `datagen/batch.py`: `splits`의 구분마다 선택 항목 `shift`. 구분별로 옮긴 `ga_vsd`를 `sources`에 넣어 `generate`에 넘기고, 실행 조건 JSON(`data/labels/*.json`)에 `shift`를 남긴다. `config/batch_pseudo_real.yaml`(이름 `pseudo_real`, 위 6구분, 시나리오는 v1 `test`와 같은 7개, `end.normal_h: 672`)
      3. `pdm/anomaly/model.py`에 `NormalBehaviorModel.recalibrate(win, method)` → 새 모델. σ와 기준값(σ 단위)은 공통 모델 것을 유지한다. 방법 셋을 비교한다:
         `offset`(대상마다 잔차 평균을 상수항에 더함), `linear`(잔차를 [1, 회전수]로 맞춰 상수항·1차항만 고침. 짧은 데이터에서도 안정), `refit`(계수 6개를 그 기계 데이터로 다시 맞춤. 회전수 범위가 좁으면 외삽 위험). 모델 `info`에 기준 모델, 방법, 사용 기간, 구간 수, 대상별 재보정 전후 잔차 크기(σ 대비)를 남긴다 (8단계의 "정상 잔차 크기 다시 확인")
      4. `pdm/recalibrate.py` CLI (실물용): 측정 DB와 기간(`--start`/`--end` 또는 `--days`)을 받아 재보정 모델을 `data/models/`에 쓴다. 정상 기간은 정답이 아니라 운영자가 정한다(예: 정비 직후). 시간 배속 DB는 탐지기처럼 ts × 배속으로 바꾼다
      5. 탐지기·RUL 호환: 지금 `pdm/detector.py`는 RUL 모델 속 이상탐지 모델과 다르면 RUL을 끈다. 재보정 모델의 `info`에 기준 모델 지문(학습 기록을 뺀 내용의 해시)을 남기고, 지문이 RUL 속 모델과 같으면 RUL의 이상탐지 모델을 재보정 모델로 바꿔 켠다. RUL 기준선은 건강 지표 단위이고 0점 보정을 하므로 그대로 쓸 수 있다
      6. `scoring/recalib_test.py`: 개체마다 `normal` 실행의 처음 N일(1, 3, 7, 14)로 재보정 → 같은 개체의 고장 실행과 그 `normal` 실행에 적용해 알람 파일을 쓴다 (`data/detections/pseudo_real/nbm_v3_<방법>_<N>d/`). 오탐은 재보정에 쓴 기간을 빼고 센다: `normal` 실행은 14일 뒤(재보정에 쓸 수 있는 가장 긴 기간)부터만 정상 구간으로 친다. 채점은 `scoring/score.py`의 `score_run`을 그대로 쓴다
    - 시험 행렬: 구분 6 × 방법 4(`none` = `nbm_v3` 그대로, `offset`, `linear`, `refit`) × N 4. 보는 값: 탐지율, 선행 시간, 오탐 /1000 h, 고장 종류 정확도, 재보정 전후 잔차 크기. RUL은 `rul_v4`를 재보정 모델로 바꿔 끼워 정상 구간 추정 비율과 허용 범위 안 비율을 함께 본다
    - v1 대조: v1 `test` 개체(100~111)에도 같은 재보정(`normal` 실행의 처음 N일)을 해서, 가정이 맞는 기계에서 성능이 떨어지지 않는지와 개체 209·307 같은 개체 간 차이 오탐이 줄어드는지 본다. 줄면 "이상탐지에도 기계별 보정" 검토(7단계 결론)의 근거가 된다
    - 실행 순서 (v1 PC): `uv run python -m datagen.batch --config batch_pseudo_real.yaml --dry-run` → 생성(4코어 기준 약 20~30분 예상, 약 10 GB) → `uv run python -m scoring.recalib_test --batch pseudo_real --model nbm_v3` → 같은 명령에 `--batch v1 --split test`
    - 한계: 계절 변화(재보정 때와 감시 때의 기온 차이)는 이 시험에 없다. 실물에서는 계절이 바뀔 때 잔차 추세를 다시 확인한다
    - 결과는 `docs/anomaly.md`에 "가상 실물 재보정" 절로 적고, 이 항목과 8단계의 재보정 항목에 필요한 N일과 방법을 적는다
- [x] 4단계: 학습 데이터 준비
  - [x] 시드 옵션(`--seed`), 실행별 DB 분리(`data/runs/`)
  - [x] 개체 간 차이·고장 진행 속도 랜덤화 (여러 "가짜 GA"). `--unit`, `config/variation.yaml`, `faults.yaml`의 범위, 실행 조건 JSON(`data/labels/*.json`)
  - [x] 고속 자동 수집 (`datagen/`, `config/batch.yaml`, `data/batches/`). Modbus 원칙의 예외, 위 "결정된 사항" 참고
  - [x] 정식 데이터셋 v1 정의 (`docs/dataset.md`, `config/batch.yaml`). 3단계 남은 보정은 기다리지 않는다(바뀌면 v2). 구분 넷 `train`·`test`·`test_curves`·`test_long`(구분마다 처음 보는 개체, `batch.yaml`의 `splits`), 공장 환경 변동(`variation.yaml`의 `site`: 평균 기온·수요 수준·주말 가동, `scenario.yaml`: 날씨·생산량 변동·주말), 열화 기간을 늘린 `*_long` 시나리오, RUL 채점의 "고장 시점 없이 끝난 고장 실행" 틀린 추정 비율
  - [x] v1 생성 (`uv run python -m datagen.batch` → `data/batches/v1/`. 404회, 91,045 h, 32 GB, 8코어 75분)
- [x] 5단계: 이상탐지 (7단계 비교 결과 자체 모델 `nbm`을 계속 쓴다)
  - [x] 채점 프로그램 (조기 탐지 시간, 오탐률). `scoring/`, 기준선 `controller`·`none`·`always`, 정답 라벨에 `trip` 이벤트
  - [x] 이상탐지 모델 1차 (`pdm/anomaly/`, `config/anomaly.yaml`, `data/models/`). 전체 공통 모델로 한다: 학습용 개체로 하나를 학습해 처음 보는 기계에 그대로 쓴다 (개체별 시운전 정상 데이터는 쓰지 않음)
  - [x] 대시보드에 탐지 결과·알람 표시 (탐지기 `pdm/detector.py`가 같은 DB의 `anomaly_*` 표에 쓰고 대시보드는 읽기만 한다. 진단 화면, 홈 알림, 고장 시험 화면)
- [ ] 6단계: RUL 모델과 평가. 자체 모델(이상탐지 잔차의 추세를 고장 기준선까지 외삽)로 한다. 이유와 계획은 `docs/rul.md`. 아래 항목은 모두 했고, 2차 개선 여부만 남았다
  - [x] 채점 프로그램 (시점별 오차, 늦은 예측, 예측 지평, 정상 구간 추정). `scoring/score_rul.py`, 예측 형식 `scoring/predictions.py`, 기준선 `mean`·`none`
  - [x] 자체 모델 1차 (`pdm/rul/`, `config/rul.yaml`, `data/models/rul_v1.json`). 건강 지표는 기계별 0점 보정(기록 처음 12시간)을 한다. 기준선은 설정값이 없으면 학습용 개체에서 정한다(시뮬레이터 임시값)
  - [x] 고장 시점 정의 검토: "신호가 한계에 닿은 때"는 실물에 더 가깝다. 단, 정답은 참값으로 정하고 쿨러는 출구 온도 경고로 정의한다. 기존 데이터로는 필터 고장만 크게 좋아지고 S자 곡선은 그대로다 (`docs/rul.md` 6-5)
  - [x] 고장 시점 정의 적용: `faults.yaml`의 `after_full: continue`(100% 뒤에도 열화 진행), 라벨의 `limit`·`warning` 이벤트, 정답 `limit` 정의(이전은 `severity`, 채점의 `--failure`), 기준선 설정값(쿨러만 경고 때 값 학습), 민감도 시험(`--threshold-scale`). 데이터 `v0_limit`·`v0_curves_limit`, 기본 모델 `models/rul_v2.json`. 같은 데이터에서 λ 0.7~0.9가 12~22%p 오르지만 기준선을 10% 틀리면 이득이 대부분 사라진다. 쿨러·곡선 모양 문제는 그대로 (`docs/rul.md` 6-5)
  - [x] 진행 곡선을 바꾼 데이터로 강건성 시험 (`faults.yaml`의 `curve`: S자·두 속도, `config/batch_curves.yaml` → `v0_curves`). S자는 모두 일찍, 꺾이기 전 두 속도는 크게 늦게 예측한다. 결과와 2차 모델 후보는 `docs/rul.md`
  - [x] 탐지기·대시보드 연결 (탐지기가 같은 구간 평균으로 계산해 `rul_*` 표에 쓴다. 진단·홈·정비·고장 시험 화면. 기본 모델 `models/rul_v2.json`(지금은 `rul_v4`, 7단계), RUL 모델 속 이상탐지 모델이 `anomaly_model`과 같아야 켜진다)
  - [ ] 2차 개선 여부를 7단계 RUL 비교 결과로 정한다. 후보는 `mean`을 사전 정보로 섞기, 최근 구간 가중 (`docs/rul.md` 6-3). 고칠 문제는 곡선 모양(`test_curves` 2~13%), 쿨러(0~22%), 늦은 예측(절반 안팎). 비교 모델이 풀면 하지 않고, 아무것도 못 풀면 "한계"로 남긴다. 어느 쪽이든 결론을 적고 이 단계를 닫는다
- [ ] 7단계: 모델 비교 (전통 머신러닝, 딥러닝). 5·6단계의 자체 모델과 같은 데이터셋(v1)·같은 채점 프로그램으로 비교해 실물에 쓸 모델을 정한다
  - 정식 데이터셋 v1(`docs/dataset.md`) 생성 뒤에 한다. 자체 모델(`nbm`, `rul`)도 v1 `train`으로 다시 학습해 비교한다. 비교 모델도 알람(`scoring/alarms.py`)·RUL 예측(`scoring/predictions.py`) 형식으로만 내고 정답을 읽지 않는다
  - 새 의존성(scikit-learn, PyTorch 등)은 이 단계에서 `uv add`로 더한다. PyTorch는 CUDA 빌드(`pyproject.toml`의 `pytorch-cu132` 저장소)
  - [x] 자체 모델 v1 재학습·채점 (`nbm_v3`, `rul_v3`, `data/scores/v1/`). 결과는 `docs/anomaly.md`·`docs/rul.md`의 "v1 재학습"
  - [x] 정상인 기계에 RUL이 켜지는 문제 수정: 켜는 점수도 0점 보정 (`config/rul.yaml`의 `activate_zero`, `rul_v4`). 정상 구간 추정 13.4% → 0% (`docs/rul.md`)
  - [x] 기본 모델을 `models/nbm_v3.json`·`models/rul_v4.json`으로 교체 (`config/pdm.yaml`. 7단계 비교 결과에 따라 다시 바꾼다)
  - [x] 이상탐지: 전통 머신러닝(Isolation Forest, 부스팅 회귀 정상 거동 모델)과 딥러닝(오토인코더, LSTM)을 `nbm`과 비교. 결과는 `docs/compare.md`. 결론: 실물에는 `nbm`을 계속 쓴다 (`gbr`·`lstm`은 같은 수준, `iforest`·`ae`는 크게 뒤짐). 남은 오차는 개체 간 차이(개체 209, 307)와 공장 기온
    - [x] 비교 틀(`bench/anomaly.py`, `config/bench.yaml`, `train_anomaly.py --kind`)과 전통 머신러닝: `gbr_v1`은 `nbm_v3`와 사실상 같고, `iforest_v1`은 train에서도 0건 (정상 변동이 고장보다 큼)
    - [x] 딥러닝 (PyTorch CUDA, `bench/deep.py`): `lstm_v1`은 `nbm_v3`와 거의 같고(`test_long` 개체 307 오탐 4건), `ae_v1`은 고장을 재구성으로 흡수해 `test` 45/72
  - [x] RUL: 전통 머신러닝(부스팅, 랜덤포레스트)과 딥러닝(LSTM, 1D-CNN)을 자체 모델·`mean` 기준선과 비교 (`bench/rul.py`, `train_rul.py --kind`. 켜짐 조건은 `rul_v4`와 같고 RUL 값만 지도 학습). 결론: 실물에는 `rul_v4`를 계속 쓴다. `test`에서는 비슷하지만 `test_long`에서 넷 다 0% (열화 기간을 외움)
  - [x] 평가 조건: 처음 보는 개체(`test`), 진행 곡선을 바꾼 데이터(`test_curves`), 열화 기간을 바꾼 데이터(`test_long`. 시뮬레이터의 열화 속도를 외우는지 확인. 실물은 몇 주~몇 달이다). 모든 비교 모델을 네 구분에서 채점했다 (`docs/compare.md`)
  - [ ] 7단계 마무리 (이 프로젝트의 마지막 단계, 위 "현실적인 범위")
    - [ ] 기본 모델 확정: `config/pdm.yaml`의 `anomaly_model`·`rul_model`과 그 주석("7단계 비교 결과에 따라 다시 바꾼다")을 확정 문구로 바꾼다
    - [ ] 이상탐지에도 기계별 0점 보정을 쓸지 정한다 (`docs/compare.md` 결론의 "검토"). 3단계 가상 실물 재보정 시험의 v1 대조 결과로 정한다
    - [x] `docs/compare.md`에 RUL 절과 전체 결론을 넣는다
    - [ ] 대시보드 스크린샷(`docs/screenshots/`)을 최종 모델로 다시 찍는다. 지금 것은 RUL을 대시보드에 넣기 전에 찍어 RUL 표시가 없다
    - [ ] 프로젝트 마무리 정리: 최종 성능 요약, 한계, 나중에 8단계를 다시 시작할 때의 순서 (CLAUDE.md 또는 README)
- [ ] 8단계 (미래 작업): 실물 GA 연결 (실제 레지스터 맵, 정비 주기·단가 등 임시값 교체, 연결 시험)
  - 현실상 지금은 진행하기 어렵다 (2026-12-18). 아트라스콥코 협조(SMART2SCADA 설치와 매핑 문서, 보유 Elektronikon 지원 여부 확인)나 실물 접근이 생기면 시작한다
  - 그전까지는 이 단계에 대비한 일만 한다: 3단계 "가상 실물 재보정 시험"(실물 재보정 절차의 사전 검증)과 7단계의 평가 조건
  - [ ] 토출량(FAD)이 유량계 실측인지 회전수로 계산한 값인지 확인. 계산값이면 에어 필터 막힘을 정상 거동 모델로 잡을 수 없다
  - [ ] 진동 신호 유무 확인. 없으면 베어링 열화용 4-20 mA 센서 추가 검토
  - [ ] 주위·흡입 온도 신호 유무 확인. 있으면 이상탐지 모델 입력에 추가 (쿨러 오염 탐지 개선)
  - [ ] 실물 정상 데이터로 이상탐지 모델 계수를 다시 맞추고 정상 잔차 크기를 다시 확인 (시뮬레이터 성능은 상한에 가깝다). 방법과 필요한 기간은 3단계 "가상 실물 재보정 시험"에서 미리 정한다

## 1단계 범위 (완료): 정상 운전 골격
고장 없이 정상 운전을 끝에서 끝까지 보는 것이 목표.
1. 운전 시나리오: 하루 수요 패턴(주간 피크, 점심 저부하, 야간 최저), 주위 온도 변화.
2. 물리 모델 (집중정수, 1초 스텝):
   - VSD 압력 제어: PI 제어로 토출 압력을 설정값 근처에 유지, 수요에 따라 모터 회전수 변화.
   - 회전수 → 토출량, 모터 전류·전력 (부분부하 비동력 곡선은 단순 근사).
   - 열 거동: 엘리먼트 출구 온도·오일 온도는 1차 지연으로 천천히 변화, 오일 온도 조절 밸브 단순 모델.
   - 리시버 탱크 압력 = 공급량 - 수요량의 적분.
   - 운전 시퀀스: 정지 → 기동 → 예열 → 부하 운전 → (최저 회전수 이하 수요 시) 무부하/정지(슬립) → 압력 저하 시 재기동.
   - 센서 잡음과 해상도(양자화) 반영.
3. Modbus TCP 서버 (pymodbus): 물리 모델 값을 홀딩 레지스터에 주기적으로 기록.
4. 수집기 (pymodbus 클라이언트): 1초 폴링, 스케일 환산 후 저장.
5. 저장·시각화: 1단계는 SQLite(또는 CSV) + 간단한 실시간 그래프(Streamlit 또는 matplotlib). InfluxDB+Grafana는 2단계에서 검토.

## 2단계 이후
- 고장 주입: 에어/오일 필터 막힘(차압 상승), 베어링 열화(진동 상승), 쿨러 오염(출구 온도 상승), 오일 열화 등.
- 정답 라벨 로그: 고장 종류·시작 시각·진행률을 별도 파일로 기록 → AI 탐지 성능 채점용.
- 개체 간 차이·고장 진행 속도·잡음을 랜덤화해 여러 "가짜 GA" 생성 (시뮬레이터 편향 완화).
- 데이터시트(회전수별 FAD, 비동력, 정격 출구 온도)로 값 보정. 데이터를 모으기 전에 한다.
- 이상탐지·RUL 모델 개발 및 조기 탐지 시간·오탐률 평가.

## 레지스터 맵 (초안 — 실제 Elektronikon 맵 아님)
레지스터 맵은 반드시 설정 파일(`config/register_map.yaml`)로 분리한다. 실물 맵은 SMART2SCADA 설치 후 받는 매핑 문서(CSV)로 교체한다 (Mk5 Gateway를 쓰면 장비마다 발급하는 "Modbus Address Mapping" 문서).
주소와 배율은 이 파일만 바꾸면 되지만, 운전 상태·고장 코드·운전 명령의 변환, 센서 고장값(32767) 처리, 실물에 없는 신호의 처리는 코드 수정도 필요하다 (MkIV Modbus 설명서 기준. 실물 컨트롤러에서 다시 확인한다).

| 주소 | 신호 | 단위 | 스케일 |
|---|---|---|---|
| 40001 | 토출 압력 | bar(g) | ×100 |
| 40002 | 엘리먼트 출구 온도 | °C | ×10 |
| 40003 | 모터 회전수 | rpm | ×1 |
| 40004 | 모터 전류 | A | ×10 |
| 40005 | 소비 전력 | kW | ×10 |
| 40006 | 오일 온도 | °C | ×10 |
| 40007 | 오일 압력 | bar | ×100 |
| 40008 | 토출량(FAD) | m³/min | ×100 |
| 40009 | 진동 | mm/s | ×100 |
| 40010 | 운전 상태 | 코드 | 0 정지, 1 기동, 2 부하, 3 무부하, 4 슬립, 9 알람 |
| 40011 | 압력 설정값 | bar(g) | ×100 |
| 40012~13 | 운전 시간 | h | 32bit |
| 40020 | 경고·고장 코드 | 코드 | - |
| 40030 | 운전 명령 (쓰기 가능) | 코드 | 0 정지, 1 운전 |

## Python 환경 (uv)
- 가상환경과 패키지 관리는 **uv**로 한다. pip·venv·conda를 직접 쓰지 않는다.
- 초기화: 프로젝트 폴더에서 `uv init` → `uv python pin 3.12` (또는 그 이상)
- 패키지 추가: `uv add pymodbus numpy pyyaml` / 개발용: `uv add --dev pytest`
- 의존성은 `pyproject.toml`과 `uv.lock`으로 관리한다 (requirements.txt 사용 안 함). `uv.lock`도 git에 커밋한다.
- 실행은 항상 `uv run`으로 한다. 예: `uv run python -m simulator.main`, `uv run python -m pdm.collector`, `uv run pytest`
- 다른 PC에서 환경 재현: `uv sync`
- `.venv/`는 `.gitignore`에 넣는다.

## 개발 원칙
- 언어: Python 3.12+. 주요 라이브러리: pymodbus, numpy, pyyaml, pandas, streamlit, altair (필요 시 CoolProp).
- 개발 중 Modbus 포트는 5020 사용 (502는 관리자 권한 필요). 포트·IP는 설정 파일로.
- 시뮬레이션 시간 배속 옵션(예: ×60)을 둬서 하루 패턴을 빠르게 확인할 수 있게 한다.
- 기종 파라미터(정격 출력, 최대/최저 회전수, FAD 등)는 `config/ga_vsd.yaml`로 분리.
- 시뮬레이터, 수집기, 탐지기는 별도 프로세스로 실행한다. `uv run python -m launcher`로 한 번에 띄워도 프로세스는 나뉘어 있다.
- 이상탐지 모델은 컴프레서 기준 시간으로 판정한다. 배속 운전 DB는 시각 × 배속으로 바꿔 넣는다 (탐지기가 한다).
- 커밋 메시지는 영어로 쓴다 (제목은 명령형, 예: `Add fault injector`). 코드 주석과 문서는 한글로 쓴다.
- 각 모듈에 간단한 테스트를 둔다 (물리 모델 정상상태 수렴, 레지스터 스케일 왕복 변환 등).

## 폴더 구조
```
AtlasCopcoSim/
  CLAUDE.md
  README.md
  pyproject.toml   # uv가 관리
  uv.lock          # uv가 생성, git에 커밋
  .python-version  # uv python pin으로 생성
  .venv/           # uv가 생성, git 제외
  .streamlit/      # 대시보드 색상 테마
  launcher.py      # 시뮬레이터 + 수집기 + 탐지기 + 대시보드를 한 번에 실행
  config/          # ga_vsd, register_map, scenario, faults, fault_panel, variation, simulator, pdm, batch(정식 v1), batch_curves(v0 시절), anomaly, rul, bench(7단계 비교 모델) (.yaml)
  common/          # 양쪽이 함께 쓰는 설정 로딩과 레지스터 변환 (config.py, register_map.py, fault_panel.py)
  simulator/       # scenario.py, physics.py, controller.py, faults.py, variation.py, machine.py, labels.py, modbus_server.py, main.py
  pdm/             # collector.py, storage.py, detector.py, diagnosis.py, analytics.py, history.py, commander.py, fault_test.py, dashboard.py, ui.py, style.css
    views/         # 대시보드 화면별 코드
    anomaly/       # 이상탐지 모델 (features.py 구간 평균, model.py 정상 거동 모델)
    rul/           # RUL 모델 (model.py 건강 지표, 추세 맞춤, 외삽)
  datagen/         # 학습 데이터 일괄 생성 (generate.py, batch.py). Modbus 원칙의 예외
  bench/           # 7단계 비교 모델. 이상탐지 (anomaly.py: 비교 틀, 부스팅 회귀, Isolation Forest / deep.py: 오토인코더, LSTM),
                   # RUL (rul.py: 랜덤포레스트, 부스팅, LSTM, 1D-CNN / nets.py: 신경망). 측정값만 읽고 알람·예측 형식으로 낸다
  scoring/         # 채점 (truth.py, alarms.py, score.py, baseline.py), 이상탐지 학습·적용 (train_anomaly.py, detect.py),
                   # RUL 채점·학습·적용 (predictions.py, score_rul.py, baseline_rul.py, train_rul.py, predict_rul.py). 정답을 읽는 유일한 곳. 모델은 alarms.py·predictions.py만 쓴다
  models/          # 기본 이상탐지·RUL 모델 (nbm_v3.json, rul_v4.json. 이전 nbm_v2.json과 짝 rul_v1·rul_v2.json. git에 포함. config/pdm.yaml의 anomaly_model, rul_model)
  tests/
  docs/            # 상세 문서(dashboard, architecture, faults, anomaly, rul, dataset, compare .md)와 그림(architecture.svg, screenshots/). README에는 소개·설치·실행만 둔다
  data/            # 실행 중 생성, git 제외. runs/(실행별 측정 DB), labels/(정답 라벨 CSV와 실행 조건 JSON), batches/(학습 데이터), models/(학습한 이상탐지·RUL 모델), detections/(모델 알람), predictions/(RUL 예측), scores/(채점 결과)
```

## 용어
- FAD: Free Air Delivery, 토출 공기량
- VSD: Variable Speed Drive, 가변속 구동
- RUL: Remaining Useful Life, 잔여 수명
- Elektronikon: 아트라스콥코 컴프레서 컨트롤러
- SMART2NET+: 컴프레서와 공장 내부망을 잇는 아트라스콥코의 게이트웨이 장치 (벽걸이형)
- SMART2SCADA: SMART2NET+나 OPTIMIZER 4.0에 더하는 라이선스. Modbus TCP, EtherNet/IP 등으로 데이터를 내보낸다