# 아키텍처와 코드 구조

[README](../README.md)로 돌아가기

## 아키텍처

![GA 75 VSD+와 컨트롤러 Elektronikon을 흉내 낸 시뮬레이터가 게이트웨이와 Modbus TCP를 거쳐 예지보전 시스템의 수집기·대시보드와 연결된 구조](architecture.svg)

컴프레서와 컨트롤러의 생김새는 [GA 7-75 VSD+ 브로셔](https://www.atlascopco.com/content/dam/atlas-copco/compressor-technique/industrial-air/documents/brochures/air-compressors/oil-lubricated/GA7-75VSDplus_antwerp_leaflet_EN_2935098144.pdf)를 참고해 새로 그렸다. 화면의 값은 예시다.

| 구성 요소 | 역할 | 코드 |
|---|---|---|
| GA 75 VSD+ | 공기를 압축하는 컴프레서. 시뮬레이터가 본체의 압력·온도·전력 등을 계산한다 | `simulator/physics.py` |
| Elektronikon | GA 75 VSD+에 들어 있는 컨트롤러. 압력에 맞춰 회전수를 정하고, 과열되면 멈춘다 | `simulator/controller.py` |
| 게이트웨이 | Elektronikon의 측정값을 Modbus TCP로 내보내고 명령을 받는다. 실물에서는 별도 장치인 SMART2NET+가 맡는다 | `simulator/modbus_server.py` |
| Modbus TCP | 시뮬레이터와 예지보전 시스템을 잇는 통신 방식. 실행 중 데이터는 모두 이 길로만 오간다 | `config/register_map.yaml` |
| 수집기, 저장소 | 1초마다 측정값을 읽어 SQLite에 쌓는다 | `pdm/collector.py`, `pdm/storage.py` |
| 탐지기 | 저장된 측정값으로 이상탐지 모델과 RUL 모델을 돌려 결과를 같은 DB에 쓴다 | `pdm/detector.py`, `pdm/anomaly/`, `pdm/rul/` |
| 대시보드 | 저장된 측정값과 탐지 결과를 보여주고, 운전 ON/OFF와 고장 시험 명령을 보낸다 | `pdm/dashboard.py`, `pdm/views/` |

- **측정값(파란 선):** 대시보드는 컴프레서에서 직접 읽지 않고, 수집기가 저장한 값을 보여준다.
- **명령(주황·빨간 선):** 저장소를 거치지 않고 Modbus TCP로 바로 보낸다. 고장 시험 명령은 시뮬레이터에만 있는 가상 장치가 받는다.
- **탐지기:** 저장소의 측정값을 읽어(파란 화살표) 이상을 판정하고 잔여 수명(RUL)을 추정해, 결과를 같은 저장소에 쓴다(초록 화살표). 대시보드는 저장소에서 결과를 읽는다.
- **초록 테두리와 점선:** 공장 안의 PC를 확대한 것으로, 설치 위치를 나타내며 통신선이 아니다. 실물에서는 수집기, 저장소, 대시보드를 모두 이 PC에 설치한다고 가정한다. 컴프레서와 리시버 탱크도 같은 공장 안에 있다.

지금은 시뮬레이션이라 컴프레서와 공장은 계산으로 흉내 낸 것이고, 모든 프로그램이 한 PC에서 실행된다. 수집기와 대시보드는 실물 GA에도 쓸 프로그램이다.

### 실물 GA와 연결하는 방법

실물 GA 75 VSD+는 공장 PC와 바로 연결되지 않는다. 아트라스콥코의 게이트웨이 SMART2NET+에 SMART2SCADA 라이선스를 더하면 공장 내부망에서 Modbus TCP로 읽을 수 있다.

```
GA 75 VSD+ (Elektronikon) ──> SMART2NET+ ──이더넷, Modbus TCP──> 공장 PC (수집기 → 저장소 → 대시보드)
```

- Modbus TCP로 통신하는 것은 게이트웨이뿐이다. 리시버 탱크와 공장은 공기 배관으로만 이어져 있다.
- 설치가 끝나면 측정·제어 항목의 주소표(매핑)를 문서와 CSV로 받는다. 항목마다 단위, 데이터 형식, 배율을 바꿀 수 있다.
- 없는 신호는 SMART2NET+의 4-20 mA 입력(옵션)에 센서를 달아 보완할 수 있다.
- 연결하기 전에 아트라스콥코에 확인할 것: 보유한 Elektronikon 모델의 지원 여부, 전력·토출량·진동 제공 여부, 원격 운전 ON/OFF 가능 여부.

출처: [SMART2SCADA 데이터시트](https://www.atlascopco.com/content/dam/atlas-copco/local-countries/austria/documents/SMART2SCADA_datasheet_En.pdf) (2935 0222 20, 2021년 11월)

## 설정 (`config/`)

| 파일 | 내용 |
|---|---|
| `register_map.yaml` | Modbus 레지스터 맵 (초안, 실제 Elektronikon 맵 아님) |
| `ga_vsd.yaml` | 기종·제어·센서 파라미터 (GA 75 VSD+. 공개 자료에서 온 값과 추정치를 주석으로 구분) |
| `scenario.yaml` | 하루 공기 수요, 주위 온도, 생산량·날씨 변동, 주말 |
| `faults.yaml` | 고장별 영향과 `--faults` 시나리오, 진행 범위 (추정치) |
| `variation.yaml` | 개체 간 차이와 공장 환경의 흔들림 폭 (`--unit`, 추정치) |
| `fault_panel.yaml` | 고장 시험용 가상 장치의 주소와 진행 속도 |
| `simulator.yaml` | 시뮬레이터 주소·포트, 배속, 난수 시드, 개체 번호, 고장 시나리오, 라벨 폴더 |
| `pdm.yaml` | 수집 대상 주소·포트, 폴링 주기, DB 경로, 이상탐지·RUL 모델 파일 |
| `batch.yaml` | 학습 데이터 일괄 생성: 구분(학습·시험 조건)별 개체 범위와 시나리오, 반복 횟수, 종료 조건. 정식 데이터셋 v1 ([정의](dataset.md)) |
| `batch_curves.yaml` | RUL 강건성 시험 데이터: 처음 보는 개체에 진행 곡선을 바꾼 고장 (`docs/rul.md`) |
| `batch_pseudo_real.yaml` | 가상 실물: 기준값을 학습 범위 밖으로 옮긴 기계(`shift`). 재보정 시험용 ([결과](anomaly.md)) |
| `batch_v1_normal.yaml` | v1 시험 개체의 4주 정상 운전. 재보정 시험의 v1 대조용 |
| `anomaly.yaml` | 이상탐지 모델: 구간 길이, 판정 대상(신호·방향·고장 종류·평활 시간), 기준값 규칙 |
| `rul.yaml` | RUL 모델: 0점 보정 구간, 추정 시작 점수, 추세 후보, 예측 구간, 대상별 건강 지표와 고장 기준선, 잔여 수명을 예측하지 않는 고장(`no_estimate`) |
| `bench.yaml` | 7단계 비교 모델(전통 머신러닝, 딥러닝)의 모델별 설정. 공통 규칙은 `anomaly.yaml`을 그대로 쓴다 ([모델 비교](compare.md)) |

## 구조

- `simulator/`: 시나리오·고장 주입기(`faults.py`) → 제어기 → 물리 모델 → 센서 → Modbus TCP 서버, 정답 라벨 로그(`labels.py`), 개체 간 차이(`variation.py`)
- `pdm/`: 수집기 → SQLite → 집계(`analytics.py`, `history.py`) → 대시보드(`dashboard.py`, `views/`), 운전 명령 전송(`commander.py`), 고장 시험 명령(`fault_test.py`),
  탐지기(`detector.py`, SQLite → 이상탐지·RUL → SQLite)와 화면용 판정 상태·잔여 수명(`diagnosis.py`)
- `pdm/recalibrate.py`: 이상탐지 모델을 기계 한 대의 정상 데이터로 재보정하는 명령 (실물 연결 때 쓴다)
- `launcher.py`: 위 프로세스들을 한 번에 실행
- `pdm/anomaly/`: 이상탐지 모델. 구간 평균(`features.py`), 정상 거동 모델링(NBM) 방법론의 다항 회귀(Polynomial Regression) 모델 학습·판정·저장(`model.py`). 정답은 모른다.
- `pdm/rul/`: RUL 모델. 건강 지표, 추세 맞춤, 기준선까지 extrapolation(`model.py`). 정답은 모른다.
- `scoring/`: 채점. 정답 시점(`truth.py`), 알람 형식(`alarms.py`), 지표와 결과(`score.py`), 기준선(`baseline.py`).
  정답을 읽는 곳은 여기뿐이며, 탐지 모델은 `alarms.py`만 쓴다. 이상탐지 모델의 학습(`train_anomaly.py`, 정답으로 정상 구간을 고름)과
  데이터셋 적용(`detect.py`)도 여기 있다. RUL은 예측 형식(`predictions.py`), 채점(`score_rul.py`), 기준선(`baseline_rul.py`), 학습(`train_rul.py`, 정답으로 고장 기준선을 정함), 적용(`predict_rul.py`). 재보정 시험은 `recalib_test.py`.
- `datagen/`: 학습 데이터 일괄 생성(`batch.py`)과 실행 한 번의 생성기(`generate.py`). Modbus 원칙의 유일한 예외로,
  시뮬레이터와 `pdm`의 변환·저장 코드를 함께 쓴다. `simulator/`와 `pdm/`은 서로 import하지 않는다.
- `bench/`: 7단계 비교 모델. 이상탐지(`anomaly.py`: 비교 틀, 부스팅 회귀, Isolation Forest / `deep.py`: 오토인코더, LSTM. PyTorch)와
  RUL(`rul.py`: 랜덤포레스트, 부스팅, LSTM, 1D-CNN / `nets.py`). RUL 비교 모델의 학습·적용은 `scoring/`의 `train_rul.py --kind`, `predict_rul.py`(모델 파일이 `.pkl`이면 비교 모델). 측정값만 읽고 알람 형식으로 낸다. 학습·적용은 `scoring/`의
  `train_anomaly.py --kind`, `detect.py`(모델 파일이 `.pkl`이면 비교 모델). 실물에 쓰기로 정한 모델만 `pdm/`으로 옮긴다.
- `common/`: 설정 로딩과 레지스터 변환. 양쪽이 같은 맵 파일을 해석하기 위한 코드이며, 실행 중 데이터는 Modbus TCP로만 오간다.

## 참고

- 저장 시각(`ts`)은 수집기 PC의 실제 시각이다. 배속 ×60이면 1초 간격의 두 행 사이에 시뮬레이션 시간은 60초 흐른다.
- 시뮬레이터를 다시 시작하면 06:00, 정지 상태부터 시작한다.
