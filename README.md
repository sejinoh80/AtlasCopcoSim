# AtlasCopcoSim

GA VSD 컴프레서 시뮬레이터(GA 75 VSD+ 기준)와 예지보전(PdM) 파이프라인. 설계 배경은 [CLAUDE.md](CLAUDE.md) 참고.

정상 운전, 고장 주입, GA 75 VSD+ 보정까지 구현되어 있다. 이상탐지·RUL 모델은 아직 없다. 단계별 현황은 CLAUDE.md의 "진행 상황" 참고.

## 아키텍처

![GA 75 VSD+와 컨트롤러 Elektronikon을 흉내 낸 시뮬레이터가 게이트웨이와 Modbus TCP를 거쳐 예지보전 시스템의 수집기·대시보드와 연결된 구조](docs/architecture.svg)

컴프레서와 컨트롤러의 생김새는 [GA 7-75 VSD+ 브로셔](https://www.atlascopco.com/content/dam/atlas-copco/compressor-technique/industrial-air/documents/brochures/air-compressors/oil-lubricated/GA7-75VSDplus_antwerp_leaflet_EN_2935098144.pdf)를 참고해 새로 그렸다. 화면의 값은 예시다.

| 구성 요소 | 역할 | 코드 |
|---|---|---|
| GA 75 VSD+ | 공기를 압축하는 컴프레서. 시뮬레이터가 본체의 압력·온도·전력 등을 계산한다 | `simulator/physics.py` |
| Elektronikon | GA 75 VSD+에 들어 있는 컨트롤러. 압력에 맞춰 회전수를 정하고, 과열되면 멈춘다 | `simulator/controller.py` |
| 게이트웨이 | Elektronikon의 측정값을 Modbus TCP로 내보내고 명령을 받는다. 실물에서는 별도 장치인 SMART2NET+가 맡는다 | `simulator/modbus_server.py` |
| Modbus TCP | 시뮬레이터와 예지보전 시스템을 잇는 통신 방식. 실행 중 데이터는 모두 이 길로만 오간다 | `config/register_map.yaml` |
| 수집기, 저장소 | 1초마다 측정값을 읽어 SQLite에 쌓는다 | `pdm/collector.py`, `pdm/storage.py` |
| 대시보드 | 저장된 측정값을 보여주고, 운전 ON/OFF와 고장 시험 명령을 보낸다 | `pdm/dashboard.py`, `pdm/views/` |

- **측정값(파란 선):** 대시보드는 컴프레서에서 직접 읽지 않고, 수집기가 저장한 값을 보여준다.
- **명령(주황·빨간 선):** 저장소를 거치지 않고 Modbus TCP로 바로 보낸다. 고장 시험 명령은 시뮬레이터에만 있는 가상 장치가 받는다.
- **회색 점선:** 이상탐지·RUL 모델은 아직 구현하지 않았다.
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

## 실행

```bash
uv sync                                  # 최초 1회
uv run python -m launcher --speed 60     # 시뮬레이터 + 수집기 + 대시보드 (x60: 하루가 24분)
```

대시보드는 http://localhost:8501 에서 연다. Ctrl+C 한 번으로 모두 끝나며, 하나가 멈추면 나머지도 함께 종료된다.
로그는 `[시뮬레이터]`, `[수집기]`, `[대시보드]`로 구분된다. Linux·WSL·macOS용이다.

| 옵션 | 내용 |
|---|---|
| `--speed 60` | 시간 배속. 대시보드의 "시간 배속" 초깃값에도 적용된다. 생략하면 `config/simulator.yaml`의 값 |
| `--faults cooler` | 고장 시나리오 (아래 "고장 주입" 참고) |
| `--seed 1` | 난수 시드. 수요 변동과 센서 잡음이 달라진다. 생략하면 `config/simulator.yaml`의 값 |
| `--no-sim` | 수집기와 대시보드만 실행. 실물 GA에 연결할 때 쓴다 |

시뮬레이터를 띄우면 실행마다 측정 DB가 새로 생기고, 시작 시각이 같은 정답 라벨과 짝이 된다. 대시보드도 이번 실행의 기록만 보여준다.
`--no-sim`은 실물 GA의 기록이 이어지도록 항상 `config/pdm.yaml`의 `database`에 쌓는다.

```
data/runs/20261213_181932.sqlite            # 측정값과 시간 배속. 고장 이름은 넣지 않는다
data/labels/20261213_181932_cooler.csv      # 정답 라벨과 시드
```

지난 실행은 `uv run streamlit run pdm/dashboard.py -- --database data/runs/20261213_181932.sqlite`로 다시 볼 수 있다.
배속은 DB에 기록된 값이 자동으로 적용된다.

배속을 바꿔 다시 실행했다면 열려 있던 대시보드 탭을 새로고침한다. 그대로 두면 이전 배속이 남는다.

한 번에 실행해도 셋은 별도 프로세스이고 Modbus TCP로만 통신한다. 하나만 다시 시작하거나 다른 PC에서
돌릴 때는 따로 실행한다.

```bash
uv run python -m simulator.main --speed 60     # GA VSD 시뮬레이터
uv run python -m pdm.collector                 # 1초 폴링 → data/ga.sqlite (--database로 변경)
uv run streamlit run pdm/dashboard.py          # http://localhost:8501
```

제목 옆의 ON/OFF 버튼은 컴프레서만 기동·정지한다. 정지 중에도 시뮬레이터와 로깅은 계속된다.
`config/pdm.yaml`의 `allow_control`로 켜고 끄며, **실물 GA에 연결할 때는 `allow_control`과 `allow_fault_test`를 반드시 `false`로 둔다.**

### 고장 주입

두 가지 방법이 있고 같은 고장 모델을 쓴다.

**대시보드의 "고장 시험" 화면** (시연, 동작 확인용): 고장마다 ON/OFF 버튼으로 켜고 끈다.

- 진행 속도는 켤 때 고른다: 즉시 100%, 빠르게(모터 운전 1시간), 천천히(72시간). 모두 시뮬레이션 시간이다.
- OFF는 정비한 것으로 보고 진행률을 0으로 되돌린다. 속도를 바꾸려면 껐다가 다시 켠다.
- 과열로 정지하면 출구 온도가 경고 온도 아래로 식은 뒤 "리셋"을 누르고, 제목 옆의 ON으로 다시 돌린다.
- 컴프레서(장치 1)와 별개인 Modbus 가상 장치(장치 100, `config/fault_panel.yaml`)로 명령을 보낸다.
  쓰기 전에 식별값을 읽어 시뮬레이터가 아니면 보내지 않는다.
- 고장 상태는 이 화면에만 표시하고 측정 DB에는 저장하지 않는다. 이상탐지 모델이 정답을 보면 안 되기 때문이다.

**`--faults` 옵션** (채점용): 같은 조건을 되풀이할 수 있다.

```bash
uv run python -m launcher --speed 60 --faults cooler
```

| `--faults` | 고장 | 주로 변하는 신호 |
|---|---|---|
| `normal` (기본) | 없음 | |
| `air_filter` | 에어 필터 막힘 | 같은 토출량에서 회전수·전력 상승 |
| `oil_filter` | 오일 필터 막힘 | 오일 압력 하락 (토출 압력과의 차이 증가) |
| `cooler` | 쿨러 오염 | 오일·출구 온도 상승, 심하면 과열 정지 |
| `bearing` | 베어링 열화 | 진동 상승 (뒤로 갈수록 빠르게) |
| `oil` | 오일 열화 | 출구 온도와 오일 온도의 차이 증가 |
| `mixed` | 에어 필터 + 베어링 | |

`--faults`의 기본 설정은 하루 동안 정상으로 돌다가 고장이 시작되고, 모터 운전 시간 72시간(`mixed`는 96~120시간)에 걸쳐
100%까지 진행한다. ×60이면 전체가 실제 시간으로 약 2시간이다(`mixed`는 약 2시간 반). 시작 시각, 진행 기간, 영향의 크기는 `config/faults.yaml`에서 바꾼다.

정답 라벨은 실행할 때마다 `data/labels/`에 CSV로 남는다. `ts`가 수집기 DB의 `ts`와 같은 기준이라 바로 맞춰 볼 수 있다.

| 열 | 내용 |
|---|---|
| `ts` | 실제 시각 (유닉스) |
| `sim_h` | 시뮬레이션 경과 시간 |
| `event` | `run_start`, `fault_start`, `progress`(진행률 1%p마다), `fault_clear`, `run_end` |
| `fault` | 고장 종류 (`run_start`에서는 시나리오 이름) |
| `severity` | 진행률 0~1 |
| `seed` | 난수 시드 (`run_start`에만) |

학습용과 시험용 데이터는 `--seed`를 서로 다르게 해서 만든다. 시드가 같으면 수요 변동이 똑같아 성능이 실제보다 좋게 나온다.
같은 시드로 다시 실행해도 수집 시점이 조금씩 달라 측정값이 완전히 같지는 않다.

강제 종료하면 `run_end`가 없을 수 있다. **라벨은 채점용이며 예지보전 시스템은 읽지 않는다.** 고장을 끈 뒤에도 온도는 서서히 돌아오므로, 채점할 때
`fault_clear` 직후는 정상 구간에서 빼는 것이 좋다.

### 대시보드 화면

왼쪽 아이콘 메뉴로 이동한다. 색상 테마는 `.streamlit/config.toml`에서 읽으므로 반드시 프로젝트 폴더에서 실행한다.

| 화면 | 내용 |
|---|---|
| 홈 | 조치할 항목, 최근 하루 이벤트, 30일 가용률·에너지, 설비 그림, 정비 건수 |
| 장비 | 장비 카드와 현재 값, 가동 현황, 이벤트 이력 |
| 추세 | 신호별 실시간 그래프 |
| 정비 | 운전 시간 기준 정비 항목별 상태 |
| 에너지 | 전력량, 공기량, CO₂, 비용과 일별 추이 (7일·30일) |
| 보고서 | 일별 집계와 측정 데이터 CSV 내려받기 |
| 고장 시험 | 고장별 ON/OFF, 알람 리셋 (`allow_fault_test: true`일 때만) |

등급 기준, 정비 주기, CO₂ 계수, 전기 단가는 `config/pdm.yaml`에 있으며 **모두 임시값이다.**

따로 실행할 때는 화면의 "시간 배속"을 `--speed`와 같게 맞춘다(`launcher`는 자동으로 맞춘다). 시간·전력량 집계뿐 아니라 하루의 길이도
이 값으로 정해진다. ×60이면 실제 24분이 하루, 12시간이 30일이다. 배속이 1이면 현지 자정이 하루의 경계다.

| 지표 | 정의 |
|---|---|
| 가동률 | 데이터가 있는 시간 중 모터가 돈 비율 (기동·부하·무부하) |
| 가용률 | 데이터가 있는 시간 중 알람 정지가 아닌 비율. 슬립과 정지 명령은 가용으로 본다 |
| 부하율 | 모터가 돈 시간 중 부하 운전 비율 |
| 평균 비동력 | 전력량 ÷ 토출 공기량, 무부하·대기 전력 포함 |
| 비에너지 (J/l) | 평균 비동력 × 60 |

테스트: `uv run pytest`

## 설정 (`config/`)

| 파일 | 내용 |
|---|---|
| `register_map.yaml` | Modbus 레지스터 맵 (초안, 실제 Elektronikon 맵 아님) |
| `ga_vsd.yaml` | 기종·제어·센서 파라미터 (GA 75 VSD+. 공개 자료에서 온 값과 추정치를 주석으로 구분) |
| `scenario.yaml` | 하루 공기 수요, 주위 온도 |
| `faults.yaml` | 고장별 영향과 `--faults` 시나리오 (추정치) |
| `fault_panel.yaml` | 고장 시험용 가상 장치의 주소와 진행 속도 |
| `simulator.yaml` | 시뮬레이터 주소·포트, 배속, 난수 시드, 고장 시나리오, 라벨 폴더 |
| `pdm.yaml` | 수집 대상 주소·포트, 폴링 주기, DB 경로 |

## 구조

- `simulator/`: 시나리오·고장 주입기(`faults.py`) → 제어기 → 물리 모델 → 센서 → Modbus TCP 서버, 정답 라벨 로그(`labels.py`)
- `pdm/`: 수집기 → SQLite → 집계(`analytics.py`, `history.py`) → 대시보드(`dashboard.py`, `views/`), 운전 명령 전송(`commander.py`), 고장 시험 명령(`fault_test.py`)
- `launcher.py`: 위 프로세스들을 한 번에 실행
- `common/`: 설정 로딩과 레지스터 변환. 양쪽이 같은 맵 파일을 해석하기 위한 코드이며, 실행 중 데이터는 Modbus TCP로만 오간다.

## 참고

- 저장 시각(`ts`)은 수집기 PC의 실제 시각이다. 배속 ×60이면 1초 간격의 두 행 사이에 시뮬레이션 시간은 60초 흐른다.
- 시뮬레이터를 다시 시작하면 06:00, 정지 상태부터 시작한다.
