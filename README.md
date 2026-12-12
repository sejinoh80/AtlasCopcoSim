# AtlasCopcoSim

GA VSD 컴프레서 시뮬레이터와 예지보전(PdM) 파이프라인. 설계 배경은 [CLAUDE.md](CLAUDE.md) 참고.

현재 1단계(고장 없는 정상 운전)까지 구현되어 있다.

## 실행

터미널 세 개에서 각각 실행한다.

```bash
uv sync                                        # 최초 1회

uv run python -m simulator.main --speed 60     # 가짜 GA VSD (x60: 하루가 24분)
uv run python -m pdm.collector                 # 1초 폴링 → data/pdm.sqlite
uv run streamlit run pdm/dashboard.py          # http://localhost:8501
```

대시보드의 ON/OFF 버튼은 컴프레서만 기동·정지한다. 정지 중에도 시뮬레이터와 로깅은 계속된다.
`config/pdm.yaml`의 `allow_control`로 켜고 끄며, **실물 GA에 연결할 때는 반드시 `false`로 둔다.**

대시보드는 개요, 실시간 추세, 가동·에너지, 이벤트 이력의 네 화면으로 되어 있다.
색상 테마는 `.streamlit/config.toml`에서 읽으므로 반드시 프로젝트 폴더에서 실행한다.
개요의 등급 기준과 정비 주기는 `config/pdm.yaml`의 `overview`에 있으며, **모두 임시값이다.**

"개요", "가동·에너지", "이벤트 이력"은 선택한 표시 구간의 저장 데이터로 계산한다.
배속을 쓸 때는 화면의 "시간 배속"을 `--speed`와 같게 맞춰야 시간과 전력량이 맞는다.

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
| `ga_vsd.yaml` | 기종·제어·센서 파라미터 (37 kW급 추정치, 데이터시트 값 아님) |
| `scenario.yaml` | 하루 공기 수요, 주위 온도 |
| `simulator.yaml` | 시뮬레이터 주소·포트, 배속, 난수 시드 |
| `pdm.yaml` | 수집 대상 주소·포트, 폴링 주기, DB 경로 |

## 구조

- `simulator/`: 시나리오 → 제어기 → 물리 모델 → 센서 → Modbus TCP 서버
- `pdm/`: 수집기 → SQLite → 대시보드, 운전 명령 전송(`commander.py`)
- `common/`: 설정 로딩과 레지스터 변환. 양쪽이 같은 맵 파일을 해석하기 위한 코드이며, 실행 중 데이터는 Modbus TCP로만 오간다.

## 참고

- 저장 시각(`ts`)은 수집기 PC의 실제 시각이다. 배속 ×60이면 1초 간격의 두 행 사이에 시뮬레이션 시간은 60초 흐른다.
- 시뮬레이터를 다시 시작하면 06:00, 정지 상태부터 시작한다.
