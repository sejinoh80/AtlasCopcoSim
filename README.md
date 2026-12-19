<p align="center">
  <a href="docs/architecture.md">
    <img src="docs/architecture.svg" width="720"
         alt="AtlasCopcoSim 아키텍처: GA 75 VSD+와 컨트롤러 Elektronikon을 흉내 낸 시뮬레이터가 게이트웨이와 Modbus TCP를 거쳐 예지보전 시스템의 수집기·탐지기·대시보드와 연결된 구조">
  </a>
</p>

<h3 align="center">AtlasCopcoSim: GA VSD 컴프레서 시뮬레이터</h3>

<p align="center">
| <a href="docs/dashboard.md"><b>대시보드</b></a>
| <a href="docs/architecture.md"><b>아키텍처</b></a>
| <a href="docs/faults.md"><b>고장 주입</b></a>
| <a href="docs/anomaly.md"><b>이상탐지</b></a>
| <a href="docs/rul.md"><b>RUL</b></a>
| <a href="docs/dataset.md"><b>데이터셋 v1</b></a>
| <a href="docs/compare.md"><b>모델 비교</b></a>
| <a href="CLAUDE.md"><b>설계 배경</b></a>
| <a href="docs/summary.md"><b>12/19일 요약</b></a> |
</p>

---

GA 75 VSD+ 기준의 컴프레서 시뮬레이터와 예지보전(PdM) 파이프라인이다. 시뮬레이터와 예지보전 시스템은 Modbus TCP로만 연결되므로,
나중에 시뮬레이터 자리에 실물 GA를 연결해도 예지보전 쪽 코드를 그대로 쓰는 것이 목표다.

정상 운전, 고장 주입, 이상탐지·RUL(잔여 수명) 모델, 대시보드, 모델 비교까지 마쳤다. 실물 GA 연결은 아트라스콥코의 협조나 실물 접근이 생기면 할 미래 작업이다.
시뮬레이터 시험에서 이상탐지는 처음 보는 기계의 고장을 90% 이상 잡는다. 잔여 수명은 참고용이며, 쿨러 오염은 탐지만 한다.
성능, 한계, 실물 연결 순서는 [12/19일 요약](docs/summary.md), 단계별 기록은 [CLAUDE.md](CLAUDE.md)의 "진행 상황" 참고.

## 문서

| 문서 | 내용 |
|---|---|
| [대시보드](docs/dashboard.md) | 화면 캡처, 화면별 내용, 지표 정의 |
| [아키텍처와 코드 구조](docs/architecture.md) | 구성도 설명, 실물 GA 연결 방법, 설정 파일, 폴더 구조 |
| [고장 주입](docs/faults.md) | 고장 시험 화면, `--faults` 시나리오, 정답 라벨, 여러 대의 가짜 GA(`--unit`) |
| [학습 데이터, 채점, 이상탐지](docs/anomaly.md) | 학습 데이터 일괄 생성, 채점 지표, 정상 거동 모델링(NBM), 실시간 탐지기 |
| [정식 데이터셋 v1](docs/dataset.md) | 7단계 모델 비교용 데이터의 구성, 공장 환경 변동, 쓰는 규칙 |
| [RUL (잔여 수명)](docs/rul.md) | 모델 방식 결정과 계획, 건강 지표와 열화 추세 extrapolation, RUL 채점 지표, 결과 |
| [모델 비교 (7단계)](docs/compare.md) | 지금 쓰는 모델(`nbm`, `rul`)과 다른 전통 머신러닝·딥러닝 모델의 비교 규칙과 결과 |
| [설계 배경 (CLAUDE.md)](CLAUDE.md) | 프로젝트 목표, 결정 사항, 진행 상황, 개발 원칙 |
| [12/19일 요약](docs/summary.md) | 최종 성능, 한계, 실물 연결을 시작할 때의 순서 |
| [아트라스콥코 자료 요청서](docs/atlas_copco_request.md) | 시뮬레이터 보완에 필요한 정보와 데이터 목록, 회신 양식 |

## 설치

Linux, WSL(Windows), macOS에서 쓴다. Windows에서는 WSL의 Ubuntu 터미널에서 아래를 그대로 실행한다.
필요한 것은 git과 [uv](https://docs.astral.sh/uv/)뿐이다. Python 3.12와 패키지는 uv가 프로젝트 폴더 안(`.venv/`)에 설치하므로
따로 설치하지 않아도 되고, PC에 있는 다른 Python에 영향을 주지 않는다.

1. uv 설치 (처음 한 번). 설치 후 터미널을 다시 열어 `uv --version`이 나오는지 확인한다.

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. 저장소 받기

   ```bash
   git clone https://github.com/sejinoh80/AtlasCopcoSim.git
   cd AtlasCopcoSim
   ```

3. Python과 패키지 설치. `uv.lock`에 적힌 버전 그대로 설치한다.

   ```bash
   uv sync
   ```

4. 확인 (1분 안팎). 모두 `passed`면 설치가 끝난 것이다.

   ```bash
   uv run pytest
   ```

- 이상탐지·RUL 모델(`models/nbm_v3.json`, `models/rul_v5.json`)은 저장소에 들어 있어 바로 쓸 수 있다. 학습 데이터(`data/`)는 저장소에 없으며,
  모델을 다시 학습하거나 채점할 때만 만든다 ([학습 데이터, 채점, 이상탐지](docs/anomaly.md) 참고).
- 나중에 코드를 새로 받으면(`git pull`) `uv sync`를 한 번 더 실행해 패키지를 맞춘다.

## 실행

```bash
uv run python -m launcher --speed 60     # 시뮬레이터 + 수집기 + 탐지기 + 대시보드 (x60: 하루가 24분)
```

대시보드는 http://localhost:8501 에서 연다. Ctrl+C 한 번으로 모두 끝나며, 하나가 멈추면 나머지도 함께 종료된다.
로그는 `[시뮬레이터]`, `[수집기]`, `[탐지기]`, `[대시보드]`로 구분된다.
탐지기는 `config/pdm.yaml`의 `anomaly_model` 파일(기본 `models/nbm_v3.json`)이 있을 때만 뜬다.

| 옵션 | 내용 |
|---|---|
| `--speed 60` | 시간 배속. 대시보드의 "시간 배속" 초깃값에도 적용된다. 생략하면 `config/simulator.yaml`의 값. 이상탐지와 잔여 수명을 보려면 600 이하로 쓴다 (넘으면 1초 폴링으로 10분 판정 구간을 채우지 못하며, 탐지기가 경고한다) |
| `--faults cooler` | 고장 시나리오 ([고장 주입](docs/faults.md) 참고) |
| `--seed 1` | 난수 시드. 수요 변동, 센서 잡음, 고장 진행이 달라진다. 생략하면 `config/simulator.yaml`의 값 |
| `--unit 3` | 개체 번호. 번호마다 조금씩 다른 기계가 된다 ([여러 대의 가짜 GA](docs/faults.md#여러-대의-가짜-ga---unit) 참고). 생략하면 기준 기계 |
| `--no-sim` | 수집기, 탐지기, 대시보드만 실행. 실물 GA에 연결할 때 쓴다 |

시뮬레이터를 띄우면 실행마다 측정 DB가 새로 생기고, 시작 시각이 같은 정답 라벨과 짝이 된다. 대시보드도 이번 실행의 기록만 보여준다.
`--no-sim`은 실물 GA의 기록이 이어지도록 항상 `config/pdm.yaml`의 `database`에 쌓는다.

```
data/runs/20261213_181932.sqlite            # 측정값과 시간 배속. 고장 이름은 넣지 않는다
data/labels/20261213_181932_cooler.csv      # 정답 라벨과 시드
data/labels/20261213_181932_cooler.json     # 실행 조건: 시드, 개체 번호와 뽑은 기계 값, 고장 진행 계획
```

지난 실행은 `uv run streamlit run pdm/dashboard.py -- --database data/runs/20261213_181932.sqlite`로 다시 볼 수 있다.
배속은 DB에 기록된 값이 자동으로 적용된다. 탐지기 없이 기록한 DB(학습 데이터 DB 포함)는
`uv run python -m pdm.detector --database <DB> --once`로 판정해 두면 진단 화면에 나온다.

배속을 바꿔 다시 실행했다면 열려 있던 대시보드 탭을 새로고침한다. 그대로 두면 이전 배속이 남는다.

한 번에 실행해도 넷은 별도 프로세스이고, 시뮬레이터와 예지보전 쪽은 Modbus TCP로만 통신한다. 하나만 다시 시작하거나 다른 PC에서
돌릴 때는 따로 실행한다.

```bash
uv run python -m simulator.main --speed 60     # GA VSD 시뮬레이터
uv run python -m pdm.collector                 # 1초 폴링 → data/ga.sqlite (--database로 변경)
uv run python -m pdm.detector                  # 이상탐지·RUL → 같은 DB의 anomaly_*·rul_* 표 (--database, --time-scale)
uv run streamlit run pdm/dashboard.py          # http://localhost:8501
```

제목 옆의 ON/OFF 버튼은 컴프레서만 기동·정지한다. 정지 중에도 시뮬레이터와 로깅은 계속된다.
`config/pdm.yaml`의 `allow_control`로 켜고 끄며, **실물 GA에 연결할 때는 `allow_control`과 `allow_fault_test`를 반드시 `false`로 둔다.**

