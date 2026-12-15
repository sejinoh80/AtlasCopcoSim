"""한 번에 실행: uv run python -m launcher [--speed 60] [--faults cooler] [--seed 1] [--unit 3] [--no-sim]

시뮬레이터, 수집기, 탐지기(이상탐지), 대시보드를 각각 별도 프로세스로 띄우고 로그를 한 터미널에 모은다.
프로세스끼리는 여전히 Modbus TCP로만 통신한다.

시뮬레이터를 띄울 때는 실행마다 측정 DB를 새로 만든다. 실행 번호(시작 시각)가 같은 라벨 파일과 짝이다.
DB 쪽에는 정답이 새지 않도록 고장 시나리오 이름과 개체 번호를 넘기지 않는다.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime

from common.config import ROOT, load_yaml

RUN_DIR = "data/runs"  # 실행별 측정 DB
POLL_S = 0.2
# 기본은 Ctrl+C와 같은 SIGINT (정답 라벨의 run_end 기록 등 마무리를 한다).
# Streamlit은 시작 도중 SIGINT를 받으면 긴 오류를 출력하므로 SIGTERM으로 끝낸다.
STOP_SIGNALS = {"대시보드": signal.SIGTERM}
STOP_TIMEOUT_S = 8.0  # 정상 종료를 기다리는 시간. 넘으면 강제 종료한다.


def model_available() -> bool:
    """config/pdm.yaml의 이상탐지 모델 파일이 있는가. 없으면 탐지기 없이 띄운다."""
    model = load_yaml("pdm.yaml").get("anomaly_model")
    return bool(model) and (ROOT / model).exists()


def build_commands(args: argparse.Namespace) -> dict[str, list[str]]:
    """{이름: 명령} 실행 순서대로."""
    simulator = [sys.executable, "-m", "simulator.main"]
    dashboard = [
        sys.executable, "-m", "streamlit", "run", "pdm/dashboard.py",
        "--server.showEmailPrompt", "false",  # 처음 쓰는 PC에서 입력을 기다리며 멈추지 않게
    ]
    collector = [sys.executable, "-m", "pdm.collector"]
    detector = [sys.executable, "-m", "pdm.detector"]
    commands = {}
    if not args.no_sim:
        speed = load_yaml("simulator.yaml")["speed"] if args.speed is None else args.speed
        run_id = f"{datetime.now():%Y%m%d_%H%M%S}"
        database = f"{RUN_DIR}/{run_id}.sqlite"
        simulator += ["--run-id", run_id, "--speed", f"{speed:g}"]
        if args.faults:
            simulator += ["--faults", args.faults]
        if args.seed is not None:
            simulator += ["--seed", str(args.seed)]
        if args.unit is not None:
            simulator += ["--unit", str(args.unit)]
        collector += ["--database", database, "--time-scale", f"{speed:g}"]
        detector += ["--database", database, "--time-scale", f"{speed:g}"]
        dashboard += ["--", "--database", database, "--time-scale", f"{speed:g}"]
        commands["시뮬레이터"] = simulator
    commands["수집기"] = collector
    if model_available():
        commands["탐지기"] = detector
    commands["대시보드"] = dashboard
    return commands


def _say(name: str, text: str) -> None:
    try:
        sys.stdout.write(f"[{name}] {text}\n")
        sys.stdout.flush()
    except OSError:  # 터미널을 닫았거나 `| tee`가 먼저 끝남. 종료 처리는 계속해야 한다.
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115


def _pump(name: str, process: subprocess.Popen) -> None:
    for line in process.stdout:
        if line.strip():
            _say(name, line.rstrip())


def _stop(name: str, process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(STOP_SIGNALS.get(name, signal.SIGINT))
    try:
        process.wait(STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def supervise(commands: dict[str, list[str]], stop: threading.Event) -> int:
    """모두 실행하고 stop이 켜질 때까지 지켜본다. 하나라도 죽으면 나머지도 끝내고 1을 돌려준다."""
    env = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    running: dict[str, subprocess.Popen] = {}
    pumps = []
    code = 0
    try:
        for name, command in commands.items():
            # 새 세션으로 띄워 Ctrl+C가 자식에게 직접 가지 않게 하고, 종료 순서는 여기서 정한다.
            process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", start_new_session=True,
            )
            running[name] = process
            pumps.append(threading.Thread(target=_pump, args=(name, process), daemon=True))
            pumps[-1].start()
        while not stop.wait(POLL_S):
            dead = [(name, p.returncode) for name, p in running.items() if p.poll() is not None]
            if dead:
                code = 1
                break
    finally:
        for name, process in reversed(running.items()):  # 실행의 역순
            _stop(name, process)
        for pump in pumps:
            pump.join(2)
    if code:
        for name, returncode in dead:
            _say("실행기", f"{name} 멈춤 (종료 코드 {returncode}). 나머지도 종료했습니다. 위 로그를 확인하세요.")
    else:
        _say("실행기", "모두 종료했습니다.")
    return code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="시뮬레이터 + 수집기 + 대시보드 한 번에 실행")
    parser.add_argument("--speed", type=float, help="시간 배속. 대시보드의 시간 배속에도 적용된다")
    parser.add_argument(
        "--faults", choices=load_yaml("faults.yaml")["scenarios"], help="고장 시나리오 (config/faults.yaml)"
    )
    parser.add_argument("--seed", type=int, help="난수 시드. 수요 변동, 센서 잡음, 고장 진행이 달라진다")
    parser.add_argument("--unit", type=int, help="개체 번호. 번호마다 조금씩 다른 기계 (config/variation.yaml)")
    parser.add_argument(
        "--no-sim", action="store_true", help="시뮬레이터 없이 수집기와 대시보드만 (실물 GA 연결용)"
    )
    args = parser.parse_args(argv)
    if args.no_sim and (
        args.speed is not None or args.faults or args.seed is not None or args.unit is not None
    ):
        parser.error("--speed, --faults, --seed, --unit은 시뮬레이터용이라 --no-sim과 함께 쓸 수 없습니다")
    if args.speed is not None and args.speed <= 0:
        parser.error("--speed는 0보다 커야 합니다")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed는 0 이상이어야 합니다")
    if args.unit is not None and args.unit < 0:
        parser.error("--unit은 0 이상이어야 합니다")
    return args


def main() -> None:
    commands = build_commands(parse_args())
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # Ctrl+C, kill, 터미널 닫기
        signal.signal(sig, lambda *_: stop.set())
    if "탐지기" not in commands:
        _say("실행기", "이상탐지 모델 파일이 없어 탐지기를 띄우지 않습니다 (config/pdm.yaml의 anomaly_model).")
    _say("실행기", f"{', '.join(commands)} 실행. 끝내려면 Ctrl+C")
    sys.exit(supervise(commands, stop))


if __name__ == "__main__":
    main()
