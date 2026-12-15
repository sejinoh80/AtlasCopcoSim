import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from common.config import ROOT, load_yaml
import launcher
from launcher import build_commands, parse_args, supervise

SLEEPER = "import time\nprint('ready')\ntry:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n    print('bye')"


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_speed_reaches_simulator_and_dashboard():
    commands = build_commands(parse_args(["--speed", "60", "--faults", "cooler", "--seed", "7"]))
    assert list(commands) == ["시뮬레이터", "수집기", "탐지기", "대시보드"]
    assert commands["시뮬레이터"][-6:] == ["--speed", "60", "--faults", "cooler", "--seed", "7"]
    assert commands["대시보드"][-2:] == ["--time-scale", "60"]


def test_each_run_gets_its_own_database_without_leaking_fault():
    commands = build_commands(parse_args(["--faults", "cooler"]))

    def option(name: str, flag: str) -> str:
        return commands[name][commands[name].index(flag) + 1]

    database = option("수집기", "--database")
    assert database == option("대시보드", "--database")
    assert Path(database).stem == option("시뮬레이터", "--run-id")  # 라벨 파일과 짝
    assert database == option("탐지기", "--database")
    assert option("탐지기", "--time-scale") == option("수집기", "--time-scale")
    for name in ("수집기", "탐지기", "대시보드"):  # 예지보전 쪽은 정답을 몰라야 한다
        assert "cooler" not in " ".join(commands[name])


def test_unit_reaches_only_simulator():
    commands = build_commands(parse_args(["--unit", "3"]))
    assert commands["시뮬레이터"][-2:] == ["--unit", "3"]
    for name in ("수집기", "탐지기", "대시보드"):
        assert "--unit" not in commands[name]
    for bad in (["--unit", "-1"], ["--no-sim", "--unit", "1"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_default_speed_comes_from_simulator_config():
    commands = build_commands(parse_args([]))
    assert commands["대시보드"][-1] == f"{load_yaml('simulator.yaml')['speed']:g}"


def test_detector_needs_model_file(monkeypatch):
    monkeypatch.setattr(launcher, "model_available", lambda: False)
    assert "탐지기" not in build_commands(parse_args([]))


def test_default_model_is_in_repository():
    assert launcher.model_available()  # config/pdm.yaml의 anomaly_model (models/, git에 포함)


def test_without_simulator_dashboard_keeps_its_own_time_scale():
    commands = build_commands(parse_args(["--no-sim"]))
    assert list(commands) == ["수집기", "탐지기", "대시보드"]
    for command in commands.values():  # 실물 GA는 설정 파일의 DB에 이어서 쌓는다
        assert "--time-scale" not in command and "--database" not in command


@pytest.mark.parametrize(
    "argv",
    [
        ["--no-sim", "--speed", "60"], ["--no-sim", "--faults", "cooler"], ["--no-sim", "--seed", "0"],
        ["--speed", "0"], ["--seed", "-1"],
    ],
)
def test_bad_arguments(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_stop_ends_every_process_gracefully(capfd):
    stop = threading.Event()
    threading.Timer(1.5, stop.set).start()
    assert supervise({"a": py(SLEEPER), "b": py(SLEEPER)}, stop) == 0
    out = capfd.readouterr().out
    for line in ("[a] ready", "[b] ready", "[a] bye", "[b] bye"):
        assert line in out
    assert out.index("[b] bye") < out.index("[a] bye")  # 실행의 역순


def test_one_failure_stops_the_rest(capfd):
    failing = py("import sys, time; time.sleep(1); print('포트 사용 중'); sys.exit(3)")
    started = time.time()
    assert supervise({"a": py(SLEEPER), "b": failing}, threading.Event()) == 1
    assert time.time() - started < 10
    out = capfd.readouterr().out
    assert "[b] 포트 사용 중" in out and "[a] bye" in out
    assert "b 멈춤 (종료 코드 3)" in out


def start_launcher(child: str, **kwargs) -> subprocess.Popen:
    """child 코드만 자식으로 띄우는 실행기. 자식이 'ready'를 출력할 때까지 기다린다."""
    code = (
        "import launcher, sys\n"
        f"launcher.build_commands = lambda args: {{'a': [sys.executable, '-c', {child!r}]}}\n"
        "sys.argv = ['launcher']\nlauncher.main()"
    )
    p = subprocess.Popen(
        py(code), cwd=ROOT, stdout=subprocess.PIPE, text=True, encoding="utf-8", **kwargs
    )
    for line in p.stdout:
        if "ready" in line:
            break
    return p


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_signals_stop_children(sig):
    """실행기가 신호를 받으면 자식도 남지 않는다."""
    p = start_launcher(SLEEPER)
    p.send_signal(sig)
    out, _ = p.communicate(timeout=15)
    assert p.returncode == 0
    assert "[a] bye" in out


def test_closed_output_still_stops_children(tmp_path):
    """터미널이 닫히거나 `| tee`가 먼저 끝나도 자식은 정상 종료된다."""
    marker = tmp_path / "done"
    child = SLEEPER + f"\n    open({str(marker)!r}, 'w').close()"
    p = start_launcher(child, stderr=subprocess.PIPE)
    p.stdout.close()
    p.send_signal(signal.SIGINT)
    assert p.wait(15) == 0
    assert marker.exists()
    assert p.stderr.read() == ""
    p.stderr.close()
