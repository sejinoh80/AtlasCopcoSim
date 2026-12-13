import asyncio
import threading
import time

import pytest
from pymodbus.client import ModbusTcpClient

from common.config import load_yaml
from common.fault_panel import FaultPanel
from common.register_map import RegisterMap
from pdm.collector import Collector
from pdm.fault_test import FaultState, FaultTest
from pdm.views.fault_test import real_duration
from simulator.main import run as run_simulator
from simulator.modbus_server import RegisterDevice, RegisterServer
from tests.test_pipeline import compressor_server, free_port
from tests.test_register_map import VALUES

PANEL = FaultPanel.load()


def config(port: int, allow: bool = True) -> dict:
    return {
        "modbus": {"host": "127.0.0.1", "port": port, "device_id": 1, "timeout_s": 1.0},
        "allow_fault_test": allow,
    }


@pytest.fixture
def simulator(tmp_path):
    """실제 시뮬레이터 실행 루프. (포트, 라벨 폴더)"""
    port = free_port()
    cfg = load_yaml("simulator.yaml") | {
        "port": port, "speed": 60, "faults": "normal", "label_dir": str(tmp_path)
    }
    loop = asyncio.new_event_loop()
    task = loop.create_task(run_simulator(cfg))

    def target():
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass

    thread = threading.Thread(target=target)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline:
        with ModbusTcpClient("127.0.0.1", port=port, timeout=0.2, retries=0) as client:
            if client.connected:
                break
        time.sleep(0.05)
    yield port, tmp_path
    loop.call_soon_threadsafe(task.cancel)
    thread.join(10)
    loop.close()


def test_switch_faults_on_running_simulator(simulator):
    port, labels = simulator
    test = FaultTest(PANEL, config(port))
    assert set(test.read().values()) == {FaultState(False, 0.0)}

    test.start("bearing", 1)
    test.start("cooler", 3)
    states = test.read()
    assert states["bearing"] == FaultState(True, 1.0)
    assert states["cooler"].active and states["cooler"].severity < 0.1

    test.clear("bearing")
    assert test.read()["bearing"] == FaultState(False, 0.0)
    with pytest.raises(ConnectionError):  # 없는 속도
        test.start("oil", 9)
    with pytest.raises(ConnectionError):  # 알람이 아닐 때의 리셋
        test.reset_alarm()

    # 수집기가 읽는 컴프레서 장치에는 고장 시험 값이 섞이지 않는다
    regmap = RegisterMap.load()
    collector = Collector(regmap, "127.0.0.1", port, 1, 1.0)
    assert set(collector.poll()) == set(regmap.by_name)
    collector.close()

    time.sleep(0.3)  # 라벨은 다음 갱신 주기에 기록된다
    text = next(labels.glob("*.csv")).read_text("utf-8")
    for expected in ("fault_start,bearing,1.0000", "fault_start,cooler,", "fault_clear,bearing,1.0000"):
        assert expected in text


def test_refuses_when_not_allowed_or_not_simulator():
    """설정이 꺼져 있거나 상대가 실물 GA이면 아무것도 쓰지 않는다."""
    port, written = free_port(), []
    with pytest.raises(PermissionError):
        FaultTest(PANEL, config(port, allow=False)).start("cooler", 1)
    with pytest.raises(ConnectionError):
        FaultTest(PANEL, config(port)).start("cooler", 1)

    async def refused(server, reason):
        await server.start()
        with pytest.raises(PermissionError, match=reason):
            await asyncio.to_thread(FaultTest(PANEL, config(port)).start, "cooler", 1)
        await server.stop()

    async def without_fault_device():
        _, server = compressor_server(RegisterMap.load(), port, VALUES, written.append)
        await refused(server, "지원하지 않는")

    async def same_addresses_but_wrong_signature():
        device = RegisterDevice(
            PANEL.regmap, PANEL.device_id, {"cooler": (range(10), written.append)}
        )
        device.update({name: 1 for name in PANEL.regmap.by_name})
        await refused(RegisterServer([device], "127.0.0.1", port), "시뮬레이터가 아님")

    asyncio.run(without_fault_device())
    asyncio.run(same_addresses_but_wrong_signature())
    assert written == []


@pytest.mark.parametrize(
    "hours, scale, text", [(1, 60, "1분"), (72, 60, "72분"), (72, 1, "72시간"), (1, 3600, "1초")]
)
def test_real_duration(hours, scale, text):
    assert real_duration(hours, scale) == text
