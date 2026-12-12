import asyncio
import re
import socket

import pytest

from common.config import ROOT
from common.register_map import RegisterMap
from pdm.collector import Collector
from pdm.storage import Storage, read_since
from simulator.modbus_server import RegisterServer
from tests.test_register_map import VALUES


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_modbus_to_storage(tmp_path):
    """서버 → 실제 TCP → 수집기 → SQLite. 서버 중단과 재접속도 확인한다."""
    regmap, port = RegisterMap.load(), free_port()
    db = tmp_path / "t.sqlite"
    storage = Storage(db, [r.name for r in regmap.registers])

    async def scenario():
        collector = Collector(regmap, "127.0.0.1", port, 1, 0.5)
        with pytest.raises(ConnectionError):
            await asyncio.to_thread(collector.poll)

        server = RegisterServer(regmap, "127.0.0.1", port, 1)
        server.update(VALUES)
        await server.start()
        storage.write(1.0, await asyncio.to_thread(collector.poll))

        server.update(VALUES | {"motor_speed": 1500})
        storage.write(2.0, await asyncio.to_thread(collector.poll))

        await server.stop()
        with pytest.raises(ConnectionError):
            await asyncio.to_thread(collector.poll)

        server = RegisterServer(regmap, "127.0.0.1", port, 1)
        server.update(VALUES)
        await server.start()
        assert (await asyncio.to_thread(collector.poll)) == pytest.approx(VALUES)
        collector.close()
        await server.stop()

    asyncio.run(scenario())
    storage.close()
    df = read_since(db, 0)
    assert list(df["motor_speed"]) == [3210, 1500]
    assert list(read_since(db, 1.5)["ts"]) == [2.0]


@pytest.mark.parametrize("package, other", [("simulator", "pdm"), ("pdm", "simulator")])
def test_processes_only_share_modbus(package, other):
    for path in (ROOT / package).glob("*.py"):
        assert not re.search(rf"^\s*(from|import) {other}\b", path.read_text("utf-8"), re.M), path
