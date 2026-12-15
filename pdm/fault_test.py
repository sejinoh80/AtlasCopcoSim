"""고장 시험: 시뮬레이터의 고장 주입기를 조작한다. 시뮬레이터 전용이며 실물 GA에는 쓰지 않는다.

여기서 읽는 고장 상태는 정답에 해당하므로 저장하거나 이상탐지에 쓰면 안 된다.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException

from common.fault_panel import ALARM_RESET, FaultPanel


@dataclass(frozen=True)
class FaultState:
    active: bool
    severity: float  # 진행률 0~1 (after_full: continue면 1을 넘을 수 있다)


class FaultTest:
    def __init__(self, panel: FaultPanel, cfg: dict):
        self._panel = panel
        self._cfg = cfg

    def read(self) -> dict[str, FaultState]:
        with self._session() as (_, values):
            return {
                name: FaultState(bool(values[f"{name}_active"]), values[f"{name}_severity"])
                for name in self._panel.faults
            }

    def start(self, fault: str, pace: int) -> None:
        self._write(fault, pace)

    def clear(self, fault: str) -> None:
        self._write(fault, 0)

    def reset_alarm(self) -> None:
        self._write(ALARM_RESET, 1)

    def _write(self, command: str, value: int) -> None:
        with self._session() as (client, _):
            rsp = client.write_register(
                self._panel.regmap.commands[command].offset, value, device_id=self._panel.device_id
            )
            if rsp.isError():
                raise ConnectionError("시뮬레이터가 명령을 거부함")

    @contextmanager
    def _session(self) -> Iterator[tuple[ModbusTcpClient, dict[str, float]]]:
        """연결하고 상대가 시뮬레이터인지 확인한 뒤 (클라이언트, 현재 값)을 넘긴다."""
        if not self._cfg.get("allow_fault_test", False):
            raise PermissionError("설정에서 고장 시험이 허용되지 않음 (allow_fault_test)")
        m = self._cfg["modbus"]
        client = ModbusTcpClient(m["host"], port=m["port"], timeout=m["timeout_s"], retries=0)
        try:
            if not client.connect():
                raise ConnectionError("시뮬레이터에 연결할 수 없음")
            words: dict[int, int] = {}
            for start, count in self._panel.regmap.blocks():
                rsp = client.read_holding_registers(
                    start, count=count, device_id=self._panel.device_id
                )
                if rsp.isError():
                    raise PermissionError("고장 시험을 지원하지 않는 장비임")
                words.update(enumerate(rsp.registers, start))
            values = self._panel.regmap.decode(words)
            if values["signature"] != self._panel.signature:
                raise PermissionError("상대가 시뮬레이터가 아님")
            yield client, values
        except ModbusException as exc:
            raise ConnectionError(str(exc)) from exc
        finally:
            client.close()
