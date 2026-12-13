"""Modbus TCP 서버. 측정값은 읽기 전용이고 명령 레지스터만 쓸 수 있다.

장치 하나가 Elektronikon 통신부(컴프레서)에 해당하고, 고장 시험용 가상 장치는 번호로 구분한다.
"""

from collections.abc import Callable, Collection

from pymodbus.constants import ExcCodes
from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

from common.register_map import RegisterMap

# 명령 이름: (허용하는 값, 처리 함수). 처리 함수가 False를 돌려주면 거부로 응답한다.
Commands = dict[str, tuple[Collection[int], Callable[[int], bool | None]]]


class RegisterDevice:
    """레지스터 맵 하나를 제공하는 Modbus 장치. initial은 쓰기 전 명령 레지스터의 값."""

    def __init__(self, regmap: RegisterMap, device_id: int, commands: Commands, initial: int = 0):
        self._regmap = regmap
        self._commands = {regmap.commands[name].offset: c for name, c in commands.items()}
        self._words: dict[int, int] = {}
        blocks = [
            SimData(start, values=[0] * count, datatype=DataType.REGISTERS, readonly=True)
            for start, count in regmap.blocks()
        ]
        blocks += [
            SimData(offset, values=[initial], datatype=DataType.REGISTERS)
            for offset in self._commands
        ]
        self.sim_device = SimDevice(id=device_id, simdata=blocks, action=self._on_access)

    def update(self, values: dict[str, float]) -> None:
        self._words = self._regmap.encode(values)

    async def _on_access(self, _func, start, address, count, registers, set_values):
        if set_values:  # 읽기 전용 주소에 대한 쓰기는 여기까지 오지 않고 거부된다
            if len(set_values) != 1 or address not in self._commands:
                return ExcCodes.ILLEGAL_ADDRESS
            allowed, handler = self._commands[address]
            if set_values[0] not in allowed:
                return ExcCodes.ILLEGAL_VALUE
            return ExcCodes.DEVICE_BUSY if handler(set_values[0]) is False else None
        # 요청마다 최신 스냅샷을 복사하므로 한 응답 안의 값은 항상 같은 시점이다.
        for offset in range(address, address + count):
            if offset not in self._commands:
                registers[offset - start] = self._words.get(offset, 0)
        return None


class RegisterServer:
    """실행 중인 asyncio 루프 안에서 생성해야 한다."""

    def __init__(self, devices: list[RegisterDevice], host: str, port: int):
        self._server = ModbusTcpServer([d.sim_device for d in devices], address=(host, port))

    async def start(self) -> None:
        await self._server.serve_forever(background=True)

    async def stop(self) -> None:
        await self._server.shutdown()
