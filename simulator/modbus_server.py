"""Elektronikon 통신부 역할의 Modbus TCP 서버 (읽기 전용 홀딩 레지스터)."""

from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

from common.register_map import RegisterMap


class RegisterServer:
    """실행 중인 asyncio 루프 안에서 생성해야 한다."""

    def __init__(self, regmap: RegisterMap, host: str, port: int, device_id: int):
        self._regmap = regmap
        self._words: dict[int, int] = {}
        blocks = [
            SimData(start, values=[0] * count, datatype=DataType.REGISTERS, readonly=True)
            for start, count in regmap.blocks()
        ]
        device = SimDevice(id=device_id, simdata=blocks, action=self._on_access)
        self._server = ModbusTcpServer(device, address=(host, port))

    def update(self, values: dict[str, float]) -> None:
        self._words = self._regmap.encode(values)

    async def _on_access(self, _func, start, address, count, registers, _set_values):
        # 요청마다 최신 스냅샷을 복사하므로 한 응답 안의 값은 항상 같은 시점이다.
        for offset in range(address, address + count):
            registers[offset - start] = self._words.get(offset, 0)
        return None

    async def start(self) -> None:
        await self._server.serve_forever(background=True)

    async def stop(self) -> None:
        await self._server.shutdown()
