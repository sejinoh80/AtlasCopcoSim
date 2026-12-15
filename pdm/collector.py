"""Modbus TCP 수집기: uv run python -m pdm.collector [--database data/runs/시험.sqlite]

시뮬레이터든 실물 GA든 레지스터 맵만 맞으면 같은 코드로 동작한다.
"""

import argparse
import logging
import time

from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException

from common.config import ROOT, load_yaml
from common.register_map import RegisterMap
from pdm.storage import Storage

log = logging.getLogger("collector")


def to_record(regmap: RegisterMap, words: dict[int, int]) -> dict[str, float]:
    """읽은 레지스터 워드 -> 저장할 측정값 한 행.

    학습 데이터 생성기(datagen)도 이 함수로 저장값을 만든다. 실물 연결 때 센서 고장값 처리 같은
    변환이 늘어나면 여기에 넣어야 두 경로의 데이터가 같게 유지된다 (tests/test_datagen.py가 확인).
    """
    return regmap.decode(words)


class Collector:
    def __init__(self, regmap: RegisterMap, host: str, port: int, device_id: int, timeout_s: float):
        self._regmap = regmap
        self._device_id = device_id
        self._client = ModbusTcpClient(host, port=port, timeout=timeout_s, retries=0)

    def poll(self) -> dict[str, float]:
        """전체 신호를 한 번 읽는다. 통신이 안 되면 ConnectionError."""
        try:
            if not self._client.connected and not self._client.connect():
                raise ConnectionError("연결할 수 없음")
            words: dict[int, int] = {}
            for start, count in self._regmap.blocks():
                rsp = self._client.read_holding_registers(
                    start, count=count, device_id=self._device_id
                )
                if rsp.isError():
                    raise ConnectionError(f"오류 응답: {rsp}")
                words.update(enumerate(rsp.registers, start))
            return to_record(self._regmap, words)
        except (ModbusException, OSError) as exc:
            self._client.close()  # 다음 폴링에서 새로 연결
            if isinstance(exc, ConnectionError):
                raise
            raise ConnectionError(str(exc)) from exc

    def close(self) -> None:
        self._client.close()


def run(cfg: dict, time_scale: float | None = None) -> None:
    regmap = RegisterMap.load()
    storage = Storage(ROOT / cfg["database"], [r.name for r in regmap.registers], time_scale)
    collector = Collector(regmap, **cfg["modbus"])
    interval = cfg["poll_interval_s"]
    connected = None
    next_poll = time.monotonic()
    log.info("수집 시작: %s:%s → %s", cfg["modbus"]["host"], cfg["modbus"]["port"], cfg["database"])
    try:
        while True:
            try:
                values = collector.poll()
            except ConnectionError as exc:
                if connected is not False:
                    log.warning("통신 끊김, 재시도 중: %s", exc)
                connected = False
            else:
                if not connected:
                    log.info("통신 연결됨")
                connected = True
                storage.write(time.time(), values)
            # 처리 시간이 쌓이지 않도록 고정 주기를 유지하고, 놓친 주기는 건너뛴다.
            next_poll = max(next_poll + interval, time.monotonic())
            time.sleep(max(next_poll - time.monotonic(), 0))
    finally:
        collector.close()
        storage.close()


def main() -> None:
    cfg = load_yaml("pdm.yaml")
    parser = argparse.ArgumentParser(description="Modbus TCP 수집기")
    parser.add_argument("--database", help="저장할 DB 파일. 생략하면 config/pdm.yaml의 database")
    parser.add_argument("--time-scale", type=float, help="DB에 남길 시간 배속 (시뮬레이터의 --speed)")
    args = parser.parse_args()
    if args.database:
        cfg["database"] = args.database
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("pymodbus").setLevel(logging.CRITICAL)
    try:
        run(cfg, args.time_scale)
    except KeyboardInterrupt:
        log.info("종료")


if __name__ == "__main__":
    main()
