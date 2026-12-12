"""시뮬레이터 실행: uv run python -m simulator.main [--speed 60]"""

import argparse
import asyncio
import logging
import time

from common.config import load_yaml
from common.register_map import RegisterMap
from simulator.controller import State
from simulator.machine import DT, Machine
from simulator.modbus_server import RegisterServer

log = logging.getLogger("simulator")

TICK_S = 0.1  # 실제 시간 기준 갱신 주기
LOG_EVERY_S = 10.0


async def run(cfg: dict) -> None:
    machine = Machine(load_yaml("ga_vsd.yaml"), load_yaml("scenario.yaml"), cfg["seed"])

    def on_run_command(run: bool) -> None:
        log.info("[%s] 운전 명령 수신: %s", _clock(machine.hour), "ON" if run else "OFF")
        machine.controller.set_run(run)

    server = RegisterServer(
        RegisterMap.load(), cfg["host"], cfg["port"], cfg["device_id"], on_run_command
    )
    server.update(machine.read_sensors())
    await server.start()
    log.info("Modbus TCP %s:%s, 배속 x%g", cfg["host"], cfg["port"], cfg["speed"])

    last = time.monotonic()
    next_log = last
    pending = 0.0  # 아직 진행하지 않은 시뮬레이션 시간
    state = None
    try:
        while True:
            now = time.monotonic()
            # PC 절전 등으로 오래 멈췄다면 밀린 시간은 1초분까지만 따라잡는다.
            pending += min(now - last, 1.0) * cfg["speed"]
            last = now
            stepped = False
            while pending >= DT:
                machine.step()
                pending -= DT
                stepped = True
                if machine.controller.state is not state:
                    state = machine.controller.state
                    log.info("[%s] 상태 -> %s", _clock(machine.hour), State(state).name)
            if stepped:
                server.update(machine.read_sensors())
            if now >= next_log:
                next_log = now + LOG_EVERY_S
                v = machine.true_values()
                log.info(
                    "[%s] 수요 %.2f 토출 %.2f m³/min | %.2f bar | %4.0f rpm | %.1f kW | 출구 %.1f °C",
                    _clock(machine.hour), machine.demand, v["fad"], v["discharge_pressure"],
                    v["motor_speed"], v["power"], v["element_outlet_temp"],
                )
            await asyncio.sleep(TICK_S)
    finally:
        await server.stop()


def _clock(hour: float) -> str:
    minutes = int(hour * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main() -> None:
    cfg = load_yaml("simulator.yaml")
    parser = argparse.ArgumentParser(description="가짜 GA VSD 시뮬레이터")
    parser.add_argument("--speed", type=float, help="시간 배속 (예: 60 → 하루가 24분)")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    cfg |= {k: v for k, v in vars(args).items() if v is not None}
    if cfg["speed"] <= 0:
        parser.error("--speed는 0보다 커야 합니다")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        asyncio.run(run(cfg))
    except KeyboardInterrupt:
        log.info("종료")


if __name__ == "__main__":
    main()
