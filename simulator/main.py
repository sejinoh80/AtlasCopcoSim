"""시뮬레이터 실행: uv run python -m simulator.main [--speed 60] [--faults cooler] [--seed 1] [--unit 3]"""

import argparse
import asyncio
import logging
import time
from functools import partial

from common.config import ROOT, load_yaml
from common.fault_panel import ALARM_RESET, FaultPanel
from common.register_map import RegisterMap
from simulator.controller import FAULT_WARN_ELEMENT_TEMP, State
from simulator.faults import FaultInjector
from simulator.labels import LabelLog
from simulator.machine import DT, create_machine
from simulator.modbus_server import RegisterDevice, RegisterServer

log = logging.getLogger("simulator")

TICK_S = 0.1  # 실제 시간 기준 갱신 주기
LOG_EVERY_S = 10.0


async def run(cfg: dict) -> None:
    machine, conditions = create_machine(cfg["faults"], cfg["seed"], cfg["unit"])
    faults = machine.faults
    panel = FaultPanel.load()

    def on_run_command(value: int) -> None:
        log.info("[%s] 운전 명령 수신: %s", _clock(machine.hour), "ON" if value else "OFF")
        machine.controller.set_run(bool(value))

    def on_fault_command(name: str, value: int) -> None:
        if value:
            pace = panel.paces[value]
            log.info("[%s] 고장 주입: %s (%s)", _clock(machine.hour), panel.faults[name], pace.label)
            faults.start(name, pace.hours * 3600)
        else:
            log.info("[%s] 고장 해제: %s", _clock(machine.hour), panel.faults[name])
            faults.clear(name)
        fault_device.update(fault_status(panel, faults))  # 바로 다시 읽어도 반영되어 있게

    def on_alarm_reset(_value: int) -> bool:
        done = machine.controller.reset_alarm(machine.compressor.state.element_temp)
        log.info("[%s] 알람 리셋 %s", _clock(machine.hour), "완료" if done else "거부")
        return done

    compressor = RegisterDevice(
        RegisterMap.load(), cfg["device_id"], {"run_command": ((0, 1), on_run_command)},
        initial=1,  # 전원을 켜면 자동 기동한다
    )
    fault_device = RegisterDevice(
        panel.regmap, panel.device_id,
        {name: ((0, *panel.paces), partial(on_fault_command, name)) for name in panel.faults}
        | {ALARM_RESET: ((1,), on_alarm_reset)},
    )
    compressor.update(machine.read_sensors())
    fault_device.update(fault_status(panel, faults))
    server = RegisterServer([compressor, fault_device], cfg["host"], cfg["port"])
    try:
        await server.start()
    except RuntimeError as exc:
        raise SystemExit(
            f"{cfg['host']}:{cfg['port']}을 열 수 없습니다. 이미 실행 중인 시뮬레이터가 있는지 확인하세요."
        ) from exc
    log.info("Modbus TCP %s:%s, 배속 x%g", cfg["host"], cfg["port"], cfg["speed"])
    labels = LabelLog(
        ROOT / cfg["label_dir"], faults.scenario, time.time(), cfg["seed"], cfg.get("run_id"),
        conditions,
    )
    log.info(
        "고장 시나리오 %s, 시드 %s, 개체 %s, 정답 라벨 %s", faults.scenario, cfg["seed"],
        "기준 기계" if cfg["unit"] is None else cfg["unit"], labels.path,
    )

    last = time.monotonic()
    next_log = last
    pending = 0.0  # 아직 진행하지 않은 시뮬레이션 시간
    state = None
    warned = False  # 직전 스텝에 온도 경고 중이었나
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
                warning = machine.controller.fault == FAULT_WARN_ELEMENT_TEMP
                if warning and not warned:
                    labels.mark(time.time(), machine.t, "warning")
                warned = warning
                if machine.controller.state is not state:
                    state = machine.controller.state
                    log.info("[%s] 상태 -> %s", _clock(machine.hour), State(state).name)
                    if state is State.ALARM:
                        labels.mark(time.time(), machine.t, "trip")
            if stepped:
                compressor.update(machine.read_sensors())
                fault_device.update(fault_status(panel, faults))
            labels.write(time.time(), faults.pop_events())
            if now >= next_log:
                next_log = now + LOG_EVERY_S
                v = machine.true_values()
                log.info(
                    "[%s] 수요 %.2f 토출 %.2f m³/min | %.2f bar | %4.0f rpm | %.1f kW | 출구 %.1f °C",
                    _clock(machine.hour), machine.demand, v["fad"], v["discharge_pressure"],
                    v["motor_speed"], v["power"], v["element_outlet_temp"],
                )
                for name in filter(faults.active, panel.faults):
                    log.info("    %s 진행률 %.0f%%", panel.faults[name], faults.severity(name) * 100)
            await asyncio.sleep(TICK_S)
    finally:
        labels.write(time.time(), faults.pop_events())
        labels.close(time.time(), machine.t)
        await server.stop()


def fault_status(panel: FaultPanel, faults: FaultInjector) -> dict[str, float]:
    """고장 시험용 가상 장치의 레지스터 값."""
    values: dict[str, float] = {"signature": panel.signature}
    for name in panel.faults:
        values[f"{name}_active"] = int(faults.active(name))
        values[f"{name}_severity"] = faults.severity(name)
    return values


def _clock(hour: float) -> str:
    minutes = int(hour * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main() -> None:
    cfg = load_yaml("simulator.yaml")
    parser = argparse.ArgumentParser(description="가짜 GA VSD 시뮬레이터")
    parser.add_argument("--speed", type=float, help="시간 배속 (예: 60 → 하루가 24분)")
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--faults", choices=load_yaml("faults.yaml")["scenarios"], help="고장 시나리오 (config/faults.yaml)"
    )
    parser.add_argument("--seed", type=int, help="난수 시드. 수요 변동, 센서 잡음, 고장 진행이 달라진다")
    parser.add_argument("--unit", type=int, help="개체 번호. 번호마다 조금씩 다른 기계 (config/variation.yaml)")
    parser.add_argument("--run-id", help="라벨 파일 이름의 앞부분. 생략하면 시작 시각")
    args = parser.parse_args()
    cfg |= {k: v for k, v in vars(args).items() if v is not None}
    if cfg["speed"] <= 0:
        parser.error("--speed는 0보다 커야 합니다")
    if cfg["seed"] is not None and cfg["seed"] < 0:
        parser.error("--seed는 0 이상이어야 합니다")
    if cfg["unit"] is not None and cfg["unit"] < 0:
        parser.error("--unit은 0 이상이어야 합니다")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        asyncio.run(run(cfg))
    except KeyboardInterrupt:
        log.info("종료")


if __name__ == "__main__":
    main()
