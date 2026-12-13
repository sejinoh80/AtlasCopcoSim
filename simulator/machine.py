"""시나리오 + 고장 주입기 + 제어기 + 물리 모델 + 센서를 묶은 가짜 GA VSD 한 대."""

import numpy as np

from simulator.controller import Controller
from simulator.faults import FaultInjector
from simulator.physics import Compressor
from simulator.scenario import Scenario

DT = 1.0  # 물리 모델 스텝 [s]


class Machine:
    def __init__(
        self, machine_cfg: dict, scenario_cfg: dict, seed: int | None = None,
        faults: FaultInjector | None = None,
    ):
        # 수요 잡음과 센서 잡음의 난수열을 분리해 서로 영향을 주지 않게 한다.
        demand_seed, sensor_seed = np.random.SeedSequence(seed).spawn(2)
        self.scenario = Scenario(scenario_cfg, np.random.default_rng(demand_seed))
        self._rng = np.random.default_rng(sensor_seed)
        self._sensors = machine_cfg["sensors"]
        m = machine_cfg["machine"]
        self.compressor = Compressor(machine_cfg, self.scenario.ambient(self.scenario.hour(0)))
        self.controller = Controller(
            machine_cfg["controller"], m["min_speed_rpm"], m["max_speed_rpm"]
        )
        self.faults = faults
        self.t = 0.0
        self.demand = 0.0
        self.ambient = 0.0

    @property
    def hour(self) -> float:
        return self.scenario.hour(self.t)

    def step(self) -> None:
        self.demand, self.ambient = self.scenario.step(self.t, DT)
        s = self.compressor.state
        if self.faults:
            self.compressor.wear = self.faults.step(self.t, s.speed > 0, DT)
        cmd = self.controller.step(s.net_pressure, s.element_temp, s.oil_temp, DT)
        self.compressor.step(cmd, self.demand, self.ambient, DT)
        self.t += DT

    def true_values(self) -> dict[str, float]:
        return self.compressor.signals() | {
            "state": int(self.controller.state),
            "pressure_setpoint": self.controller.setpoint,
            "fault_code": self.controller.fault,
        }

    def read_sensors(self) -> dict[str, float]:
        """잡음과 분해능을 반영한 측정값. 참값이 0인 신호(정지 중 회전수 등)는 0으로 읽힌다."""
        values = self.true_values()
        for name, spec in self._sensors.items():
            if values[name] != 0:
                noisy = values[name] + self._rng.normal(0, spec["noise"])
                values[name] = round(noisy / spec["resolution"]) * spec["resolution"]
        return values
