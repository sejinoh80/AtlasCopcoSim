"""시나리오 + 고장 주입기 + 제어기 + 물리 모델 + 센서를 묶은 가짜 GA VSD 한 대."""

import numpy as np

from common.config import load_yaml
from simulator.controller import Controller
from simulator.faults import FaultInjector
from simulator.physics import Compressor
from simulator.scenario import Scenario
from simulator.variation import make_site, make_unit

DT = 1.0  # 물리 모델 스텝 [s]


def run_streams(seed: int | None) -> list[np.random.SeedSequence]:
    """실행 시드에서 나눈 난수열: [수요 변동, 센서 잡음, 고장 진행, 생산량·날씨]. 서로 영향을 주지 않는다.

    뒤에 더한 난수열은 앞의 것을 바꾸지 않는다 (SeedSequence.spawn은 순서대로 같은 자식을 만든다).
    """
    return np.random.SeedSequence(seed).spawn(4)


CONFIG_FILES = ("ga_vsd", "variation", "scenario", "faults")


def load_configs() -> dict[str, dict]:
    """기계 한 대를 만드는 데 필요한 설정 파일들. {이름: 내용}"""
    return {name: load_yaml(f"{name}.yaml") for name in CONFIG_FILES}


class Machine:
    def __init__(
        self, machine_cfg: dict, scenario_cfg: dict, seed: int | None = None,
        faults: FaultInjector | None = None,
    ):
        demand_seed, sensor_seed, _, slow_seed = run_streams(seed)
        self.scenario = Scenario(
            scenario_cfg, np.random.default_rng(demand_seed), np.random.default_rng(slow_seed)
        )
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
        """잡음, 치우침, 분해능을 반영한 측정값. 참값이 0인 신호(정지 중 회전수 등)는 0으로 읽힌다."""
        values = self.true_values()
        for name, spec in self._sensors.items():
            if values[name] != 0:
                noisy = values[name] + spec.get("offset", 0.0) + self._rng.normal(0, spec["noise"])
                values[name] = round(noisy / spec["resolution"]) * spec["resolution"]
        return values


def create_machine(
    fault_scenario: str, seed: int | None, unit: int | None, configs: dict[str, dict] | None = None,
) -> tuple[Machine, dict]:
    """설정 파일대로 가짜 GA 한 대를 만든다. (기계, 정답 기록용 실행 조건)

    실시간 시뮬레이터와 학습 데이터 생성기가 함께 써서, 같은 시드와 개체 번호면 같은 기계가 된다.
    """
    c = configs or load_configs()
    machine_cfg, unit_info = make_unit(c["ga_vsd"], c["variation"], unit)
    scenario_cfg, site = make_site(c["scenario"], c["variation"], unit)
    fault_rng = np.random.default_rng(run_streams(seed)[2])
    faults = FaultInjector(c["faults"], fault_scenario, fault_rng)
    machine = Machine(machine_cfg, scenario_cfg, seed, faults)
    return machine, unit_info | {"site": site, "faults": faults.plan_dict(), "after_full": faults.after_full}
