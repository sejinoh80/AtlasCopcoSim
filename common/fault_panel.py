"""고장 시험용 가상 장치(config/fault_panel.yaml)의 해석. 시뮬레이터와 대시보드가 함께 쓴다."""

from dataclasses import dataclass

from common.config import load_yaml
from common.register_map import RegisterMap

ALARM_RESET = "alarm_reset"


@dataclass(frozen=True)
class Pace:
    label: str
    hours: float  # 진행률 100%까지의 모터 운전 시간


class FaultPanel:
    def __init__(self, spec: dict):
        self.device_id: int = spec["device_id"]
        self.signature: int = spec["signature"]
        self.regmap = RegisterMap(spec)
        self.paces = {code: Pace(**p) for code, p in spec["paces"].items()}
        if 0 in self.paces:
            raise ValueError("paces의 0번은 고장 해제용이라 쓸 수 없음")
        self.faults = {  # 이름: 화면 표시 이름
            name: reg.label for name, reg in self.regmap.commands.items() if name != ALARM_RESET
        }
        self.signs: dict[str, str] = spec["signs"]

    @classmethod
    def load(cls) -> "FaultPanel":
        return cls(load_yaml("fault_panel.yaml"))
