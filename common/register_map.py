"""레지스터 맵 해석과 물리값 <-> 레지스터 변환.

시뮬레이터(서버)와 수집기(클라이언트)가 같은 맵 파일을 해석하기 위한 순수 변환 코드다.
두 프로세스 사이의 데이터는 Modbus TCP로만 오간다.
"""

from dataclasses import dataclass

from common.config import load_yaml

_TYPES = {  # 이름: (워드 수, 최솟값, 최댓값)
    "uint16": (1, 0, 0xFFFF),
    "int16": (1, -0x8000, 0x7FFF),
    "uint32": (2, 0, 0xFFFFFFFF),
}


@dataclass(frozen=True)
class Register:
    name: str
    offset: int  # 프로토콜 주소 (0부터)
    type: str
    scale: float
    unit: str = ""
    label: str = ""

    @property
    def words(self) -> int:
        return _TYPES[self.type][0]


def _register(spec: dict, base: int) -> Register:
    return Register(
        name=spec["name"],
        offset=spec["address"] - base,
        type=spec["type"],
        scale=spec["scale"],
        unit=spec.get("unit", ""),
        label=spec.get("label", spec["name"]),
    )


class RegisterMap:
    def __init__(self, spec: dict):
        base = spec["base_address"]
        self.big_endian_words = spec.get("word_order", "big") == "big"
        self.state_codes: dict[int, str] = spec.get("state_codes", {})
        self.fault_codes: dict[int, str] = spec.get("fault_codes", {})
        self.registers = sorted(
            (_register(r, base) for r in spec["registers"]), key=lambda r: r.offset
        )
        # 쓰기용 명령 레지스터. 폴링 대상(registers)과 분리한다.
        self.commands = {c["name"]: _register(c, base) for c in spec.get("commands", [])}
        self.by_name = {r.name: r for r in self.registers}
        if len(self.by_name) != len(self.registers):
            raise ValueError("레지스터 이름이 중복됨")
        everything = sorted([*self.registers, *self.commands.values()], key=lambda r: r.offset)
        for prev, cur in zip(everything, everything[1:]):
            if cur.offset < prev.offset + prev.words:
                raise ValueError(f"레지스터 주소가 겹침: {prev.name}, {cur.name}")

    @classmethod
    def load(cls) -> "RegisterMap":
        return cls(load_yaml("register_map.yaml"))

    def blocks(self) -> list[tuple[int, int]]:
        """연속된 주소 구간 [(시작 오프셋, 워드 수)]. 정의되지 않은 주소는 읽지 않는다."""
        result: list[tuple[int, int]] = []
        for r in self.registers:
            if result and sum(result[-1]) == r.offset:
                result[-1] = (result[-1][0], result[-1][1] + r.words)
            else:
                result.append((r.offset, r.words))
        return result

    def encode(self, values: dict[str, float]) -> dict[int, int]:
        """물리값 -> {오프셋: 워드}. 표현 범위를 벗어나면 한계값으로 자른다."""
        out: dict[int, int] = {}
        for r in self.registers:
            words, lo, hi = _TYPES[r.type]
            raw = min(max(round(values[r.name] * r.scale), lo), hi)
            if words == 1:
                out[r.offset] = raw & 0xFFFF
            else:
                pair = [raw >> 16, raw & 0xFFFF]
                if not self.big_endian_words:
                    pair.reverse()
                out[r.offset], out[r.offset + 1] = pair
        return out

    def decode(self, words: dict[int, int]) -> dict[str, float]:
        """{오프셋: 워드} -> 물리값."""
        out: dict[str, float] = {}
        for r in self.registers:
            raw = words[r.offset]
            if r.words == 2:
                pair = [raw, words[r.offset + 1]]
                if not self.big_endian_words:
                    pair.reverse()
                raw = (pair[0] << 16) | pair[1]
            elif r.type == "int16" and raw > 0x7FFF:
                raw -= 0x10000
            out[r.name] = raw if r.scale == 1 else raw / r.scale
        return out
