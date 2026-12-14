"""개체 간 차이: 개체 번호마다 기종 파라미터와 센서 특성을 조금씩 다르게 뽑는다.

설정은 config/variation.yaml. 개체 번호가 없으면 기준 기계(config/ga_vsd.yaml 그대로)다.
뽑은 값은 정답 기록용으로 함께 돌려준다. 예지보전 시스템은 이 값을 알 수 없어야 한다.
"""

import copy
import zlib

import numpy as np

SALT = 0x554E4954  # 개체 난수열을 수요·잡음·고장 난수열과 구분한다
CLIP_SIGMA = 2.0  # 정규분포를 자르는 위치


def _rng(unit: int, key: str) -> np.random.Generator:
    """항목마다 독립된 난수열. 다른 항목을 더하거나 빼도 이 항목의 값은 그대로다."""
    return np.random.default_rng([SALT, unit, zlib.crc32(key.encode())])


def _normal(rng: np.random.Generator, sd: float) -> float:
    return float(np.clip(rng.normal(0.0, sd), -CLIP_SIGMA * sd, CLIP_SIGMA * sd))


def _draw(rng: np.random.Generator, spec: dict, base: float, path: str) -> float:
    if len(spec) != 1:
        raise ValueError(f"{path}: rel, abs, range 중 하나만 쓴다")
    (kind, arg), = spec.items()
    if kind == "rel":
        if not 0 <= arg < 1 / CLIP_SIGMA:
            raise ValueError(f"{path}: rel은 0 이상 {1 / CLIP_SIGMA} 미만")
        return base * (1 + _normal(rng, arg))
    if kind == "abs":
        if arg < 0:
            raise ValueError(f"{path}: abs는 0 이상")
        return base + _normal(rng, arg)
    if kind == "range":
        low, high = arg
        if low > high:
            raise ValueError(f"{path}: range는 [작은 값, 큰 값]")
        return float(rng.uniform(low, high))
    raise ValueError(f"{path}: 알 수 없는 형식 {kind!r}")


def make_unit(base: dict, variation: dict, unit: int | None) -> tuple[dict, dict]:
    """(개체의 기종 설정, 뽑은 값). base는 바꾸지 않는다."""
    if unit is None:
        return base, {"unit": None}
    if unit < 0:
        raise ValueError("개체 번호는 0 이상")
    cfg = copy.deepcopy(base)

    parameters = {}
    for path, spec in variation["parameters"].items():
        *parents, leaf = path.split(".")
        node = cfg
        for key in parents:
            node = node.get(key) if isinstance(node, dict) else None
        if not isinstance(node, dict) or isinstance(node.get(leaf), (bool, dict, list, type(None))):
            raise ValueError(f"{path}: config/ga_vsd.yaml에 없는 숫자 항목")
        value = _draw(_rng(unit, path), spec, node[leaf], path)
        if isinstance(node[leaf], int) and all(isinstance(x, int) for x in spec.get("range", [0.5])):
            value = round(value)  # 정수 항목(운전 시간)에 정수 범위를 주면 정수로 뽑는다
        parameters[path] = {"base": node[leaf], "value": value}
        node[leaf] = value

    s = variation["sensors"]
    if not 0 <= s["noise_rel"] < 1 / CLIP_SIGMA:
        raise ValueError(f"sensors.noise_rel은 0 이상 {1 / CLIP_SIGMA} 미만")
    unknown = set(s["offset"]) - set(cfg["sensors"])
    if unknown:
        raise ValueError(f"config/ga_vsd.yaml에 없는 센서: {', '.join(sorted(unknown))}")
    sensors = {}
    for name, spec in cfg["sensors"].items():
        rng = _rng(unit, f"sensors.{name}")
        spec["noise"] *= 1 + _normal(rng, s["noise_rel"])
        spec["offset"] = _normal(rng, s["offset"].get(name, 0.0))
        sensors[name] = {"noise": spec["noise"], "offset": spec["offset"]}

    return cfg, {"unit": unit, "parameters": parameters, "sensors": sensors}
