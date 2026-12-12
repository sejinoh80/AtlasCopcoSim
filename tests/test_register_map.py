import pytest

from common.register_map import RegisterMap

VALUES = {
    "discharge_pressure": 7.03, "element_outlet_temp": 74.6, "motor_speed": 3210,
    "motor_current": 53.4, "power": 34.2, "oil_temp": -3.5, "oil_pressure": 6.57,
    "fad": 5.78, "vibration": 1.99, "state": 2, "pressure_setpoint": 7.0,
    "running_hours": 70000, "fault_code": 101,
}
SPEC = {"base_address": 1, "registers": [{"name": "h", "address": 1, "type": "uint32", "scale": 1}]}


def test_round_trip():
    regmap = RegisterMap.load()
    assert regmap.decode(regmap.encode(VALUES)) == pytest.approx(VALUES)


def test_addresses_follow_draft_map():
    regmap = RegisterMap.load()
    words = regmap.encode(VALUES)
    assert words[0] == 703  # 40001, x100
    assert (words[11] << 16) | words[12] == 70000  # 40012~13
    assert regmap.blocks() == [(0, 13), (19, 1)]


def test_out_of_range_is_clamped():
    regmap = RegisterMap.load()
    words = regmap.encode(VALUES | {"discharge_pressure": -1, "motor_speed": 1e6})
    assert words[0] == 0
    assert words[2] == 0xFFFF


@pytest.mark.parametrize("order, expected", [("big", {0: 1, 1: 2}), ("little", {0: 2, 1: 1})])
def test_word_order(order, expected):
    regmap = RegisterMap(SPEC | {"word_order": order})
    assert regmap.encode({"h": 0x10002}) == expected
    assert regmap.decode(expected) == {"h": 0x10002}


def test_overlap_rejected():
    extra = {"name": "x", "address": 2, "type": "uint16", "scale": 1}
    with pytest.raises(ValueError):
        RegisterMap(SPEC | {"registers": SPEC["registers"] + [extra]})
