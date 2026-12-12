"""컴프레서 운전/정지 명령 전송."""

from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException

from common.register_map import RegisterMap


def send_run_command(regmap: RegisterMap, cfg: dict, run: bool) -> None:
    """운전(True)/정지(False) 명령을 쓴다. 실제로 반영됐는지는 운전 상태로 확인해야 한다."""
    if not cfg.get("allow_control", False):
        raise PermissionError("설정에서 제어가 허용되지 않음 (allow_control)")
    if "run_command" not in regmap.commands:
        raise PermissionError("레지스터 맵에 운전 명령이 없음")
    m = cfg["modbus"]
    client = ModbusTcpClient(m["host"], port=m["port"], timeout=m["timeout_s"], retries=0)
    try:
        if not client.connect():
            raise ConnectionError("컴프레서에 연결할 수 없음")
        rsp = client.write_register(
            regmap.commands["run_command"].offset, int(run), device_id=m["device_id"]
        )
        if rsp.isError():
            raise ConnectionError("컴프레서가 명령을 거부함")
    except ModbusException as exc:
        raise ConnectionError(str(exc)) from exc
    finally:
        client.close()
