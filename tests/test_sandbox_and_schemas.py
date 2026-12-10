import pytest
from src.schemas import parse_agent_action
from src.sandbox import execute_in_sandbox

def test_valid_json_action_parsing():
    raw = '```json\n{"thought": "Filter active rows", "python_code": "print(42)", "expected_type": "number"}\n```'
    action, err = parse_agent_action(raw)
    assert err is None
    assert action is not None
    assert action.python_code == "print(42)"

def test_invalid_schema_caught():
    raw = '{"thought": "hi"}'
    action, err = parse_agent_action(raw)
    assert action is None
    assert "SchemaValidationError" in err

def test_sandbox_execution_and_assertion_error():
    res_ok = execute_in_sandbox("print(round(10 / 4, 2))")
    assert res_ok.success is True
    assert res_ok.stdout == "2.5"

    res_fail = execute_in_sandbox("x = 1 / 0")
    assert res_fail.success is False
    assert res_fail.error_type == "ZeroDivisionError"

def test_sandbox_security_and_timeout():
    res_sec = execute_in_sandbox("import os\nprint(os.listdir())")
    assert res_sec.success is False
    assert res_sec.error_type == "SecurityViolationError"

    res_to = execute_in_sandbox("while True:\n    pass", timeout_sec=0.5)
    assert res_to.success is False
    assert res_to.error_type == "TimeoutError"
