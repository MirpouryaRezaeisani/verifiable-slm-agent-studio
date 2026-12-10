import ast
import sys
import time
import subprocess
from src.schemas import SandboxResult

FORBIDDEN_MODULES = {"os", "subprocess", "shutil", "socket", "requests", "urllib", "pathlib", "sys"}

def check_ast_safety(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    return False, f"SecurityViolationError: Import of '{root_mod}' is blocked."
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_MODULES:
                return False, f"SecurityViolationError: Import from '{root_mod}' is blocked."
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "eval", "exec", "__import__"}:
                return False, f"SecurityViolationError: Builtin '{node.func.id}' is blocked."
    return True, ""

def execute_in_sandbox(
    agent_code: str,
    setup_code: str = "",
    test_harness: str = "",
    timeout_sec: float = 3.0,
) -> SandboxResult:
    is_safe, safety_err = check_ast_safety(agent_code)
    if not is_safe:
        err_type = safety_err.split(":")[0]
        return SandboxResult(
            success=False,
            error_type=err_type,
            error_detail=safety_err,
            exec_time_ms=0.0,
        )

    full_script = f"{setup_code}\n\n{agent_code}\n\n{test_harness}\n"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if proc.returncode == 0:
            return SandboxResult(
                success=True,
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
                exec_time_ms=elapsed_ms,
            )

        # Parse exact exception class from stderr traceback
        err_lines = [ln.strip() for ln in proc.stderr.strip().splitlines() if ln.strip()]
        last_line = err_lines[-1] if err_lines else "RuntimeError: Unknown execution failure"
        err_type = last_line.split(":")[0] if ":" in last_line else "RuntimeError"
        return SandboxResult(
            success=False,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            error_type=err_type,
            error_detail=last_line,
            exec_time_ms=elapsed_ms,
        )

    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SandboxResult(
            success=False,
            error_type="TimeoutError",
            error_detail=f"Execution exceeded {timeout_sec}s limit (possible infinite loop).",
            exec_time_ms=elapsed_ms,
        )
