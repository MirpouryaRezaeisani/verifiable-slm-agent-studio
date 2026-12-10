import json
import re
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, ValidationError

class AgentAction(BaseModel):
    thought: str = Field(..., min_length=3, description="Step-by-step reasoning plan")
    python_code: str = Field(..., min_length=5, description="Executable Python code printing final answer")
    expected_type: Literal["number", "string", "list"] = Field(default="number")

class SandboxResult(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    error_type: Optional[str] = None
    error_detail: Optional[str] = None
    exec_time_ms: float = 0.0

class TurnRecord(BaseModel):
    turn: int
    raw_output: str
    schema_valid: bool
    schema_error: Optional[str] = None
    extracted_code: Optional[str] = None
    sandbox_result: Optional[SandboxResult] = None
    verified_correct: bool = False
    generated_tokens: int = 0

class EpisodeTrace(BaseModel):
    task_id: str
    category: str
    mode: str
    model_name: str
    gold_answer: str
    final_pred: str = ""
    solved: bool = False
    turns_used: int = 0
    total_tokens: int = 0
    turns: List[TurnRecord] = []

def parse_agent_action(raw_text: str) -> tuple[Optional[AgentAction], Optional[str]]:
    # 1) Try structured JSON block first
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if not json_match:
        json_match = re.search(r"(\{\s*\"thought\".*\})", raw_text, re.DOTALL)

    if json_match:
        try:
            payload = json.loads(json_match.group(1))
            action = AgentAction(**payload)
            return action, None
        except (json.JSONDecodeError, ValidationError) as e:
            return None, f"SchemaValidationError: {str(e).splitlines()[0]}"

    # 2) Fallback: extract ```python ... ``` block and validate via Pydantic
    code_match = re.search(r"```python\s*(.*?)```", raw_text, re.DOTALL)
    if code_match:
        code_str = code_match.group(1).strip()
        thought_str = raw_text[:code_match.start()].strip() or "Direct code synthesis."
        try:
            action = AgentAction(thought=thought_str[:300], python_code=code_str)
            return action, None
        except ValidationError as e:
            return None, f"SchemaValidationError: {str(e).splitlines()[0]}"

    return None, "SchemaValidationError: Missing valid JSON action or ```python``` code block."
