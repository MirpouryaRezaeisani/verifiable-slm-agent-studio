# Verifiable Self-Correcting SLM Agent Studio

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Pydantic v2](https://img.shields.io/badge/Validation-Pydantic%20v2-e92063.svg)](https://docs.pydantic.dev/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest%20Verified-green.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A zero-dependency, modular agentic framework built from scratch (`Planner → AST-Guarded Sandbox Executor → Diagnostic Verifier → Repair Loop`) without black-box orchestration libraries. We evaluate **Qwen2.5-1.5B-Instruct** and **Qwen2.5-3B-Instruct** across **4 agent architectures** on **V-AgentBench-80** (80 multi-step quantitative, tabular, algorithmic, and dynamical-system tasks) with 10,000-resample **95% Bootstrap Confidence Intervals** and paired **Exact McNemar's Tests**.

---

## 1. Main Experimental Results

![Agent Scaling and Diagnostic Error Recovery](assets/agent_scaling_recovery.png)

### Master Benchmark Table ($N = 80$ Multi-Step Tasks per Configuration)

| Model | Architecture | Accuracy (%) | 95% Bootstrap CI | Avg Turns | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B | Zero-Shot CoT | 3.75 | `[0.00, 8.75]` | 1.00 | 200.70 |
| Qwen2.5-1.5B | Single-Shot Tool | 45.00 | `[33.75, 56.25]` | 1.00 | 216.84 |
| Qwen2.5-1.5B | Blind Retry (Max 3) | 45.00 | `[33.75, 56.25]` | 2.10 | 492.93 |
| Qwen2.5-1.5B | Verifiable Self-Correction (Max 3) | 47.50 | `[36.25, 58.75]` | 2.09 | 463.77 |
| Qwen2.5-3B | Zero-Shot CoT | 2.50 | `[0.00, 6.25]` | 1.00 | 143.40 |
| Qwen2.5-3B | Single-Shot Tool | 35.00 | `[25.00, 46.25]` | 1.00 | 214.31 |
| Qwen2.5-3B | Blind Retry (Max 3) | 58.75 | `[47.50, 70.00]` | 2.06 | 415.91 |
| **Qwen2.5-3B** | **Verifiable Self-Correction (Max 3)** | **72.50** | `[62.50, 82.50]` | **1.93** | **373.62** |

### Paired McNemar's Exact Significance Tests

| Comparison (A vs. B) | A-Only Solved ($n_{10}$) | B-Only Solved ($n_{01}$) | Discordant Pairs | Exact $p$-value | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1.5B_CoT` vs. `1.5B_SingleTool` | 0 | 33 | 33 | `< 0.000001` | **Yes** |
| `1.5B_SingleTool` vs. `1.5B_SelfCorrect` | 0 | 2 | 2 | `0.500000` | No |
| `1.5B_BlindRetry` vs. `1.5B_SelfCorrect` | 0 | 2 | 2 | `0.500000` | No |
| `3B_CoT` vs. `3B_SingleTool` | 2 | 28 | 30 | `0.000001` | **Yes** |
| `3B_SingleTool` vs. `3B_SelfCorrect` | 0 | 30 | 30 | `< 0.000001` | **Yes** |
| `3B_BlindRetry` vs. `3B_SelfCorrect` | 0 | 11 | 11 | `0.000977` | **Yes** |
| `1.5B_SelfCorrect` vs. `3B_SelfCorrect` | 1 | 21 | 22 | `0.000011` | **Yes** |

### Diagnostic Error Recovery Taxonomy (`Qwen2.5-3B` Verifiable Self-Correction)

| Turn-1 Failure Type | Turn-1 Failures | Recovered by Turn 3 | Recovery Rate (%) |
| :--- | :---: | :---: | :---: |
| `NameError` | 37 | 19 | **51.4%** |
| `WrongOrEmptyOutput` | 12 | 11 | **91.7%** |
| `SchemaValidationError` | 1 | 0 | 0.0% |
| `IndexError` | 1 | 0 | 0.0% |
| `SyntaxError` | 1 | 0 | 0.0% |

---

## 2. Key Engineering & Scientific Findings

1. **Emergent Self-Correction Threshold Between 1.5B and 3B:** While `Qwen2.5-1.5B` gained +41.25% from single-shot tool execution (`3.75%` $\rightarrow$ `45.0%`, $p < 10^{-6}$), multi-turn traceback feedback yielded no statistically significant improvement (`45.0%` $\rightarrow$ `47.5%`, $p = 0.50$). Scaling to `Qwen2.5-3B` unlocked genuine iterative debugging, boosting accuracy from **35.0% to 72.5%** (+37.5%, $p < 10^{-6}$).
2. **Diagnostic Traceback Feedback Beats Blind Retries in Both Accuracy & Token Efficiency:** On `Qwen2.5-3B`, injecting structured sandbox diagnostics (`Verifiable Self-Correction`) outperformed unguided `Blind Retry` by **+13.75%** (`72.5%` vs. `58.75%`, $p = 0.000977$) while consuming **10.2% fewer tokens** (`373.62` vs. `415.91`) and fewer turns (`1.93` vs. `2.06`).
3. **High Repair Rates on Output-Formatting & Scope Bugs:** Diagnostic verification resolved **91.7%** of `WrongOrEmptyOutput` failures (e.g., defining a target function without printing its return value) and **51.4%** of `NameError` failures within 3 turns.

---

## 3. Repository Architecture

```text
verifiable-slm-agent-studio/
├── configs/
│   └── agent_config.yaml               # Model IDs, sandbox timeout & turn limits
├── src/
│   ├── schemas.py                      # Pydantic v2 action, sandbox & trace schemas
│   ├── sandbox.py                      # AST-guarded isolated subprocess code executor
│   ├── benchmark_gen.py                # V-AgentBench-80 generator (4 task categories)
│   ├── agent_runner.py                 # 4-mode state machine (CoT, Tool, Retry, Self-Correct)
│   └── analyze_agent_results.py        # Bootstrap CIs, McNemar tests & 3-panel figure
├── tests/
│   └── test_sandbox_and_schemas.py     # Pytest suite for AST security, timeouts & schemas
├── data/
│   └── v_agent_bench.jsonl             # 80 deterministic multi-step benchmark tasks
├── notebooks/
│   └── run_agent_studio.ipynb          # Reproducible Colab T4 notebook
├── results/
│   ├── final_agent_benchmark.csv
│   ├── final_statistical_report.json
│   ├── summary_small.json
│   └── summary_medium.json
├── assets/
│   └── agent_scaling_recovery.png
├── requirements.txt
└── LICENSE
```

---

## 4. Reproducibility & Unit Tests

```bash
git clone [https://github.com/MirpouryaRezaeisani/verifiable-slm-agent-studio.git](https://github.com/MirpouryaRezaeisani/verifiable-slm-agent-studio.git)
cd verifiable-slm-agent-studio
pip install -r requirements.txt

# 1. Verify sandbox AST security, timeout isolation, and Pydantic schemas
PYTHONPATH=. pytest -v

# 2. Run 4-architecture evaluation on Qwen2.5-1.5B and Qwen2.5-3B
PYTHONPATH=. python src/agent_runner.py --model_key small
PYTHONPATH=. python src/agent_runner.py --model_key medium

# 3. Compute Bootstrap CIs, Exact McNemar's tests, and publication plots
PYTHONPATH=. python src/analyze_agent_results.py
```
