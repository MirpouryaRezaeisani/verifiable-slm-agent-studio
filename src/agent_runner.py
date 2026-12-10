import os
import re
import gc
import json
import time
import argparse
import yaml
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from src.schemas import parse_agent_action, TurnRecord, EpisodeTrace
from src.sandbox import execute_in_sandbox

COT_SYSTEM_PROMPT = (
    "You are an expert quantitative problem solver. Solve the problem step by step "
    "and output ONLY the final number or string after '#### '."
)

AGENT_SYSTEM_PROMPT = (
    "You are a verifiable Python coding agent. Solve the problem by writing clean, self-contained Python code "
    "that prints ONLY the final answer.\n"
    "Respond using a JSON block strictly matching this schema:\n"
    "```json\n"
    "{\n"
    '  "thought": "brief reasoning plan",\n'
    '  "python_code": "valid python code ending with print(answer)",\n'
    '  "expected_type": "number"\n'
    "}\n"
    "```"
)

def normalize_answer(val: str) -> str:
    if val is None:
        return ""
    lines = [ln.strip() for ln in str(val).strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    m = re.search(r"####\s*(-?[\d,\.]+)", last)
    if m:
        last = m.group(1)
    last = last.replace(",", "").strip()
    try:
        num = float(last)
        if num.is_integer():
            return str(int(num))
        return f"{num:.2f}"
    except ValueError:
        return last

def answers_match(pred: str, gold: str) -> bool:
    p_norm = normalize_answer(pred)
    g_norm = normalize_answer(gold)
    if not p_norm or not g_norm:
        return False
    try:
        return abs(float(p_norm) - float(g_norm)) <= 1e-2
    except ValueError:
        return p_norm == g_norm

@torch.no_grad()
def batched_chat_generate(model, tokenizer, conversations: list, max_new_tokens: int = 512, batch_size: int = 16, temperature: float = 0.0):
    tokenizer.padding_side = "left"
    outputs_all = []
    for i in range(0, len(conversations), batch_size):
        batch_conv = conversations[i : i + batch_size]
        prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in batch_conv]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
        else:
            gen_kwargs["do_sample"] = False

        out_ids = model.generate(**inputs, **gen_kwargs)
        for row_ids in out_ids:
            gen_part = row_ids[prompt_len:]
            n_toks = int((gen_part != tokenizer.pad_token_id).sum().item())
            text = tokenizer.decode(gen_part, skip_special_tokens=True).strip()
            outputs_all.append((text, n_toks))
    return outputs_all

def run_zero_shot_cot(model, tokenizer, tasks: list, model_name: str, cfg: dict) -> list[EpisodeTrace]:
    convs = [
        [{"role": "system", "content": COT_SYSTEM_PROMPT}, {"role": "user", "content": t["prompt"]}]
        for t in tasks
    ]
    gens = batched_chat_generate(
        model, tokenizer, convs,
        max_new_tokens=cfg["agent"]["max_new_tokens"],
        batch_size=cfg["agent"]["batch_size"],
        temperature=0.0,
    )
    traces = []
    for t, (text, n_toks) in zip(tasks, gens):
        m = re.search(r"####\s*(-?[\d,\.]+)", text)
        raw_pred = m.group(1) if m else (re.findall(r"-?\d+(?:\.\d+)?", text)[-1] if re.findall(r"-?\d+(?:\.\d+)?", text) else "")
        ok = answers_match(raw_pred, t["gold_answer"])
        traces.append(EpisodeTrace(
            task_id=t["task_id"],
            category=t["category"],
            mode="zero_shot_cot",
            model_name=model_name,
            gold_answer=t["gold_answer"],
            final_pred=normalize_answer(raw_pred),
            solved=ok,
            turns_used=1,
            total_tokens=n_toks,
            turns=[TurnRecord(turn=1, raw_output=text, schema_valid=True, verified_correct=ok, generated_tokens=n_toks)],
        ))
    return traces

def run_agentic_mode(model, tokenizer, tasks: list, model_name: str, mode: str, cfg: dict) -> list[EpisodeTrace]:
    max_turns = 1 if mode == "single_shot_tool" else cfg["agent"]["max_turns"]
    episodes = [
        EpisodeTrace(
            task_id=t["task_id"],
            category=t["category"],
            mode=mode,
            model_name=model_name,
            gold_answer=t["gold_answer"],
        )
        for t in tasks
    ]
    convs = [
        [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": t["prompt"]}]
        for t in tasks
    ]
    active_indices = list(range(len(tasks)))

    for turn in range(1, max_turns + 1):
        if not active_indices:
            break
        temp = 0.0 if turn == 1 else cfg["agent"]["repair_temperature"]
        active_convs = [convs[idx] for idx in active_indices]
        gens = batched_chat_generate(
            model, tokenizer, active_convs,
            max_new_tokens=cfg["agent"]["max_new_tokens"],
            batch_size=cfg["agent"]["batch_size"],
            temperature=temp,
        )

        next_active = []
        for idx, (raw_text, n_toks) in zip(active_indices, gens):
            t = tasks[idx]
            ep = episodes[idx]
            ep.turns_used = turn
            ep.total_tokens += n_toks

            action, schema_err = parse_agent_action(raw_text)
            if schema_err or action is None:
                tr = TurnRecord(
                    turn=turn, raw_output=raw_text, schema_valid=False,
                    schema_error=schema_err, verified_correct=False, generated_tokens=n_toks
                )
                ep.turns.append(tr)
                if turn < max_turns:
                    convs[idx].append({"role": "assistant", "content": raw_text})
                    if mode == "blind_retry":
                        feedback = "Your previous response was invalid. Try again and output valid JSON with `python_code`."
                    else:
                        feedback = f"VERIFIER DIAGNOSTIC ({schema_err}): Please fix the JSON formatting and provide valid `python_code`."
                    convs[idx].append({"role": "user", "content": feedback})
                    next_active.append(idx)
                continue

            sb_res = execute_in_sandbox(
                agent_code=action.python_code,
                setup_code=t["setup_code"],
                test_harness=t["test_harness"],
                timeout_sec=cfg["agent"]["sandbox_timeout_sec"],
            )
            pred_norm = normalize_answer(sb_res.stdout) if sb_res.success else ""
            is_correct = sb_res.success and answers_match(pred_norm, t["gold_answer"])

            tr = TurnRecord(
                turn=turn,
                raw_output=raw_text,
                schema_valid=True,
                extracted_code=action.python_code,
                sandbox_result=sb_res,
                verified_correct=is_correct,
                generated_tokens=n_toks,
            )
            ep.turns.append(tr)

            if is_correct:
                ep.solved = True
                ep.final_pred = pred_norm
            else:
                ep.final_pred = pred_norm
                if turn < max_turns:
                    convs[idx].append({"role": "assistant", "content": raw_text})
                    if mode == "blind_retry":
                        feedback = "Your previous solution failed verification. Try again from scratch."
                    else:
                        if not sb_res.success:
                            feedback = (
                                f"SANDBOX EXECUTION ERROR [{sb_res.error_type}]: {sb_res.error_detail}\n"
                                f"Traceback excerpt:\n{sb_res.stderr[-400:]}\n"
                                f"Fix the bug in your Python code and return the corrected JSON."
                            )
                        else:
                            feedback = (
                                f"VERIFIER DIAGNOSTIC [EmptyOrMalformedOutput]: Code executed cleanly but printed '{sb_res.stdout}', "
                                f"which is not a valid final answer. Ensure you print ONLY the exact final result."
                            )
                    convs[idx].append({"role": "user", "content": feedback})
                    next_active.append(idx)

        active_indices = next_active

    return episodes

def summarize_episodes(episodes: list[EpisodeTrace], elapsed_sec: float) -> dict:
    n = len(episodes)
    solved = sum(1 for e in episodes if e.solved)
    avg_turns = sum(e.turns_used for e in episodes) / n
    avg_tokens = sum(e.total_tokens for e in episodes) / n
    by_cat = {}
    for cat in sorted(set(e.category for e in episodes)):
        sub = [e for e in episodes if e.category == cat]
        by_cat[cat] = round(sum(1 for e in sub if e.solved) / len(sub) * 100.0, 2)
    return {
        "accuracy_pct": round(solved / n * 100.0, 2),
        "solved": solved,
        "total": n,
        "avg_turns": round(avg_turns, 2),
        "avg_tokens": round(avg_tokens, 1),
        "wall_time_sec": round(elapsed_sec, 1),
        "by_category_pct": by_cat,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", type=str, default="small", choices=["small", "medium"])
    args = parser.parse_args()

    with open("configs/agent_config.yaml") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["models"][args.model_key]
    tasks = [json.loads(line) for line in open(cfg["benchmark"]["data_path"])]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    print(f"Loading 4-bit model: {model_name} ...")
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
    model.eval()

    modes = ["zero_shot_cot", "single_shot_tool", "blind_retry", "verifiable_self_correction"]
    summary = {"model_key": args.model_key, "model_name": model_name, "modes": {}}
    all_traces = []

    for mode in modes:
        print(f"\n=== Running Mode: {mode} ({model_name}) ===")
        t0 = time.time()
        if mode == "zero_shot_cot":
            eps = run_zero_shot_cot(model, tokenizer, tasks, model_name, cfg)
        else:
            eps = run_agentic_mode(model, tokenizer, tasks, model_name, mode, cfg)
        elapsed = time.time() - t0
        st = summarize_episodes(eps, elapsed)
        summary["modes"][mode] = st
        all_traces.extend(eps)
        print(f"  Result [{mode}]: Acc = {st['accuracy_pct']}% | Avg Turns = {st['avg_turns']} | Avg Tokens = {st['avg_tokens']} | Time = {st['wall_time_sec']}s")

    trace_path = f"results/traces_{args.model_key}.jsonl"
    with open(trace_path, "w") as f:
        for ep in all_traces:
            f.write(ep.model_dump_json() + "\n")

    sum_path = f"results/summary_{args.model_key}.json"
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved traces to {trace_path} and summary to {sum_path}")
    del model
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
