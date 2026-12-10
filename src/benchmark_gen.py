import os
import json
import math
import random
import yaml

def generate_benchmark(tasks_per_cat: int = 20, seed: int = 42, out_path: str = "data/v_agent_bench.jsonl"):
    rng = random.Random(seed)
    tasks = []

    # Category 1: Tabular Analytics & Filtering (20 tasks)
    depts = ["AI", "Cloud", "Security", "Data"]
    regions = ["EU", "US", "APAC"]
    for i in range(tasks_per_cat):
        n_rows = 18
        records = []
        for r_idx in range(n_rows):
            records.append({
                "id": 100 + r_idx,
                "dept": rng.choice(depts),
                "region": rng.choice(regions),
                "salary": rng.randint(55, 145) * 1000,
                "score": round(rng.uniform(2.5, 5.0), 2),
                "active": rng.choice([True, True, False]),
            })
        target_dept = rng.choice(depts)
        min_score = round(rng.uniform(3.2, 4.1), 1)
        filtered = [r["salary"] for r in records if r["active"] and r["dept"] == target_dept and r["score"] >= min_score]
        gold = str(round(sum(filtered) / len(filtered), 2)) if filtered else "0.0"

        setup_code = f"RECORDS = {repr(records)}"
        prompt = (
            f"You are given a Python list of dictionaries named `RECORDS` with keys: "
            f"'id', 'dept', 'region', 'salary', 'score', 'active'.\n"
            f"Records:\n{json.dumps(records)}\n\n"
            f"Task: Compute the exact mean `salary` (rounded to 2 decimal places) of employees where "
            f"`active == True`, `dept == '{target_dept}'`, and `score >= {min_score}`. "
            f"If no employees match, output 0.0."
        )
        tasks.append({
            "task_id": f"tab_{i:02d}",
            "category": "tabular_analytics",
            "prompt": prompt,
            "setup_code": setup_code,
            "test_harness": "",
            "gold_answer": gold,
        })

    # Category 2: Combinatorics & Constraint Satisfaction (20 tasks)
    for i in range(tasks_per_cat):
        low = rng.randint(1000, 3000)
        high = low + rng.randint(4500, 8500)
        mod_a = rng.choice([7, 11, 13, 17])
        mod_b = rng.choice([3, 5, 9])
        digit_sum_target = rng.randint(14, 22)

        count = 0
        for x in range(low, high + 1):
            if x % mod_a == 0 and x % mod_b != 0:
                if sum(int(d) for d in str(x)) == digit_sum_target:
                    count += 1

        prompt = (
            f"Count how many integers x in the inclusive range [{low}, {high}] satisfy ALL three conditions:\n"
            f"1) x is divisible by {mod_a}\n"
            f"2) x is NOT divisible by {mod_b}\n"
            f"3) The sum of the decimal digits of x equals {digit_sum_target}."
        )
        tasks.append({
            "task_id": f"comb_{i:02d}",
            "category": "combinatorics",
            "prompt": prompt,
            "setup_code": "",
            "test_harness": "",
            "gold_answer": str(count),
        })

    # Category 3: Algorithmic Function Synthesis with Edge-Case Unit Tests (20 tasks)
    for i in range(tasks_per_cat):
        cap = rng.randint(12, 25)
        n_items = rng.randint(7, 10)
        weights = [rng.randint(2, 10) for _ in range(n_items)]
        values = [rng.randint(10, 60) for _ in range(n_items)]

        # Exact 0/1 Knapsack DP
        dp = [0] * (cap + 1)
        for w, v in zip(weights, values):
            for c in range(cap, w - 1, -1):
                dp[c] = max(dp[c], dp[c - w] + v)
        gold_val = dp[cap]

        setup_code = f"WEIGHTS = {weights}\nVALUES = {values}\nCAPACITY = {cap}"
        test_harness = (
            "assert 'solve_knapsack' in globals(), 'Function solve_knapsack(weights, values, capacity) was not defined!'\n"
            "assert solve_knapsack([], [], 10) == 0, 'Edge case empty list failed!'\n"
            "assert solve_knapsack([5], [10], 3) == 0, 'Edge case overweight single item failed!'\n"
            f"res = solve_knapsack(WEIGHTS, VALUES, CAPACITY)\n"
            f"assert res == {gold_val}, f'Expected {gold_val}, got {{res}}'\n"
            "print(res)"
        )
        prompt = (
            f"Write a Python function `solve_knapsack(weights, values, capacity)` that solves the exact 0/1 knapsack problem "
            f"(handling empty lists and overweight items properly), and print the result for:\n"
            f"`WEIGHTS = {weights}`, `VALUES = {values}`, `CAPACITY = {cap}`."
        )
        tasks.append({
            "task_id": f"algo_{i:02d}",
            "category": "algorithmic_synthesis",
            "prompt": prompt,
            "setup_code": setup_code,
            "test_harness": test_harness,
            "gold_answer": str(gold_val),
        })

    # Category 4: Financial & Dynamical Systems with Regime Shifts (20 tasks)
    for i in range(tasks_per_cat):
        principal = rng.randint(10, 30) * 1000.0
        months = rng.randint(18, 30)
        rate_low = round(rng.uniform(0.004, 0.008), 4)
        rate_high = round(rng.uniform(0.010, 0.016), 4)
        threshold = principal * 1.18
        monthly_contrib = rng.randint(300, 800)

        bal = principal
        for m in range(1, months + 1):
            r = rate_high if bal >= threshold else rate_low
            bal = bal * (1.0 + r) + monthly_contrib
            if m % 6 == 0:
                bal -= 120.0  # Semi-annual maintenance fee
        gold = str(round(bal, 2))

        prompt = (
            f"Simulate an investment account for {months} months starting with `balance = {principal}`:\n"
            f"- At the start of each month m (from 1 to {months}):\n"
            f"  1) If current `balance >= {threshold}`, apply monthly interest rate `r = {rate_high}`, else `r = {rate_low}`.\n"
            f"  2) Update `balance = balance * (1 + r) + {monthly_contrib}`.\n"
            f"  3) If m is a multiple of 6 (`m % 6 == 0`), deduct a flat fee of `120.0`.\n"
            f"Print the final balance after month {months} rounded to 2 decimal places."
        )
        tasks.append({
            "task_id": f"fin_{i:02d}",
            "category": "dynamical_systems",
            "prompt": prompt,
            "setup_code": "",
            "test_harness": "",
            "gold_answer": gold,
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"Generated {len(tasks)} tasks across 4 categories -> {out_path}")

if __name__ == "__main__":
    with open("configs/agent_config.yaml") as f:
        cfg = yaml.safe_load(f)
    generate_benchmark(
        tasks_per_cat=cfg["benchmark"]["tasks_per_category"],
        seed=cfg["seed"],
        out_path=cfg["benchmark"]["data_path"],
    )
