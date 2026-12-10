import os
import json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

def load_traces(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f]

def bootstrap_ci(arr, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)

def mcnemar_exact(solved_a, solved_b):
    a = np.asarray(solved_a, dtype=bool)
    b = np.asarray(solved_b, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "a_only": n10,
        "b_only": n01,
        "discordant": disc,
        "p_value": round(pval, 6),
        "significant_0_05": bool(pval < 0.05),
    }

def classify_turn1_failure(turn1: dict) -> str:
    if not turn1.get("schema_valid", False):
        return "SchemaValidationError"
    sb = turn1.get("sandbox_result") or {}
    if not sb.get("success", False):
        return sb.get("error_type") or "RuntimeError"
    return "WrongOrEmptyOutput"

def analyze_error_recovery(traces: list):
    init_fail = Counter()
    recovered = Counter()
    for ep in traces:
        if ep["mode"] != "verifiable_self_correction":
            continue
        t1 = ep["turns"][0]
        if not t1["verified_correct"]:
            err_cat = classify_turn1_failure(t1)
            init_fail[err_cat] += 1
            if ep["solved"]:
                recovered[err_cat] += 1
    rows = []
    for err_cat, cnt in init_fail.most_common():
        rec = recovered[err_cat]
        rows.append({
            "Error_Type": err_cat,
            "Turn1_Failures": cnt,
            "Recovered_by_Turn3": rec,
            "Recovery_Rate_Pct": round(rec / cnt * 100.0, 1) if cnt > 0 else 0.0,
        })
    return pd.DataFrame(rows)

def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    traces_small = load_traces("results/traces_small.jsonl")
    traces_med = load_traces("results/traces_medium.jsonl")
    all_traces = traces_small + traces_med

    modes_order = [
        ("zero_shot_cot", "Zero-Shot CoT"),
        ("single_shot_tool", "Single-Shot Tool"),
        ("blind_retry", "Blind Retry (Max 3)"),
        ("verifiable_self_correction", "Verifiable Self-Correction (Max 3)"),
    ]

    summary_rows = []
    solved_vectors = {}

    for m_key, m_label in [("small", "Qwen2.5-1.5B"), ("medium", "Qwen2.5-3B")]:
        sub_m = [ep for ep in all_traces if (m_key == "small" and "1.5B" in ep["model_name"]) or (m_key == "medium" and "3B" in ep["model_name"])]
        for mode_id, mode_name in modes_order:
            eps = sorted([ep for ep in sub_m if ep["mode"] == mode_id], key=lambda x: x["task_id"])
            s_arr = np.array([int(ep["solved"]) for ep in eps])
            t_arr = np.array([ep["total_tokens"] for ep in eps])
            turns_arr = np.array([ep["turns_used"] for ep in eps])
            solved_vectors[(m_key, mode_id)] = s_arr

            acc, lo, hi = bootstrap_ci(s_arr * 100.0)
            avg_tok, _, _ = bootstrap_ci(t_arr)
            avg_trn, _, _ = bootstrap_ci(turns_arr)

            summary_rows.append({
                "Model": m_label,
                "Architecture": mode_name,
                "Accuracy (%)": acc,
                "95% Bootstrap CI": f"[{lo}, {hi}]",
                "ci_low": lo,
                "ci_high": hi,
                "Avg Turns": avg_trn,
                "Avg Tokens": avg_tok,
            })

    df_master = pd.DataFrame(summary_rows)
    df_master.to_csv("results/final_agent_benchmark.csv", index=False)

    # McNemar's Exact Significance Tests
    mcnemar_results = {
        "1.5B_CoT_vs_SingleTool": mcnemar_exact(solved_vectors[("small", "zero_shot_cot")], solved_vectors[("small", "single_shot_tool")]),
        "1.5B_SingleTool_vs_SelfCorrect": mcnemar_exact(solved_vectors[("small", "single_shot_tool")], solved_vectors[("small", "verifiable_self_correction")]),
        "1.5B_BlindRetry_vs_SelfCorrect": mcnemar_exact(solved_vectors[("small", "blind_retry")], solved_vectors[("small", "verifiable_self_correction")]),
        "3B_CoT_vs_SingleTool": mcnemar_exact(solved_vectors[("medium", "zero_shot_cot")], solved_vectors[("medium", "single_shot_tool")]),
        "3B_SingleTool_vs_SelfCorrect": mcnemar_exact(solved_vectors[("medium", "single_shot_tool")], solved_vectors[("medium", "verifiable_self_correction")]),
        "3B_BlindRetry_vs_SelfCorrect": mcnemar_exact(solved_vectors[("medium", "blind_retry")], solved_vectors[("medium", "verifiable_self_correction")]),
        "1.5B_SelfCorrect_vs_3B_SelfCorrect": mcnemar_exact(solved_vectors[("small", "verifiable_self_correction")], solved_vectors[("medium", "verifiable_self_correction")]),
    }

    df_rec_small = analyze_error_recovery(traces_small)
    df_rec_med = analyze_error_recovery(traces_med)

    with open("results/final_statistical_report.json", "w") as f:
        json.dump({
            "master_table": summary_rows,
            "mcnemar_tests": mcnemar_results,
            "recovery_1_5B": df_rec_small.to_dict(orient="records"),
            "recovery_3B": df_rec_med.to_dict(orient="records"),
        }, f, indent=2)

    print("=== Master Benchmark Table (1.5B vs 3B across 4 Agent Architectures) ===")
    print(df_master[["Model", "Architecture", "Accuracy (%)", "95% Bootstrap CI", "Avg Turns", "Avg Tokens"]].to_markdown(index=False))

    print("\n=== Paired McNemar's Exact Significance Tests ===")
    print(pd.DataFrame([{"Comparison": k, **v} for k, v in mcnemar_results.items()]).to_markdown(index=False))

    print("\n=== Error Recovery Breakdown (Qwen2.5-3B Self-Correction) ===")
    print(df_rec_med.to_markdown(index=False))

    # Publication-Grade 3-Panel Figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5), dpi=160)

    # Panel A: Model Scaling x Agent Architecture (Grouped Bar with 95% CI)
    x = np.arange(len(modes_order))
    w = 0.36
    s_df = df_master[df_master["Model"] == "Qwen2.5-1.5B"].reset_index(drop=True)
    m_df = df_master[df_master["Model"] == "Qwen2.5-3B"].reset_index(drop=True)

    b1 = axes[0].bar(
        x - w/2, s_df["Accuracy (%)"], w,
        yerr=[s_df["Accuracy (%)"] - s_df["ci_low"], s_df["ci_high"] - s_df["Accuracy (%)"]],
        capsize=4, label="Qwen2.5-1.5B", color="#457b9d", edgecolor="black", linewidth=0.7
    )
    b2 = axes[0].bar(
        x + w/2, m_df["Accuracy (%)"], w,
        yerr=[m_df["Accuracy (%)"] - m_df["ci_low"], m_df["ci_high"] - m_df["Accuracy (%)"]],
        capsize=4, label="Qwen2.5-3B", color="#e76f51", edgecolor="black", linewidth=0.7
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Zero-Shot\nCoT", "Single-Shot\nTool", "Blind\nRetry", "Verifiable\nSelf-Correct"], fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("V-AgentBench-80 Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("A. Agent Architecture & Model Scaling (95% CI)", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=9.5, loc="upper left")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, h + 5.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: Category Breakdown for 3B (Single-Shot vs Verifiable Self-Correction)
    cats = ["tabular_analytics", "combinatorics", "algorithmic_synthesis", "dynamical_systems"]
    cat_labels = ["Tabular\nAnalytics", "Combinatorics\n& Constraints", "Algorithmic\nSynthesis", "Dynamical\nSystems"]
    ss_3b = [round(sum(1 for e in traces_med if e["mode"] == "single_shot_tool" and e["category"] == c and e["solved"]) / 20 * 100, 1) for c in cats]
    sc_3b = [round(sum(1 for e in traces_med if e["mode"] == "verifiable_self_correction" and e["category"] == c and e["solved"]) / 20 * 100, 1) for c in cats]

    xc = np.arange(len(cats))
    axes[1].bar(xc - w/2, ss_3b, w, label="3B Single-Shot Tool", color="#2a9d8f", edgecolor="black", linewidth=0.7)
    axes[1].bar(xc + w/2, sc_3b, w, label="3B Verifiable Self-Correct", color="#e9c46a", edgecolor="black", linewidth=0.7)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cat_labels, fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Category Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("B. Task Category Breakdown (Qwen2.5-3B)", fontsize=11.5, fontweight="bold")
    axes[1].legend(fontsize=9, loc="upper right")
    for i in range(len(cats)):
        axes[1].text(xc[i] - w/2, ss_3b[i] + 2, f"{ss_3b[i]:.0f}%", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(xc[i] + w/2, sc_3b[i] + 2, f"{sc_3b[i]:.0f}%", ha="center", fontsize=8, fontweight="bold")

    # Panel C: Diagnostic Error Taxonomy & Repair Counts (Combined 1.5B + 3B)
    df_rec_all = analyze_error_recovery(all_traces)
    if not df_rec_all.empty:
        err_names = df_rec_all["Error_Type"].tolist()
        unfixed = (df_rec_all["Turn1_Failures"] - df_rec_all["Recovered_by_Turn3"]).tolist()
        fixed = df_rec_all["Recovered_by_Turn3"].tolist()
        xe = np.arange(len(err_names))
        axes[2].barh(xe, fixed, color="#2a9d8f", edgecolor="black", linewidth=0.7, label="Repaired by Turn 3")
        axes[2].barh(xe, unfixed, left=fixed, color="#d62828", alpha=0.85, edgecolor="black", linewidth=0.7, label="Unresolved")
        axes[2].set_yticks(xe)
        axes[2].set_yticklabels(err_names, fontsize=9, fontweight="bold")
        axes[2].invert_yaxis()
        axes[2].set_xlabel("Turn-1 Failure Count (1.5B + 3B Combined)", fontsize=10.5, fontweight="bold")
        axes[2].set_title("C. Diagnostic Error Taxonomy & Repair Rate", fontsize=11.5, fontweight="bold")
        axes[2].legend(fontsize=9, loc="lower right")
        for idx_r, row in df_rec_all.iterrows():
            tot = row["Turn1_Failures"]
            rate = row["Recovery_Rate_Pct"]
            axes[2].text(tot + 0.4, idx_r, f"{row['Recovered_by_Turn3']}/{tot} ({rate}%)", va="center", fontsize=8.5, fontweight="bold")
        axes[2].set_xlim(0, max(df_rec_all["Turn1_Failures"]) * 1.32)

    plt.tight_layout()
    out_fig = "assets/agent_scaling_recovery.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.show()
    print(f"\nSaved publication figure to {out_fig}")

if __name__ == "__main__":
    main()
