"""Recompute Lab 21 metrics from individual trials and check the saved summaries."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from labkit import data, evaluate
from tools.audit_logix import sha256


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(run, ids=None):
    expected = run["task_ids"]
    k = run["k"]
    assert k > 0 and len(expected) == len(set(expected)) == run["n_tasks"] > 0
    by_id = defaultdict(dict)
    for record in run["trials"]:
        task, trial = record["task_id"], record["trial"]
        assert trial not in by_id[task], (task, trial, "duplicate trial")
        assert type(record["ok"]) is bool and all(
            type(record[key]) is int and record[key] >= 0 for key in ("prompt_tokens", "completion_tokens")
        ), (task, trial, "invalid verdict or token count")
        by_id[task][trial] = record
    assert set(by_id) == set(expected)
    assert all(set(trials) == set(range(k)) for trials in by_id.values())
    per_task = {task: sum(t["ok"] for t in trials.values()) for task, trials in by_id.items()}
    assert per_task == run["per_task"]
    selected = set(expected if ids is None else ids)
    assert selected and selected <= set(expected)
    chosen = [t for task in selected for t in by_id[task].values()]
    solved = sum(t["ok"] for t in chosen)
    tokens = sum(t["prompt_tokens"] + t["completion_tokens"] for t in chosen)
    result = {
        "pass1": round(solved / len(chosen), 4),
        "pass_k": round(sum(per_task[t] == k for t in selected) / len(selected), 4),
        "tokens_per_solved": round(tokens / solved) if solved else None,
    }
    if ids is None:
        assert all(run[key] == val for key, val in result.items()), (run["model"], result)
    return result | {"trials": len(chosen), "solved": solved, "tokens": tokens}


def compare(root):
    tasks = {task["task_id"]: task for task in data.load_tasks()}
    summary = load(root / "compare.json")
    protocol = load(root / "protocol.json")
    names = ["base-tool-zero", "base-tool-few"]
    if (root / "base-tool-many.json").exists():
        names.append("base-tool-many")
    names.extend(["base-sql-few", "adapted-tool-zero", "adapted-sql-few"])
    runs = {name: load(root / f"{name}.json") for name in names}
    recomputed = {name: metrics(run) for name, run in runs.items()}
    for name, run in runs.items():
        who, contract, mode = name.split("-")
        assert (run["contract"], run["mode"], run["k"], run["temperature"]) == (contract, mode, summary["k"], 0.7)
        assert run["batch_size"] == runs["adapted-tool-zero"]["batch_size"]
        assert run["task_ids"] == sorted(protocol["dev_ids"][contract])
        assert run["task_ids"] == runs[f"adapted-{contract}-{'zero' if contract == 'tool' else 'few'}"]["task_ids"]
        assert all((tasks[tid]["contract"], tasks[tid]["split"]) == (contract, "dev") for tid in run["task_ids"])
        expected_demos = [item["task_id"] for item in (evaluate.few_shot_examples(contract, mode) or [])]
        assert run["demo_task_ids"] == expected_demos
        assert all(tasks[tid]["split"] == "train" for tid in expected_demos)
        if who == "adapted":
            assert run["label"] in ("live", "recorded") and run["evaluation"] == "live"
            assert run["adapter"] == runs["adapted-tool-zero"]["adapter"]
            assert run["adapter_origin"] == {"live": "student", "recorded": "instructor"}[run["label"]]
        else:
            assert run["label"] == "live"

    tool_modes = [name for name in names if name.startswith("base-tool-")]
    best = max(tool_modes, key=lambda name: recomputed[name]["pass_k"])
    assert summary["trained_contract"] == "tool" and summary["best_base_prompt"] == runs[best]["mode"]
    for key in ("pass_k", "tokens_per_solved"):
        assert summary[key] == {"base_best": recomputed[best][key], "adapted": recomputed["adapted-tool-zero"][key]}
    base_sql = recomputed["base-sql-few"]["pass_k"]
    adapted_sql = recomputed["adapted-sql-few"]["pass_k"]
    assert summary["regression"] == {
        "contract": "sql", "base": base_sql, "adapted": adapted_sql, "delta": round(adapted_sql - base_sql, 4),
    }
    md = (root / "summary.md").read_text(encoding="utf-8")
    assert json.loads(md.split("```json\n", 1)[1].split("```", 1)[0]) == summary
    assert evaluate.table(list(runs.values())) in md
    return runs["adapted-tool-zero"], {"runs": recomputed, "compare": summary}


def export_metrics(root, before):
    summary = load(root / "export.json")
    assert summary["same_task_ids"] and summary["template_in_gguf"] and summary["template_kwargs_sent"]
    original, *files = summary["files"]
    assert {f["file"] for f in files} == {"n21-f16.gguf", "n21-Q8_0.gguf", "n21-Q4_K_M.gguf"}
    runs = {f["file"]: load(root / f"export-{Path(f['file']).stem}.json") for f in files}
    ids = runs[files[0]["file"]]["task_ids"]
    assert ids == sorted(load(root / "protocol.json")["export_ids"])
    assert (summary["task_ids"], summary["k"], summary["adapter"]) == (ids, before["k"], before["adapter"])
    hf = metrics(before, ids)
    assert all(original[key] == hf[key] for key in ("pass1", "pass_k"))
    recomputed = {}
    for info in files:
        run = runs[info["file"]]
        assert (run["task_ids"], run["k"], run["temperature"]) == (ids, before["k"], before["temperature"])
        assert run["backend"] == "server" and run["mode"] == "zero" and run["label"] == "live"
        assert run["template_in_gguf"] and run["template_kwargs_sent"]
        for key in ("size_mb", "pass1", "pass_k", "format", "sha256", "template_in_gguf"):
            assert run[key] == info[key]
        local = data.ROOT / "out" / info["file"]
        if local.is_file():
            assert sha256(local) == info["sha256"]
            assert round(local.stat().st_size / 1e6, 1) == info["size_mb"]
        recomputed[info["file"]] = metrics(run)
    return {"task_ids": ids, "hf": hf, "gguf": recomputed}


def bonus_metrics(root, before):
    bonus = root / "bonus"
    manifest = load(bonus / "b2/benchmark.json")
    assert all(manifest["overlap"][key] == 0 for key in ("exact", "near", "same_group"))
    originals = {"tool": before, "sql": load(root / "adapted-sql-few.json")}
    dual = {}
    for contract, original in originals.items():
        run = load(bonus / f"b2/dual-{contract}.json")
        assert all(run[key] == original[key] for key in ("task_ids", "k", "mode", "temperature", "batch_size", "demo_task_ids"))
        assert run["adapter"] == "adapters/bonus/dual"
        dual[contract] = metrics(run)
    orders = {}
    for who, adapter in (("base", None), ("dual", "adapters/bonus/dual")):
        run = load(bonus / f"b2/{who}-orders.json")
        assert run["task_ids"] == sorted(manifest["ids"]) and run["k"] == before["k"]
        assert (run["mode"], run["n_shots"], run["temperature"], run["adapter"]) == ("zero", 0, before["temperature"], adapter)
        assert all(trial["ok"] == (trial["score"] >= manifest["pass_threshold"]) for trial in run["trials"])
        orders[who] = metrics(run)
    orders["delta"] = round(orders["dual"]["pass_k"] - orders["base"]["pass_k"], 4)

    attention = load(bonus / "b3/tool.json")
    budget = load(bonus / "b3/budget.json")
    assert attention["adapter"] == "adapters/bonus/attention"
    assert all(attention[key] == before[key] for key in ("task_ids", "k", "mode", "temperature", "batch_size"))
    assert budget["parameters_per_rank"] == sum(sum(shape) for shape in budget["target_shapes"].values())
    assert budget["attention_params"] == budget["rank"] * budget["parameters_per_rank"]
    assert budget["all_linear_params"] == load(root / "train_meta.json")["trainable_params"]
    assert abs(budget["delta_percent"]) < 1.0
    assert (budget["all_linear_pass_k"], budget["all_linear_tokens_per_solved"]) == (before["pass_k"], before["tokens_per_solved"])
    att_metrics = metrics(attention)
    assert (budget["attention_pass_k"], budget["attention_tokens_per_solved"]) == (
        att_metrics["pass_k"], att_metrics["tokens_per_solved"])

    with_kwargs = load(root / "export-n21-Q4_K_M.json")
    without_kwargs = load(bonus / "b4/without-template-kwargs.json")
    template = load(bonus / "b4/comparison.json")
    assert all(with_kwargs[key] == without_kwargs[key] for key in ("task_ids", "k", "mode", "temperature", "batch_size", "sha256"))
    assert with_kwargs["template_kwargs_sent"] and not without_kwargs["template_kwargs_sent"]
    assert template["sha256"] == with_kwargs["sha256"]
    assert template["delta"] == round(without_kwargs["pass_k"] - with_kwargs["pass_k"], 4)
    for key, run in (("with_template_kwargs", with_kwargs), ("without_template_kwargs", without_kwargs)):
        assert template[key] == metrics(run) | {"template_kwargs_sent": run["template_kwargs_sent"], "format": run["format"]}
    return {"b2": {"dual": dual, "orders": orders}, "b3": att_metrics, "b4": template}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-export", action="store_true")
    ap.add_argument("--with-bonus", action="store_true")
    args = ap.parse_args()
    root = data.ROOT / "results"
    adapted, report = compare(root)
    if args.with_export:
        report["export"] = export_metrics(root, adapted)
    if args.with_bonus:
        report["bonus"] = bonus_metrics(root, adapted)
    print(json.dumps(report, ensure_ascii=False, indent=2))
