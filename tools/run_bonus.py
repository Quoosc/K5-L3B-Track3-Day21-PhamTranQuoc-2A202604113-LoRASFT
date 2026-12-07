"""Run the independent bonus experiments on the frozen dev slices."""

import argparse
import gc
import json
import os
import random
import runpy
from dataclasses import replace
from itertools import product

from labkit import custom, data, evaluate, export
from labkit.generate import HFBackend, ServerBackend
from labkit.train import Config, train
from tools.audit_logix import sha256
from tools.check_trials import load, metrics

ROOT = data.ROOT
RESULTS = ROOT / "results/bonus"
RANKS = (4, 16, 64)
RATES = (5e-5, 2e-4, 5e-4)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def train_variant(cfg, directory):
    original = ROOT / cfg.out / "train_meta.json"
    if original.exists():
        meta = load(original)
        assert meta["config"] == json.loads(json.dumps(cfg.__dict__)), f"configuration differs at {original}"
    else:
        meta = train(cfg)
    save(directory / "train_meta.json", meta)
    return meta


def release(backend=None):
    import torch

    if backend is not None:
        del backend.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure(path, adapter, runner, ids, k, temperature, batch, **kwargs):
    if path.exists():
        result = load(path)
    else:
        backend = HFBackend(adapter=str(ROOT / adapter) if adapter else None)
        try:
            result = runner(backend, k=k, temperature=temperature, batch_size=batch, **kwargs)
        finally:
            release(backend)
        result.update(adapter=adapter, adapter_origin="student" if adapter else None, evaluation="live", batch_size=batch)
        save(path, result)
    assert (result["task_ids"], result["k"], result["temperature"]) == (sorted(ids), k, temperature)
    assert result["adapter"] == adapter and result["batch_size"] == batch
    metrics(result)
    return result


def order_benchmark(limit):
    generator = ROOT / "examples/free/make_orders.py"
    runpy.run_path(str(generator), run_name="__main__")
    bench = custom.Bench("examples/free/orders.jsonl", default_scorer="json", threshold=1.0)
    seen = set()
    items = []
    shuffled = random.Random(21).sample(bench.items, len(bench.items))
    for item in shuffled:
        prompt = custom.norm(item["prompt"])
        if prompt not in seen:
            seen.add(prompt)
            items.append(item)
        if len(items) == limit:
            break
    assert len(items) == limit
    assert all([m["role"] for m in item["messages"]] == ["system", "user"] and not item["tools"] for item in items)
    pool, _ = data.load_pool()
    train_items = [{"messages": data.episode_messages(t), "group": t["task_id"]} for t in pool]
    check = custom.overlap(train_items, items)
    assert check["exact"] == check["near"] == check["same_group"] == 0, check
    manifest = {
        "ids": [item["id"] for item in items], "seed": 21, "scorer": "json", "pass_threshold": 1.0,
        "generator_sha256": sha256(generator), "data_sha256": sha256(ROOT / bench.spec), "overlap": check,
        "group": "C dùng mẫu câu và sản phẩm. LogiX dùng task ID và kiểm cả trùng prompt bằng chuẩn hoá và cụm 8 từ.",
    }
    manifest_path = RESULTS / "b2/benchmark.json"
    if manifest_path.exists():
        assert load(manifest_path) == manifest, "held-out slice changed"
    else:
        save(manifest_path, manifest)
    return bench, items


def b1(cfg, tool, main, args):
    grid = sorted(product(RANKS, RATES), key=lambda pair: sum(x != y for x, y in zip(pair, (cfg.r, cfg.lr))))
    for rank, rate in grid:
        out = RESULTS / "b1" / f"r{rank}-lr{rate:g}"
        path = out / "tool.json"
        if (rank, rate) == (cfg.r, cfg.lr):
            run, meta = main, load(ROOT / cfg.out / "train_meta.json")
            path = ROOT / "results/adapted-tool-zero.json"
        else:
            adapter = f"adapters/bonus/b1/{out.name}"
            meta = train_variant(replace(cfg, r=rank, lr=rate, out=adapter), out)
            run = measure(path, adapter, evaluate.run, main["task_ids"], args.k, args.temperature, args.batch,
                          tasks=tool, contract="tool", mode="zero")
        yield rank, rate, metrics(run)["pass_k"], run, meta, path


def b2(cfg, tool, sql, args):
    directory = RESULTS / "b2"
    bench, items = order_benchmark(args.orders)
    ids_c = [item["id"] for item in items]
    adapter = "adapters/bonus/dual"
    meta = train_variant(replace(cfg, contracts=("tool", "sql"), out=adapter), directory)
    for contract, mode, tasks in (("tool", "zero", tool), ("sql", "few", sql)):
        yield contract, measure(directory / f"dual-{contract}.json", adapter, evaluate.run,
                                [t["task_id"] for t in tasks], args.k, args.temperature, args.batch,
                                tasks=tasks, contract=contract, mode=mode), meta
    for label, source in (("base", None), ("dual", adapter)):
        yield f"{label}-orders", measure(directory / f"{label}-orders.json", source, custom.evaluate,
                                          ids_c, args.k, args.temperature, args.batch, bench=bench,
                                          items=items, mode="zero", max_new_tokens=160), meta


def b3(cfg, tool, main, args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    directory = RESULTS / "b3"
    base_meta = load(ROOT / cfg.out / "train_meta.json")
    targets = ["q_proj", "v_proj"]
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(cfg.model_id))
    shapes = {name: list(module.weight.shape) for name, module in skeleton.named_modules()
              if name.rsplit(".", 1)[-1] in targets and isinstance(module, torch.nn.Linear)}
    per_rank = sum(sum(shape) for shape in shapes.values())
    rank = round(base_meta["trainable_params"] / per_rank)
    alpha = round(rank * cfg.alpha / cfg.r)
    adapter = "adapters/bonus/attention"
    meta = train_variant(replace(cfg, r=rank, alpha=alpha, target_modules=targets, out=adapter), directory)
    assert meta["trainable_params"] == rank * per_rank
    run = measure(directory / "tool.json", adapter, evaluate.run, main["task_ids"], args.k, args.temperature, args.batch,
                  tasks=tool, contract="tool", mode="zero")
    budget = {
        "target_shapes": shapes, "parameters_per_rank": per_rank, "rank": rank, "alpha": alpha,
        "attention_params": meta["trainable_params"], "all_linear_params": base_meta["trainable_params"],
        "delta_percent": (meta["trainable_params"] / base_meta["trainable_params"] - 1) * 100,
        "attention_pass_k": run["pass_k"], "all_linear_pass_k": main["pass_k"],
        "attention_tokens_per_solved": run["tokens_per_solved"], "all_linear_tokens_per_solved": main["tokens_per_solved"],
    }
    save(directory / "budget.json", budget)
    return budget


def b4(tool):
    directory = RESULTS / "b4"
    main = load(ROOT / "results/export-n21-Q4_K_M.json")
    gguf = ROOT / "out/n21-Q4_K_M.gguf"
    digest = sha256(gguf)
    assert digest == main["sha256"] and main["template_kwargs_sent"]
    filename = directory / "without-template-kwargs.json"
    if filename.exists():
        trial = load(filename)
    else:
        tools = export.llama_tools()
        with export.Server(tools["server"], gguf, gpu_layers=int(os.environ.get("N21_GPU_LAYERS", 0))) as server:
            backend = ServerBackend(server.url, label=gguf.name, template_kwargs=False)
            trial = evaluate.run(backend, tool, "tool", k=main["k"], temperature=main["temperature"],
                                 batch_size=main["batch_size"])
        trial.update(sha256=digest, template_kwargs_sent=False, llama_tag=export.LLAMA_TAG)
        save(filename, trial)
    assert all(trial[key] == main[key] for key in ("task_ids", "k", "temperature", "batch_size", "sha256"))
    assert not trial["template_kwargs_sent"]
    before, after = metrics(main), metrics(trial)
    report = {
        "file": gguf.name, "sha256": digest, "llama_tag": export.LLAMA_TAG,
        "with_template_kwargs": before | {"format": main["format"], "template_kwargs_sent": True},
        "without_template_kwargs": after | {"format": trial["format"], "template_kwargs_sent": False},
        "delta": round(after["pass_k"] - before["pass_k"], 4),
    }
    save(directory / "comparison.json", report)
    return report


def table_b1(cells):
    lines = ["## B1 · Rank × learning rate", "", "| r / LR | 5e-5 | 2e-4 | 5e-4 |", "|---|---:|---:|---:|"]
    by_config = {(rank, rate): score for rank, rate, score, *_ in cells}
    for rank in RANKS:
        values = [f"{by_config[rank, rate]:.2f}" if (rank, rate) in by_config else "chờ" for rate in RATES]
        lines.append(f"| {rank} | {' | '.join(values)} |")
    lines += ["", "| r | LR | α/r | Params | Phút train | Token/PASS | Trial |", "|---:|---:|---:|---:|---:|---:|---|"]
    for rank, rate, _, run, meta, path in cells:
        link = path.relative_to(RESULTS, walk_up=True).as_posix()
        lines.append(f"| {rank} | {rate:g} | {meta['config']['alpha'] / rank:g} | {meta['trainable_params']:,} | "
                     f"{meta['wall_s'] / 60:.2f} | {run['tokens_per_solved'] or '—'} | [JSON]({link}) |")
    anchor = by_config.get((16, 2e-4))
    if anchor is not None:
        lines.append("")
        for rank in (4, 64):
            candidate = by_config.get((rank, 2e-4))
            if candidate is not None:
                lines.append(f"- Tại LR 2e-4, đổi r=16 thành r={rank} làm pass^k thay đổi "
                             f"{100 * (candidate - anchor):+.2f} điểm phần trăm. α/r cũng thay đổi.")
        for rate in (5e-5, 5e-4):
            candidate = by_config.get((16, rate))
            if candidate is not None:
                lines.append(f"- Tại r=16, đổi LR 2e-4 thành {rate:g} làm pass^k thay đổi "
                             f"{100 * (candidate - anchor):+.2f} điểm phần trăm.")
        lines.append("- Phép đo dùng một seed train. Chênh lệch quan sát được có thể thay đổi theo seed.")
    return lines


def table_b2(rows):
    lines = ["## B2 · Train tool và SQL", "", "| Run | pass^k | pass1 | Token/PASS | Trial |", "|---|---:|---:|---:|---|"]
    for name, run, _ in rows:
        filename = name if "orders" in name else f"dual-{name}"
        lines.append(f"| {name} | {run['pass_k']:.2f} | {run['pass1']:.4f} | "
                     f"{run['tokens_per_solved'] or '—'} | [JSON](b2/{filename}.json) |")
    scores = {name: run["pass_k"] for name, run, _ in rows}
    if scores.keys() >= {"base-orders", "dual-orders"}:
        delta = 100 * (scores["dual-orders"] - scores["base-orders"])
        meta = load(RESULTS / "b2/train_meta.json")
        audit = load(ROOT / "results/data_audit.json")
        counts = audit["decision_rows"]
        assert meta["config"]["contracts"] == ["tool", "sql"] and meta["dataset"]["rows"] == sum(counts.values())
        lines += ["", f"Độ thay đổi pass^k của C là {delta:+.2f} điểm phần trăm.",
                  f"Adapter dual học {counts['tool']:,} dòng tool và {counts['sql']:,} dòng SQL từ LogiX. "
                  "C đo trích bốn trường từ đơn hàng tiếng Việt.",
                  "Scorer JSON đối chiếu các trường tham chiếu và có thể chấp nhận trường dư.",
                  "[Benchmark và overlap](b2/benchmark.json) · [Cấu hình train dual](b2/train_meta.json)"]
        lines.append("\nĐối chứng A và B cùng prompt với dual: [base tool zero](../base-tool-zero.json) "
                     "và [base SQL few](../base-sql-few.json).")
    return lines


def table_alternatives(attention, template):
    lines = []
    if attention:
        lines += ["", "## B3 · Attention-only cùng ngân sách", "",
                  f"All-linear r=16 dùng {attention['all_linear_params']:,} tham số. "
                  f"Chỉ q_proj và v_proj tại r={attention['rank']}, α={attention['alpha']} dùng "
                  f"{attention['attention_params']:,} tham số ({attention['delta_percent']:+.2f}%). "
                  f"pass^k là {attention['all_linear_pass_k']:.2f} với all-linear và "
                  f"{attention['attention_pass_k']:.2f} với attention-only.",
                  f"Token/lượt PASS lần lượt là {attention['all_linear_tokens_per_solved'] or '—'} và "
                  f"{attention['attention_tokens_per_solved'] or '—'}.",
                  "Phép đo giữ α/r=2 và số tham số gần nhau. Attention-only tập trung tham số vào q_proj, v_proj. "
                  "Cấu hình all-linear phân bổ cả vào MLP và các phép chiếu attention khác. Phép đo có một seed.",
                  "[Shape và chi phí](b3/budget.json) · [Trial](b3/tool.json) · [Cấu hình train](b3/train_meta.json)"]
    if template:
        before, after = template["with_template_kwargs"], template["without_template_kwargs"]
        lines += ["", "## B4 · Template kwargs", "",
                  f"Cùng Q4_K_M, pass^k đổi từ {before['pass_k']:.2f} thành {after['pass_k']:.2f} "
                  f"({template['delta'] * 100:+.2f} điểm phần trăm) khi bỏ enable_thinking=false. "
                  f"Tỷ lệ định dạng là {before['format']:.2f} → {after['format']:.2f}, "
                  f"tổng token là {before['tokens']:,} → {after['tokens']:,}.",
                  "Bỏ kwargs để template dùng mặc định của model cho phần thinking. "
                  "Cả hai lượt đo dùng cùng server, file GGUF và tham số lấy mẫu.",
                  "[Đối chiếu](b4/comparison.json) · [Có kwargs](../export-n21-Q4_K_M.json) · "
                  "[Bỏ kwargs](b4/without-template-kwargs.json)"]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8, help="same HF evaluation batch as CP3")
    parser.add_argument("--orders", type=int, default=20)
    parser.add_argument("--experiments", nargs="+", choices=("b1", "b2", "b3", "b4"), default=("b2", "b3", "b4"))
    args = parser.parse_args()
    result = load(ROOT / "results/adapted-tool-zero.json")
    sql_result = load(ROOT / "results/adapted-sql-few.json")
    args.k, args.temperature = result["k"], result["temperature"]
    assert args.batch == result.get("batch_size", args.batch)
    cfg = Config(**load(ROOT / "results/train_meta.json")["config"])
    cfg = replace(cfg, contracts=tuple(cfg.contracts))
    assert (cfg.r, cfg.lr, cfg.contracts) == (16, 2e-4, ("tool",))
    tasks = data.load_tasks()
    tool = [t for t in tasks if t["task_id"] in result["task_ids"]]
    sql = [t for t in tasks if t["task_id"] in sql_result["task_ids"]]
    RESULTS.mkdir(parents=True, exist_ok=True)
    save(RESULTS / "protocol.json", {
        "runner_sha256": sha256(ROOT / "tools/run_bonus.py"),
        "command": f"python -X utf8 -m tools.run_bonus --batch {args.batch} --orders {args.orders} "
                   f"--experiments {' '.join(args.experiments)}",
        "k": args.k, "temperature": args.temperature, "tool_ids": result["task_ids"], "sql_ids": sql_result["task_ids"],
    })
    def write_summary():
        cells = [(cfg.r, cfg.lr, result["pass_k"], result, load(ROOT / cfg.out / "train_meta.json"),
                  ROOT / "results/adapted-tool-zero.json")]
        for path in sorted((RESULTS / "b1").glob("*/tool.json")):
            run, meta = load(path), load(path.parent / "train_meta.json")
            cells.append((meta["config"]["r"], meta["config"]["lr"], metrics(run)["pass_k"], run, meta, path))
        rows = []
        for name in ("dual-tool", "dual-sql", "base-orders", "dual-orders"):
            path = RESULTS / "b2" / f"{name}.json"
            if path.exists():
                run = load(path)
                metrics(run)
                rows.append((name.removeprefix("dual-") if "orders" not in name else name, run, None))
        alternatives = []
        for name in ("b3/budget.json", "b4/comparison.json"):
            path = RESULTS / name
            alternatives.append(load(path) if path.exists() else None)
        intro = ["# Bonus Lab 21", "", f"HF, k={args.k}, T={args.temperature}, batch={args.batch}. "
                 f"B1 và B2 dùng lại {len(tool)} ID tool và {len(sql)} ID SQL của CP3.",
                 "Các biến thể dùng seed train 21. B1 giữ α=32 nên α/r thay đổi theo rank.", ""]
        summary = "\n".join(intro + table_b1(cells) + [""] + table_b2(rows) + table_alternatives(*alternatives)) + "\n"
        (RESULTS / "summary.md").write_text(summary, encoding="utf-8")

    write_summary()
    for experiment in args.experiments:
        if experiment == "b2":
            for _ in b2(cfg, tool, sql, args):
                write_summary()
        elif experiment == "b1":
            for _ in b1(cfg, tool, result, args):
                write_summary()
        elif experiment == "b3":
            b3(cfg, tool, result, args)
        elif experiment == "b4":
            b4(tool)
        write_summary()


if __name__ == "__main__":
    main()
