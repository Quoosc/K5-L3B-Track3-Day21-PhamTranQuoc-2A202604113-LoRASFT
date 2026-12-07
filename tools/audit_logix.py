"""Record the released LogiX split and the rows that can reach training."""

import hashlib
import json
from collections import Counter, defaultdict

from labkit import data, evaluate


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    tasks = data.load_tasks()
    by_id = {task["task_id"]: task for task in tasks}
    assert len(by_id) == len(tasks), "duplicate task IDs"
    ids = data.split_ids(tasks)
    pool, funnel = data.load_pool()
    rows = [row for trajectory in pool for row in data.decision_rows(trajectory)]
    data.assert_no_leak(rows, tasks)
    assert all(row["contract"] == by_id[row["task_id"]]["contract"] for row in rows)
    sql_groups = defaultdict(set)
    for task in tasks:
        if task["contract"] == "sql":
            sql_groups[task["gold_sql"]].add(task["split"])

    train_ids = {row["task_id"] for row in rows}
    demos = {
        contract: [example["task_id"] for example in evaluate.few_shot_examples(contract, "few")]
        for contract in ("tool", "sql")
    }
    report = {
        "input_sha256": {
            name: sha256(data.ROOT / "data" / name)
            for name in ("tasks.jsonl", "trajectories.jsonl")
        },
        "tasks": {
            contract: dict(Counter(task["split"] for task in tasks if task["contract"] == contract))
            for contract in ("tool", "sql")
        },
        "funnel": funnel,
        "trajectories_after_dedupe": dict(Counter(t["contract"] for t in pool)),
        "decision_rows": dict(Counter(row["contract"] for row in rows)),
        "train_dev_id_overlap": len(ids["train"] & ids["dev"]),
        "row_dev_id_overlap": len(train_ids & ids["dev"]),
        "sql_gold_groups": len(sql_groups),
        "sql_gold_groups_crossing_splits": sum(len(splits) > 1 for splits in sql_groups.values()),
        "few_shot_train_ids": demos,
    }
    assert report["train_dev_id_overlap"] == report["row_dev_id_overlap"] == 0
    assert report["sql_gold_groups_crossing_splits"] == 0
    assert all(set(demo_ids) <= ids["train"] for demo_ids in demos.values())
    body = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (data.ROOT / "results/data_audit.json").write_text(body, encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
