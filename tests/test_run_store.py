import json

from pico.run_store import RunStore
from pico.task_state import STOP_REASON_FINAL_ANSWER_RETURNED, TaskState


def test_run_store_creates_run_directory_and_state_file(tmp_path):
    store = RunStore(tmp_path / ".pico" / "runs")
    state = TaskState.create(run_id="run_001", task_id="task_001", user_request="Inspect the repo.")

    run_dir = store.start_run(state)

    assert run_dir == store.run_dir(state.run_id)
    assert run_dir.exists()
    persisted = json.loads((run_dir / "task_state.json").read_text(encoding="utf-8"))
    assert persisted["task_id"] == "task_001"
    assert persisted["run_id"] == "run_001"
    assert persisted["user_request"] == "Inspect the repo."


def test_run_store_appends_trace_jsonl(tmp_path):
    store = RunStore(tmp_path / ".pico" / "runs")
    state = TaskState.create(run_id="run_002", task_id="task_002", user_request="Trace the run.")
    store.start_run(state)

    store.append_trace(state, {"event": "run_started", "created_at": "2026-04-07T00:00:00+00:00"})
    store.append_trace(
        state.run_id,
        {
            "event": "prompt_built",
            "created_at": "2026-04-07T00:00:01+00:00",
            "prompt_metadata": {"prompt_chars": 128, "secret_env_count": 1},
        },
    )
    store.append_trace(state.run_id, {"event": "run_finished", "created_at": "2026-04-07T00:00:02+00:00"})

    lines = (store.trace_path(state.run_id)).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["event"] == "run_started"
    assert json.loads(lines[1])["event"] == "prompt_built"
    assert json.loads(lines[2])["event"] == "run_finished"


def test_run_store_writes_report_json(tmp_path):
    store = RunStore(tmp_path / ".pico" / "runs")
    state = TaskState.create(run_id="run_003", task_id="task_003", user_request="Report the run.")
    store.start_run(state)
    state.finish_success("Done.")

    store.write_task_state(state)
    store.write_report(state, {"task_state": state.to_dict(), "stop_reason": state.stop_reason})

    report = json.loads(store.report_path(state.run_id).read_text(encoding="utf-8"))
    assert report["stop_reason"] == STOP_REASON_FINAL_ANSWER_RETURNED
    assert report["task_state"]["final_answer"] == "Done."


def test_run_store_tolerates_missing_final_report(tmp_path):
    store = RunStore(tmp_path / ".pico" / "runs")
    state = TaskState.create(run_id="run_004", task_id="task_004", user_request="Crash before finalize.")

    store.start_run(state)
    store.append_trace(state, {"event": "run_started"})

    assert store.trace_path(state.run_id).exists()
    assert not store.report_path(state.run_id).exists()


def test_run_store_generates_multiple_runs(tmp_path):
    """Generate a richer artifact tree that is also easy to inspect manually."""
    store = RunStore(tmp_path / ".pico" / "runs")
    requests = [
        "Inspect the project structure.",
        "Find the login implementation.",
        "Patch the login validation.",
        "Run the login tests.",
        "Summarize the completed changes.",
    ]

    for index, user_request in enumerate(requests, start=1):
        run_id = f"run_{index:03d}"
        state = TaskState.create(
            run_id=run_id,
            task_id=f"task_{index:03d}",
            user_request=user_request,
        )
        store.start_run(state)

        events = [
            {"event": "run_started", "run_id": run_id},
            {
                "event": "prompt_built",
                "prompt_metadata": {
                    "prompt_chars": 1000 + index * 100,
                    "memory_chars": 200 + index * 10,
                },
            },
            {"event": "model_requested", "attempt": 1},
            {
                "event": "tool_executed",
                "name": "read_file",
                "args": {"path": f"pico/example_{index}.py"},
                "result": f"Example tool result for run {index}.",
            },
            {
                "event": "checkpoint_created",
                "checkpoint_id": f"ckpt_{index:03d}",
                "trigger": "tool_executed",
            },
            {"event": "run_finished", "status": "completed"},
        ]
        for event in events:
            store.append_trace(state, event)

        state.finish_success(f"Completed request {index}: {user_request}")
        store.write_task_state(state)
        store.write_report(
            state,
            {
                "task_state": state.to_dict(),
                "stop_reason": state.stop_reason,
                "tool_count": 1,
                "trace_event_count": len(events),
            },
        )

    run_directories = sorted(path.name for path in store.root.iterdir())
    assert run_directories == [f"run_{index:03d}" for index in range(1, 6)]
    for run_id in run_directories:
        assert store.task_state_path(run_id).exists()
        assert store.trace_path(run_id).exists()
        assert store.report_path(run_id).exists()
        assert len(store.trace_path(run_id).read_text(encoding="utf-8").splitlines()) == 6

def test_run_store_generates_multiple_runs(tmp_path):
    store = RunStore(tmp_path / ".pico" / "runs")

    requests = [
        "分析项目结构",
        "查找登录代码",
        "修改登录验证",
        "运行登录测试",
        "总结修改结果",
    ]

    for index, user_request in enumerate(requests, start=1):
        run_id = f"run_{index:03d}"
        task_id = f"task_{index:03d}"

        state = TaskState.create(
            run_id=run_id,
            task_id=task_id,
            user_request=user_request,
        )

        store.start_run(state)

        events = [
            {"event": "run_started", "run_id": run_id},
            {
                "event": "prompt_built",
                "prompt_metadata": {
                    "prompt_chars": 1000 + index * 100,
                    "memory_chars": 200 + index * 10,
                },
            },
            {
                "event": "model_requested",
                "attempt": 1,
            },
            {
                "event": "tool_executed",
                "name": "read_file",
                "args": {"path": f"pico/example_{index}.py"},
                "result": f"example result {index}",
            },
            {
                "event": "checkpoint_created",
                "checkpoint_id": f"ckpt_{index:03d}",
                "trigger": "tool_executed",
            },
            {
                "event": "run_finished",
                "status": "completed",
            },
        ]

        for event in events:
            store.append_trace(state, event)

        state.finish_success(
            f"任务 {index} 已经完成：{user_request}"
        )
        store.write_task_state(state)

        store.write_report(
            state,
            {
                "task_state": state.to_dict(),
                "stop_reason": state.stop_reason,
                "tool_count": 1,
                "trace_event_count": len(events),
            },
        )

    run_directories = list(store.root.iterdir())
    assert len(run_directories) == 5
