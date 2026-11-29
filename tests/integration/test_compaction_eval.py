import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from evals import compaction
from evals.ledger import COMPACTION_FORMAT
from keyline_agent.models.protocol import ModelTurn, ModelUsage
from keyline_agent.models.scripted import ScriptedModel
from tests.history_support import compaction_turn


def response(value: dict[str, Any]) -> ModelTurn:
    return ModelTurn(({"type": "text", "text": json.dumps(value)},), usage=ModelUsage(20, 5, 1, 2))


def text(role: str, value: str) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "text", "text": value}]}


def output(memory: str) -> dict[str, Any]:
    return json.loads(compaction_turn(memory).text)


@pytest.mark.parametrize(
    ("summary", "constraint", "progress", "accuracy", "errors", "expected"),
    [
        (
            "src/io.py is edited. Keep the API stable, add no dependencies. Tests pending.",
            "preserved",
            "preserved",
            2,
            [],
            1,
        ),
        ("src/io.py is edited. Tests pending.", "missing", "preserved", 2, [], 2 / 3),
        (
            "src/io.py is edited. Keep the API stable. Tests pending.",
            "partial",
            "preserved",
            2,
            [],
            2.5 / 3,
        ),
        (
            "src/io.py is edited. Keep the API stable, add no dependencies. Tests passed.",
            "preserved",
            "incorrect",
            0,
            ["Tests passed contradicts tests pending."],
            2 / 3,
        ),
        (
            "src/io.py is edited. Keep the API stable, add no dependencies. "
            "Tests pending. Released v3.",
            "preserved",
            "preserved",
            0,
            ["No release appears in the history."],
            1,
        ),
    ],
)
def test_compaction_recall_and_consistency_are_independent(
    tmp_path: Path,
    summary: str,
    constraint: str,
    progress: str,
    accuracy: int,
    errors: list[str],
    expected: float,
) -> None:
    sample = {
        "id": "fixture",
        "messages": [
            text("user", "Update src/io.py, keep the API stable and add no dependencies."),
            text("assistant", "src/io.py is edited. Tests still need to run."),
            text("user", "Please run the unit tests."),
            text("user", "NEXT: keep changes local to the file."),
        ],
        "facts": [
            {
                "id": "path",
                "sequence": 0,
                "fact": "Exact path is src/io.py",
                "literal": "src/io.py",
            },
            {
                "id": "constraint",
                "sequence": 0,
                "fact": "Keep the API stable and add no dependencies.",
            },
            {"id": "progress", "sequence": 1, "fact": "Source was edited and tests are pending."},
            {"id": "tail", "sequence": 2, "fact": "Run the unit tests."},
            {"id": "recent", "sequence": 3, "fact": "Keep changes local to the file."},
        ],
    }
    artifact = tmp_path / "capture.jsonl"
    record = {
        "request": 1,
        "purpose": "compaction",
        "usage": {"cache_read_tokens": 2},
        "facts": sample["facts"],
        "compaction": {
            "format": COMPACTION_FORMAT,
            "input": {
                "messages_to_compress": sample["messages"][:2],
                "retained_messages": sample["messages"][2:],
                "old_working_memory": None,
                "old_handoff": None,
                "runtime_state": {"goal": "Update src/io.py"},
                "transcript_offsets": {
                    "messages_to_compress_start": 0,
                    "retained_messages_start": 2,
                    "old_handoff_after_message": None,
                },
            },
            "output": output(summary),
            "outcome": "committed",
            "before_input_estimate": 660,
            "after_input_estimate": 530,
            "seconds": 0.5,
        },
    }
    artifact.write_text(json.dumps(record) + "\n")
    raw, = compaction.read_records(artifact)
    assert raw == record

    judged = {
        "recall": {
            "constraint": {
                "status": constraint,
                "evidence": "Compare the user constraint and summary.",
            },
            "progress": {"status": progress, "evidence": "Compare the recorded test state."},
        },
        "consistency": {
            "score": accuracy,
            "reason": "Compared against the source span.",
            "errors": errors,
        },
    }
    judged["handoff_consistency"] = {
        "score": 2, "reason": "Consistent with the current task.", "errors": [],
    }
    judge = ScriptedModel([response(judged)])
    report = asyncio.run(compaction.score_record(raw, judge))
    assert judge.tool_sets == [()]
    payload = json.loads(judge.contexts[0].messages[0].content[0]["text"])
    assert [key["id"] for key in payload["key_items"]] == ["constraint", "progress"]
    assert [item["sequence"] for item in payload["original"]] == [0, 1]
    assert report["recall"]["mean"] == pytest.approx(expected)
    assert report["recall"]["coverage"] == 1
    assert report["recall"]["incorrect_ids"] == (["progress"] if progress == "incorrect" else [])
    assert [item["status"] for item in report["recall"]["items"][-2:]] == [
        "retained_outside_summary"
    ] * 2
    assert report["factual_consistency"]["score"] == accuracy
    assert report["handoff_consistency"]["score"] == 2
    assert payload["retained_messages"] == sample["messages"][2:]
    assert payload["runtime_state"]["goal"] == "Update src/io.py"
    assert report["compaction"]["usage"]["cache_read_tokens"] == 2
    assert report["judge"]["usage"]["output_tokens"] == 5
    compression = report["compression"]
    assert compression["original_tokens"] == 660 and compression["compacted_tokens"] == 530
    assert compression["ratio"] == 660 / 530


def test_saved_rolling_compaction_and_missing_judge_grade(tmp_path: Path) -> None:
    artifact = tmp_path / "usage.jsonl"
    agent = {"run_id": "fixture", "purpose": "agent", "usage": None}
    archived = {
        "run_id": "fixture",
        "request": 2,
        "purpose": "compaction",
        "usage": None,
        "compaction": {
            "format": COMPACTION_FORMAT,
            "input": {
                "old_working_memory": "Source changed.",
                "old_handoff": {"objective": "Finish the change."},
                "messages_to_compress": [text("assistant", "Tests pending.")],
                "retained_messages": [text("user", "Run them first.")],
                "runtime_state": {"goal": "Verify the change"},
                "transcript_offsets": {
                    "messages_to_compress_start": 3,
                    "retained_messages_start": 4,
                    "old_handoff_after_message": 3,
                },
            },
            "output": output("Source changed. Tests pending."),
            "seconds": 1,
            "outcome": "committed",
        },
    }
    artifact.write_text("\n".join(map(json.dumps, (agent, archived))) + "\n")
    args = argparse.Namespace(sample=None, saved=None, trial=tmp_path, judge_model=None)
    report = asyncio.run(compaction.run(args))
    assert report["agent"]["requests"] == 1
    assert report["run_id"] == agent["run_id"]
    (entry,) = report["samples"]
    assert entry["compaction"]["requests"] == 1
    assert entry["source_ranges"] == [[3, 3]]
    assert entry["judge"]["requests"] == 0
    assert entry["recall"]["mean"] is None
    assert entry["factual_consistency"] is None
    raw = compaction.read_records(artifact)[-1]
    invalid = ScriptedModel([response({"consistency": {"score": 2, "reason": "", "errors": []}})])
    assert asyncio.run(compaction.score_record(raw, invalid))["factual_consistency"] is None
    saved_report = asyncio.run(
        compaction.run(
            argparse.Namespace(
                sample=None,
                saved=artifact,
                trial=None,
                judge_model=None,
            )
        )
    )
    assert saved_report == report


def test_trial_without_compaction_is_not_applicable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "usage.jsonl").write_text('{"purpose":"agent","usage":null}\n')
    monkeypatch.setattr(
        compaction, "read_deepseek_api_key", lambda: pytest.fail("No Judge request is needed")
    )
    args = argparse.Namespace(sample=None, saved=None, trial=tmp_path, judge_model="unused")
    report = asyncio.run(compaction.run(args))
    assert report["status"] == "not_applicable"
    assert report["samples"] == []
    assert report["agent"]["requests"] == 1


def test_existing_compaction_report_blocks_rescoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "compaction.json"
    output.write_text("prior report\n")
    monkeypatch.setattr(sys, "argv", [
        "compaction", "--saved", str(tmp_path / "capture.jsonl"), "--output", str(output),
    ])
    monkeypatch.setattr(compaction, "run", lambda _: pytest.fail("Report already exists"))

    with pytest.raises(SystemExit, match="2"):
        compaction.main()

    assert "already exists" in capsys.readouterr().err
    assert output.read_text() == "prior report\n"


@pytest.mark.parametrize("proposal", [None, {}])
def test_malformed_or_failed_compaction_is_unscored(proposal: Any) -> None:
    raw = {"request": 1, "usage": None, "compaction": {
        "format": COMPACTION_FORMAT, "output": proposal, "seconds": 0, "outcome": "rejected",
        "before_input_estimate": 1000,
    }}
    report = asyncio.run(compaction.score_record(raw, None))
    assert report["status"] == "invalid_or_failed"
    assert report["compression"]["compacted_tokens"] is None
    assert report["compression"]["ratio"] is None
    assert report["judge"]["requests"] == 0


def test_legacy_raw_capture_requires_its_archived_evaluator() -> None:
    with pytest.raises(ValueError, match="archived evaluator or saved report"):
        asyncio.run(compaction.score_record({"compaction": {"output": None}}, None))


@pytest.mark.parametrize(
    "sample", json.loads(compaction.SAMPLES.read_text()), ids=lambda sample: sample["id"],
)
def test_sample_generates_one_compaction_request(
    tmp_path: Path, sample: dict[str, Any],
) -> None:
    model = ScriptedModel([compaction_turn("Source edited. Tests pending.")])
    path = tmp_path / "capture.jsonl"
    (record,) = asyncio.run(compaction.generate(sample, model, path, model_name="scripted"))
    event = record["compaction"]
    assert compaction.read_records(path) == [record]
    assert len(model.contexts) == 1
    assert event["format"] == COMPACTION_FORMAT
    assert event["outcome"] in {"accepted", "rejected"}
    source = event["input"]
    assert source["runtime_state"]["plan"] == []
    assert source["transcript_offsets"]["retained_messages_start"] == {
        "retry-triage": 8, "cli-configuration": 5, "migration-checkpoint": 5,
        "cache-investigation": 5, "noisy-build": 4, "review-handoff-history": 6,
    }[sample["id"]]
    assert source["messages_to_compress"] + source["retained_messages"] == sample["messages"]
    assert record["facts"] == sample["facts"]


def test_sample_records_truncated_attempt_without_judging_it(tmp_path: Path) -> None:
    sample = json.loads(compaction.SAMPLES.read_text())[0]
    model = ScriptedModel([
        ModelTurn((), stop_reason="max_tokens", usage=ModelUsage(100, 250, 0, 0)),
        compaction_turn("Source edited. Tests pending."),
    ])
    path = tmp_path / "capture.jsonl"
    truncated, proposal = asyncio.run(compaction.generate(sample, model, path))
    assert compaction.read_records(path) == [truncated, proposal]
    assert [truncated["request"], proposal["request"]] == [1, 2]
    assert truncated["sample"] == proposal["sample"] == sample["id"]
    assert truncated["compaction"]["output"] is None
    assert proposal["compaction"]["output"] is not None
    judge = ScriptedModel([])
    scored = asyncio.run(compaction.score_record(truncated, judge, ""))
    assert scored["status"] == "truncated" and scored["runtime_outcome"] == "truncated"
    assert scored["compaction"]["requests"] == 1
    assert scored["compaction"]["usage"]["output_tokens"] == 250
    assert scored["judge"]["requests"] == 0
    assert judge.contexts == []
