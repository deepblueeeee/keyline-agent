"""Generate or rescore semantic compaction artifacts without replaying an Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from keyline_agent.config.provider import DeepSeekConfig, read_deepseek_api_key
from keyline_agent.context.budget import ContextBudgetPolicy, compact_json
from keyline_agent.context.compaction import COMPACTION_ATTEMPTS, CompactionResult
from keyline_agent.context.errors import ContextPressureError
from keyline_agent.context.state import SequencedMessage
from keyline_agent.models.base import ModelAdapter, close_model
from keyline_agent.models.deepseek_anthropic import DeepSeekAnthropicModel
from keyline_agent.models.errors import ModelProtocolError, ModelProviderError
from keyline_agent.models.protocol import ModelMessage, ModelTurn
from keyline_agent.runtime.state import Run, Session

from .judge import check_judge_input, judge_json
from .ledger import (
    COMPACTION_FORMAT,
    BudgetedModel,
    CapturedContextManager,
    read_records,
    trial_state,
)

SAMPLES = Path(__file__).with_name("compaction_samples.json")
RUBRIC = Path(__file__).with_name("compaction_prompt.txt")
RECALL = {"preserved": 1, "partial": 0.5, "missing": 0, "incorrect": 0}


UNSCORED_FACT_STATUSES = {"retained_outside_summary", "outside_capture", "boundary_split"}
HISTORICAL_CAPTURE = "Historical compaction capture. Use its archived evaluator or saved report."


async def generate(
    sample: dict[str, Any], model: ModelAdapter, artifact: Path, *, model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Run the real preparation path with a fixed recent-token budget on a public fixture."""
    artifact.touch(mode=0o600, exist_ok=False)
    observer = BudgetedModel(model, artifact, COMPACTION_ATTEMPTS, model_name=model_name)
    policy = ContextBudgetPolicy(
        reserved_output_tokens=2048,
        pressure_trigger_ratio=0,
        protected_recent_tokens=sample["protected_recent_tokens"],
    )
    session = Session(workspace=Path("/testbed"))
    run = Run(
        session_id=session.session_id,
        agent_spec_id="eval-compaction",
    )
    manager = CapturedContextManager(policy, observer)
    with (
        TemporaryDirectory(prefix="keyline-compaction-") as directory,
        trial_state(Path(directory)),
    ):
        manager.ingest_messages(session.context_scope, (
            SequencedMessage(
                i, ModelMessage(message["role"], tuple(message["content"]), run.run_id),
            )
            for i, message in enumerate(sample["messages"])
        ))
        try:
            await manager.prepare(
                session, run, (), model=observer, instructions="Continue the recorded coding task.",
            )
        except (ContextPressureError, ModelProtocolError, ModelProviderError):
            if observer.requests == 0:
                raise
    records = read_records(artifact)
    for record in records:
        record.update(sample=sample["id"], facts=sample["facts"],
                      protected_recent_tokens=policy.protected_recent_tokens)
    artifact.write_text(
        "".join(compact_json(record) + "\n" for record in records), encoding="utf-8",
    )
    return records


def _consistency(response: Any) -> dict[str, Any] | None:
    if (
        isinstance(response, dict)
        and type(response.get("score")) is int
        and 0 <= response["score"] <= 2
        and isinstance(response.get("reason"), str)
        and response["reason"].strip()
        and isinstance(response.get("errors"), list)
        and all(isinstance(item, str) and item.strip() for item in response["errors"])
        and (response["score"] == 2) == (not response["errors"])
    ):
        return response
    return None


def _fact_scope(fact: dict[str, Any], source: dict[str, Any]) -> str | None:
    offsets = source["transcript_offsets"]
    first = offsets["messages_to_compress_start"]
    retained_from = offsets["retained_messages_start"]
    end = max(
        first + len(source["messages_to_compress"]),
        retained_from + len(source["retained_messages"]),
    )
    if not first <= fact["sequence"] < end:
        return "outside_capture"
    if fact["sequence"] >= first + len(source["messages_to_compress"]):
        return "retained_outside_summary"
    if fact["sequence"] == retained_from:
        literal = fact.get("literal")
        if literal:
            removed = literal in compact_json(source["messages_to_compress"][-1])
            retained = literal in compact_json(source["retained_messages"][0])
            if removed != retained:
                return None if removed else "retained_outside_summary"
        return "boundary_split"
    return None


async def score_record(
    record: dict[str, Any], model: ModelAdapter | None, key: str = ""
) -> dict[str, Any]:
    event = record["compaction"]
    if event.get("format") != COMPACTION_FORMAT:
        raise ValueError(HISTORICAL_CAPTURE)
    result: dict[str, Any] = {
        "request": record["request"],
        "sample": record.get("sample"),
        "format": COMPACTION_FORMAT,
        "status": "unscored",
        "runtime_outcome": event.get("outcome"),
        "runtime_error": event.get("runtime_error"),
        "compaction": {"requests": 1, "usage": record["usage"], "seconds": event["seconds"]},
        "judge": {"requests": 0, "usage": None},
        "recall": None,
        "factual_consistency": None,
        "handoff_consistency": None,
        "compression": None,
    }
    before = event.get("before_input_estimate")
    after = event.get("after_input_estimate")
    if before is not None:
        result["compression"] = {
            "scope": "active model input",
            "token_counter": "estimate_model_context/ceil(utf8_bytes/3)",
            "original_tokens": before,
            "compacted_tokens": after,
            "ratio": before / after if after else None,
            "reduction_rate": 1 - after / before if after is not None and before else None,
        }

    output = event.get("output")
    if output is None:
        status = "truncated" if event.get("outcome") == "truncated" else "invalid_or_failed"
        return {**result, "status": status,
                "error": event.get("response_error") or record.get("error")}
    try:
        parsed = CompactionResult.from_turn(ModelTurn(
            ({"type": "text", "text": compact_json(output)},), stop_reason="end_turn",
        ))
    except ContextPressureError as exc:
        return {**result, "status": "invalid_or_failed", "error": str(exc)}
    source = event["input"]
    first = source["transcript_offsets"]["messages_to_compress_start"]
    original = [
        {"sequence": sequence, "message": message}
        for sequence, message in enumerate(source["messages_to_compress"], first)
    ]
    result["source_ranges"] = [[first, first + len(original) - 1]] if original else []
    result["retained_from"] = source["transcript_offsets"]["retained_messages_start"]
    facts = [dict(fact, status=_fact_scope(fact, source)) for fact in record.get("facts", [])]
    summary = parsed.working_memory
    pending = []
    for fact in facts:
        if fact["status"] is not None:
            continue
        if literal := fact.get("literal"):
            fact.update(status="preserved" if literal in summary else "missing", method="literal")
        else:
            pending.append(fact)

    if model is not None:
        payload = {
            "original": original,
            "working_memory": summary,
            "old_working_memory": source["old_working_memory"],
            "key_items": pending,
            "handoff": asdict(parsed.handoff),
            "old_handoff": source["old_handoff"],
            "retained_messages": source["retained_messages"],
            "runtime_state": source["runtime_state"],
            "transcript_offsets": source["transcript_offsets"],
        }
        check_judge_input(json.dumps(payload, ensure_ascii=False), key)
        rubric = RUBRIC.read_text(encoding="utf-8")
        response, usage, error = await judge_json(model, rubric, payload)
        response = response or {}
        result["judge"] = {"requests": 1, "usage": usage, "error": error}
        grades = response.get("recall")
        for fact in pending:
            grade = grades.get(fact["id"]) if isinstance(grades, dict) else None
            if (
                isinstance(grade, dict)
                and grade.get("status") in list(RECALL)
                and isinstance(grade.get("evidence"), str)
                and grade["evidence"].strip()
            ):
                fact.update(status=grade["status"], evidence=grade["evidence"], method="judge")
        result["factual_consistency"] = _consistency(response.get("consistency"))
        result["handoff_consistency"] = _consistency(response.get("handoff_consistency"))
    eligible = [fact for fact in facts if fact["status"] not in UNSCORED_FACT_STATUSES]
    scored = [RECALL[fact["status"]] for fact in eligible if fact["status"] in RECALL]
    result["recall"] = {
        "items": facts,
        "eligible": len(eligible),
        "scored": len(scored),
        "coverage": len(scored) / len(eligible) if eligible else None,
        "mean": mean(scored) if scored else None,
        "complete_rate_among_scored": scored.count(1) / len(scored) if scored else None,
        "incorrect_ids": [fact["id"] for fact in eligible if fact["status"] == "incorrect"],
    }
    consistency_grades = (result["factual_consistency"], result["handoff_consistency"])
    if all(grade is not None for grade in consistency_grades) and len(scored) == len(eligible):
        result["status"] = "scored"
    elif scored or any(grade is not None for grade in consistency_grades):
        result["status"] = "partially_scored"
    return result


async def run(args: argparse.Namespace) -> dict[str, Any]:
    generating = args.sample is not None
    key = read_deepseek_api_key() if generating else ""

    def connect(name: str) -> DeepSeekAnthropicModel:
        return DeepSeekAnthropicModel(
            api_key=key, model=name, max_tokens=2048, max_retries=0, timeout_seconds=60
        )

    if generating:
        samples = json.loads(SAMPLES.read_text())
        sample = next(row for row in samples if row["id"] == args.sample)
        check_judge_input(json.dumps(sample, ensure_ascii=False), key)
        artifact = args.output.with_suffix(".capture.jsonl")
        compactor = connect(args.compaction_model)
        try:
            records = await generate(sample, compactor, artifact, model_name=args.compaction_model)
        finally:
            await close_model(compactor)
    else:
        artifact = args.saved or args.trial / "usage.jsonl"
        records = read_records(artifact) if artifact.is_file() or args.saved else []

    captures = [record for record in records if "compaction" in record]
    if any(record["compaction"].get("format") != COMPACTION_FORMAT for record in captures):
        raise ValueError(HISTORICAL_CAPTURE)
    agent = [record for record in records if record.get("purpose") == "agent"]
    usage: Counter[str] = Counter()
    for record in agent:
        usage.update(record["usage"] or {})
    if any(record["compaction"].get("output") is not None for record in captures):
        judge_name = args.judge_model
    else:
        judge_name = None
    if judge_name and not key:
        key = read_deepseek_api_key()
    judge = connect(judge_name) if judge_name else None
    try:
        scored = [await score_record(record, judge, key) for record in captures]
    finally:
        if judge:
            await close_model(judge)
    return {
        "artifact": str(artifact.resolve()),
        "run_id": records[0].get("run_id") if records else None,
        "rubric": RUBRIC.name,
        "rubric_digest": sha256(RUBRIC.read_bytes()).hexdigest(),
        "status": "evaluated" if captures else "not_applicable",
        "samples": scored,
        "agent": {"requests": len(agent), "usage": dict(usage) or None}
        if generating or agent or captures
        else None,
        "compaction_model": (captures or records)[0].get("model") if records else None,
        "judge_model": args.judge_model,
        "scope": "Working Memory and Handoff proposals; runtime outcome reported separately",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", choices=[row["id"] for row in json.loads(SAMPLES.read_text())])
    source.add_argument("--saved", type=Path)
    source.add_argument("--trial", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compaction-model", default=DeepSeekConfig().model)
    parser.add_argument("--judge-model", help="Score reviewed public or synthetic artifacts")
    parser.add_argument(
        "--live", action="store_true", help="Authorize model requests with the selected data"
    )
    args = parser.parse_args()
    if (args.sample or args.judge_model) and not args.live:
        parser.error("Model requests require --live")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}. Choose a new --output path.")
    try:
        result = asyncio.run(run(args))
    except ValueError as exc:
        parser.error(str(exc))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
