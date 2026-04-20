"""
Local test runner for smart_scraper synapse streaming.

This script executes ScraperMiner.smart_scraper directly (no bittensor networking)
and captures emitted ASGI events so you can verify that streaming works end-to-end.

Example:
  python test_smart_scraper_synapse.py \
    --prompt "latest bittensor subnet news" \
    --tools "Twitter Search"
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _DummyMinerModelConfig:
    openai_summary_model: str = "gpt-4o-mini"
    openai_query_model: str = "gpt-4o-mini"
    openai_fix_query_model: str = "gpt-4o-mini"


@dataclass
class _DummyConfig:
    miner: _DummyMinerModelConfig = field(default_factory=_DummyMinerModelConfig)


class _DummyMiner:
    def __init__(self) -> None:
        self.config = _DummyConfig()


def _run_validator_checks(
    *,
    raw_messages: list[dict[str, Any]],
    parsed_events: list[dict[str, Any]],
    completion_text: str,
    min_completion_chars: int,
) -> tuple[list[tuple[str, bool, str]], bool]:
    checks: list[tuple[str, bool, str]] = []

    completion_events = [e for e in parsed_events if e.get("type") == "completion"]
    more_body_false_count = sum(1 for m in raw_messages if m.get("more_body") is False)
    unknown_events = [
        e for e in parsed_events if e.get("type") not in {"text", "completion", "tweets", "search"}
    ]
    malformed_events = [
        e for e in parsed_events if not isinstance(e.get("type"), str) or "content" not in e
    ]

    checks.append(
        (
            "asgi_messages_present",
            len(raw_messages) > 0,
            f"messages={len(raw_messages)}",
        )
    )
    checks.append(
        (
            "completion_event_present",
            len(completion_events) > 0,
            f"completion_events={len(completion_events)}",
        )
    )
    checks.append(
        (
            "completion_non_empty",
            len(completion_text.strip()) >= min_completion_chars,
            f"completion_chars={len(completion_text.strip())} min_required={min_completion_chars}",
        )
    )
    checks.append(
        (
            "stream_closed",
            more_body_false_count >= 1,
            f"more_body_false_messages={more_body_false_count}",
        )
    )
    checks.append(
        (
            "event_schema_valid",
            len(malformed_events) == 0,
            f"malformed_events={len(malformed_events)}",
        )
    )
    checks.append(
        (
            "event_types_supported",
            len(unknown_events) == 0,
            f"unknown_event_types={sorted({str(e.get('type')) for e in unknown_events})}",
        )
    )

    all_passed = all(status for _, status, _ in checks)
    return checks, all_passed


async def _run_once(args: argparse.Namespace) -> int:
    from desearch.protocol import ResultType, ScraperStreamingSynapse
    from neurons.miners.scraper_miner import ScraperMiner

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    if not tools:
        raise SystemExit("No tools provided. Example: --tools 'Twitter Search'")

    synapse = ScraperStreamingSynapse(
        prompt=args.prompt,
        tools=tools,
        result_type=ResultType.LINKS_WITH_FINAL_SUMMARY.value,
        language=args.language,
        region=args.region,
        system_message=args.system_message,
    )

    miner = ScraperMiner(miner=_DummyMiner())

    raw_messages: list[dict[str, Any]] = []
    parsed_events: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        raw_messages.append(message)
        body = message.get("body", b"")
        if isinstance(body, bytes):
            body_text = body.decode("utf-8", errors="replace")
        else:
            body_text = str(body)

        if not body_text:
            return

        try:
            payload = json.loads(body_text)
            if isinstance(payload, dict):
                parsed_events.append(payload)
        except json.JSONDecodeError:
            # Ignore non-JSON streaming chunks.
            pass

    await miner.smart_scraper(synapse=synapse, send=send)

    type_counts: dict[str, int] = {}
    completion_text = ""
    for event in parsed_events:
        event_type = str(event.get("type", "unknown"))
        type_counts[event_type] = type_counts.get(event_type, 0) + 1
        if event_type == "completion":
            completion_text = str(event.get("content", ""))

    print("=== Smart Scraper Synapse Test ===")
    print(f"prompt: {args.prompt}")
    print(f"tools: {tools}")
    print(f"asgi_messages: {len(raw_messages)}")
    print(f"parsed_events: {len(parsed_events)}")
    print(f"event_type_counts: {type_counts}")

    if completion_text:
        print(f"completion_chars: {len(completion_text)}")
        preview = completion_text[: args.preview_chars].replace("\n", " ")
        print(f"completion_preview: {preview}")
    else:
        print("completion_chars: 0")
        print("completion_preview: <none>")

    checks, all_passed = _run_validator_checks(
        raw_messages=raw_messages,
        parsed_events=parsed_events,
        completion_text=completion_text,
        min_completion_chars=args.min_completion_chars,
    )
    print("\n=== Validator-like Checks ===")
    for name, status, details in checks:
        mark = "PASS" if status else "FAIL"
        print(f"[{mark}] {name} | {details}")

    if args.require_completion and not completion_text:
        print("FAIL: no completion event content captured.")
        return 1

    if not all_passed:
        print("FAIL: one or more validator checks failed.")
        return 1

    print("PASS: all validator checks passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        default="how people use YouTube rules for AI-generated content with examples",
        required=False,
        help="Prompt for ScraperStreamingSynapse.",
    )
    parser.add_argument(
        "--tools",
        default="Twitter Search,Youtube Search",
        help="Comma-separated tools (e.g. 'Twitter Search,Web Search').",
    )
    parser.add_argument("--language", default="en")
    parser.add_argument("--region", default="us")
    parser.add_argument("--system-message", default="")
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=300,
        help="How many completion characters to preview.",
    )
    parser.add_argument(
        "--min-completion-chars",
        type=int,
        default=50,
        help="Minimum completion size required by validator-like checks.",
    )
    parser.add_argument(
        "--require-completion",
        action="store_true",
        default=False,
        help="Fail if completion event is missing/empty.",
    )
    return asyncio.run(_run_once(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
