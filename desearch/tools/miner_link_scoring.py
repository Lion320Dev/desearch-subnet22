"""
Per-link labels for ScraperStreamingSynapse.miner_link_scores.

`MinerScorePenaltyModel` (validator) compares each miner label to the same
`score_to_contextual_relevance(extracted_score)` used when building grouped
twitter/search reward dicts. Mismatches apply a penalty that was historically
easy to confuse with “summary rule” logging when penalty names collided.

This module mirrors validator evaluation:
  - Same prompts as Twitter/Web relevance rewards (LinkContentPrompt /
    SearchSummaryRelevancePrompt), same `extract_score` parsing.
  - Same LLM routing as `RewardLLM.get_scores` (gpt-4o-mini for OPENAI_GPT4_MINI).
  - Same mapping via `score_to_contextual_relevance` from miner_score_penalty.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

import bittensor as bt

from desearch.protocol import ContextualRelevance, ScoringModel
from desearch.utils import call_openai, clean_text
from neurons.validators.penalty.miner_score_penalty import score_to_contextual_relevance
from neurons.validators.utils.prompts import LinkContentPrompt, SearchSummaryRelevancePrompt


def api_model_for_scoring(scoring_model: Optional[ScoringModel]) -> str:
    """
    Match neurons.validators.reward.reward_llm.RewardLLM.get_scores model choice.
    OPENAI_GPT4_MINI uses hardcoded gpt-4o-mini; other enum values use Chutes on
    the validator — we pass the enum value through OpenRouter/OpenAI here.
    """
    if scoring_model is None:
        return "gpt-4o-mini"
    if scoring_model == ScoringModel.OPENAI_GPT4_MINI:
        return "gpt-4o-mini"
    return str(scoring_model.value)


def _relevance_from_validator_numeric_score(raw_score: float) -> ContextualRelevance:
    """
    Map the same float stored in grouped_val_score_responses[link] to the enum
    the penalty compares against. Rubric uses 2 / 5 / 9; other outputs snap to
    the nearest tier so we still emit a valid label when the LLM returns 0–10.
    """
    s = float(raw_score)
    r = score_to_contextual_relevance(s)
    if r is not None:
        return r
    nearest = min((2.0, 5.0, 9.0), key=lambda x: abs(x - s))
    r2 = score_to_contextual_relevance(nearest)
    return r2 if r2 is not None else ContextualRelevance.MEDIUM


def _twitter_rows(raw: Any) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    tweets = raw[0] if isinstance(raw, tuple) else raw
    if not isinstance(tweets, list):
        return []
    return [t for t in tweets if isinstance(t, dict)]


async def _score_one_tweet(
    prompt: str,
    tweet: Dict[str, Any],
    api_model: str,
    scoring_system_message: Optional[str],
    sem: asyncio.Semaphore,
) -> Optional[tuple[str, ContextualRelevance]]:
    tid = tweet.get("id")
    if tid is None:
        return None
    key = str(tid)
    text = tweet.get("text") or ""
    if not text.strip():
        return key, ContextualRelevance.LOW

    async with sem:
        scoring_prompt = LinkContentPrompt()
        body = clean_text(text)
        user_content = scoring_prompt.text(prompt, body)
        messages = [
            {
                "role": "system",
                "content": scoring_system_message
                or scoring_prompt.get_system_message(),
            },
            {"role": "user", "content": user_content},
        ]
        reply = await call_openai(messages, temperature=0.0001, model=api_model)
        score = scoring_prompt.extract_score(reply or "")
        return key, _relevance_from_validator_numeric_score(score)


async def _score_one_link_row(
    prompt: str,
    title: str,
    link: str,
    snippet: str,
    api_model: str,
    scoring_system_message: Optional[str],
    sem: asyncio.Semaphore,
) -> tuple[str, ContextualRelevance]:
    async with sem:
        scoring_prompt = SearchSummaryRelevancePrompt()
        body = clean_text(f"Title: {title}, Description: {snippet}")
        user_content = scoring_prompt.text(prompt, body)
        messages = [
            {
                "role": "system",
                "content": scoring_system_message
                or scoring_prompt.get_system_message(),
            },
            {"role": "user", "content": user_content},
        ]
        reply = await call_openai(messages, temperature=0.0001, model=api_model)
        score = scoring_prompt.extract_score(reply or "")
        return str(link), _relevance_from_validator_numeric_score(score)


async def compute_miner_link_scores(
    *,
    prompt: str,
    manual_tool_names: List[str],
    raw_tool_results: Dict[str, Any],
    normalize_web: Callable[[Any], List[Dict[str, Any]]],
    normalize_link_rows: Callable[[Any], List[Dict[str, Any]]],
    normalize_youtube: Callable[[Any], List[Dict[str, Any]]],
    normalize_wikipedia: Callable[[Any], List[Dict[str, Any]]],
    normalize_arxiv: Callable[[Any], List[Dict[str, Any]]],
    scoring_model: Optional[ScoringModel],
    scoring_system_message: Optional[str],
) -> Dict[str, str]:
    api_model = api_model_for_scoring(scoring_model)
    sem = asyncio.Semaphore(8)
    tasks: List[asyncio.Task] = []

    if "Twitter Search" in manual_tool_names:
        raw = raw_tool_results.get("Twitter Search")
        for tw in _twitter_rows(raw):
            tasks.append(
                asyncio.create_task(
                    _score_one_tweet(
                        prompt,
                        tw,
                        api_model,
                        scoring_system_message,
                        sem,
                    )
                )
            )

    def add_link_tasks(rows: List[Dict[str, Any]]):
        for row in rows:
            link = row.get("link")
            if not link:
                continue
            tasks.append(
                asyncio.create_task(
                    _score_one_link_row(
                        prompt,
                        str(row.get("title", "")),
                        str(link),
                        str(row.get("snippet", "")),
                        api_model,
                        scoring_system_message,
                        sem,
                    )
                )
            )

    if "Web Search" in manual_tool_names:
        add_link_tasks(normalize_web(raw_tool_results.get("Web Search")))
    if "Wikipedia Search" in manual_tool_names:
        add_link_tasks(normalize_wikipedia(raw_tool_results.get("Wikipedia Search")))
    if "Youtube Search" in manual_tool_names:
        add_link_tasks(normalize_youtube(raw_tool_results.get("Youtube Search")))
    if "ArXiv Search" in manual_tool_names:
        add_link_tasks(normalize_arxiv(raw_tool_results.get("ArXiv Search")))
    if "Reddit Search" in manual_tool_names:
        add_link_tasks(normalize_link_rows(raw_tool_results.get("Reddit Search")))
    if "Hacker News Search" in manual_tool_names:
        add_link_tasks(normalize_link_rows(raw_tool_results.get("Hacker News Search")))

    out: Dict[str, str] = {}
    if not tasks:
        return out

    results = await asyncio.gather(*tasks, return_exceptions=True)
    for res in results:
        if isinstance(res, Exception):
            bt.logging.warning(f"miner_link_scoring task failed: {res}")
            continue
        if res is None:
            continue
        key, rel = res
        out[key] = rel.value
    return out
