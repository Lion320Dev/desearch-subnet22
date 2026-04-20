"""
Local (Option A) test program for subnet-22:

1) Run the miner's Twitter search implementation (no bittensor networking)
2) Run the validator's Twitter scoring (ground-truth re-scrape + comparisons)

Usage (from repo root):

  export OPENROUTER_API_KEY="..."
  export OPENAI_BASE_URL="https://openrouter.ai/api/v1"   # recommended for OpenRouter
  export APIFY_API_KEY="..."                               # required for Apify-based X scraping
  python scripts/test_twitter_scoring.py --query "bittensor" --count 5

Notes:
  - This script hits live external services (Apify/X), so it can be slow or flaky.
  - The validator scoring builds "ground truth" by re-scraping a sampled tweet URL.
  - First Apify search per unique query is often 15–30s; identical queries within
    TWITTER_SEARCH_CACHE_TTL (default 7200s) reuse the class-level cache and return
    in milliseconds. Use --bench-cache to run the same search twice and print both timings.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
from dataclasses import dataclass
from typing import Any

from desearch.protocol import TwitterSearchSynapse
from desearch.utils import format_text_for_match
from neurons.miners.twitter_search_miner import TwitterSearchMiner, _cache_entry_valid, TWITTER_SEARCH_CACHE_TTL
from neurons.validators.penalty.exponential_penalty import ExponentialTimePenaltyModel
from neurons.validators.penalty.twitter_count_penalty import TwitterCountPenaltyModel
from neurons.validators.reward.reward import BaseRewardEvent
from neurons.validators.reward.twitter_basic_search_content_relevance import (
    INT_DIFF_PERCENT,
    TwitterBasicSearchContentRelevanceModel,
    TWEET_EXACT_MATCH_FIELDS,
    TWEET_NUMERIC_FIELDS,
    USER_EXACT_FIELDS,
    USER_NUMERIC_FIELDS,
)
from test_twitter_scoring_diagnose import diagnose_check_tweet_content, print_failed_checks


@dataclass
class _DummyRewardConfig:
    # Only here so penalty/reward code that reads config won't crash if extended later.
    twitter_content_weight: float = 1.0
    performance_weight: float = 0.0


@dataclass
class _DummyNeuronConfig:
    class neuron:
        device: str = "cpu"

    # dataclasses disallow mutable defaults; use a factory.
    reward: _DummyRewardConfig = None

    def __post_init__(self) -> None:
        if self.reward is None:
            self.reward = _DummyRewardConfig()


class _DummyNeuron:
    # Minimal shape expected by reward / penalty models.
    config = _DummyNeuronConfig()


def _safe_get(d: dict, path: str) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _numeric_close(miner_val: Any, validator_val: Any) -> bool:
    if miner_val is None and validator_val is None:
        return True
    if miner_val is None or validator_val is None:
        return False
    try:
        miner_int = int(miner_val)
        validator_int = int(validator_val)
    except Exception:
        return False
    allowed_diff = max(int(validator_int * INT_DIFF_PERCENT), 10)
    return abs(miner_int - validator_int) <= allowed_diff


def _explain_tweet_match(response: TwitterSearchSynapse) -> None:
    """
    Print a human-readable explanation of what the validator used as ground truth
    and why a miner tweet matched/mismatched.
    """
    validator_tweets = getattr(response, "validator_tweets", None) or []
    miner_results = getattr(response, "results", None) or []

    miner_by_id = {}
    for t in miner_results:
        tid = t.get("id")
        if tid:
            miner_by_id[tid] = t

    if not validator_tweets:
        print("[explain] validator_tweets is empty (ground truth was not fetched).")
        return

    print(f"[explain] ground_truth_count={len(validator_tweets)} (sampled from miner URLs)")
    for i, val_tweet in enumerate(validator_tweets):
        print(f"[explain] --- ground truth tweet #{i+1} ---")
        print(f"[explain] val.id={getattr(val_tweet, 'id', None)}")
        print(f"[explain] val.url={getattr(val_tweet, 'url', None)}")
        val_text = getattr(val_tweet, "text", "") or ""
        print(f"[explain] val.text[0:220]={val_text[:220]!r}")

        miner_tweet = miner_by_id.get(getattr(val_tweet, "id", None))
        if not miner_tweet:
            print("[explain] miner missing this tweet id in results => contributes 0 for this ground-truth tweet")
            continue

        # Compare key fields similar to the reward model.
        failures: list[str] = []

        # Content/text check (normalized)
        miner_text = miner_tweet.get("text", "") or ""
        if format_text_for_match(miner_text) != format_text_for_match(val_text):
            failures.append("text/content mismatch (normalized)")

        # Exact tweet fields
        for f in sorted(TWEET_EXACT_MATCH_FIELDS):
            m = miner_tweet.get(f)
            v = getattr(val_tweet, f, None)
            if m != v:
                failures.append(f"tweet field mismatch: {f} miner={m!r} validator={v!r}")

        # Numeric tweet fields (tolerant)
        for f in sorted(TWEET_NUMERIC_FIELDS):
            m = miner_tweet.get(f)
            v = getattr(val_tweet, f, None)
            if not _numeric_close(m, v):
                failures.append(f"tweet numeric mismatch: {f} miner={m!r} validator={v!r}")

        # User comparisons
        miner_user = miner_tweet.get("user") or {}
        val_user = getattr(val_tweet, "user", None)
        if val_user is None:
            failures.append("validator tweet missing user object")
        else:
            for f in sorted(USER_EXACT_FIELDS):
                m = miner_user.get(f)
                v = getattr(val_user, f, None)
                if m != v:
                    failures.append(f"user field mismatch: {f} miner={m!r} validator={v!r}")
            for f in sorted(USER_NUMERIC_FIELDS):
                m = miner_user.get(f)
                v = getattr(val_user, f, None)
                if not _numeric_close(m, v):
                    failures.append(f"user numeric mismatch: {f} miner={m!r} validator={v!r}")

        if failures:
            print(f"[explain] mismatches={len(failures)}")
            for line in failures[:30]:
                print(f"[explain] - {line}")
            if len(failures) > 30:
                print(f"[explain] ... {len(failures) - 30} more")
        else:
            print("[explain] no mismatches detected for this tweet (by this script's checks)")


def _require_env() -> None:
    if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")):
        raise SystemExit("Missing OPENROUTER_API_KEY or OPENAI_API_KEY.")
    if not os.getenv("APIFY_API_KEY"):
        raise SystemExit("Missing APIFY_API_KEY (required for Apify-based X scraping).")


async def _run_fixture(args: argparse.Namespace) -> int:
    """Load a saved synapse JSON (miner results + validator_tweets) — no Apify calls."""
    with open(args.fixture, encoding="utf-8") as f:
        raw = json.load(f)
    response = TwitterSearchSynapse.model_validate(raw)
    neuron = _DummyNeuron()
    reward_model = TwitterBasicSearchContentRelevanceModel(
        device=neuron.config.neuron.device,
        scoring_type=None,
        neuron=neuron,
    )
    snap = copy.deepcopy(response.model_dump())
    score = reward_model.check_tweet_content(response)
    pristine = TwitterSearchSynapse.model_validate(copy.deepcopy(snap))
    d_score, d_checks = diagnose_check_tweet_content(reward_model, pristine)
    print(f"[score] twitter_basic_search_content_relevance={score}")
    print(f"[score] (fixture) grouped={{0: {score}}}")
    if abs(d_score - score) > 1e-9:
        print(f"[warn] diagnose_score={d_score} check_tweet_content={score}")
    print_failed_checks(d_checks, d_score)
    if args.explain:
        _explain_tweet_match(response)
    return 0


def _print_cache_state(miner: TwitterSearchMiner, label: str = "") -> None:
    """Print a summary of the class-level Twitter search cache."""
    cache = TwitterSearchMiner._results_cache
    tag = f"[cache{' ' + label if label else ''}]"
    if not cache:
        print(f"{tag} empty (0 entries)")
        return
    print(f"{tag} {len(cache)} entr{'y' if len(cache) == 1 else 'ies'}:")
    for key, ent in cache.items():
        import time as _time
        age = _time.time() - ent.get("stored_at", 0)
        ttl = ent.get("ttl", TWITTER_SEARCH_CACHE_TTL)
        remaining = ttl - age
        valid = _cache_entry_valid(ent, TWITTER_SEARCH_CACHE_TTL)
        n = len(ent.get("results") or [])
        status = "VALID" if valid else "EXPIRED"
        print(
            f"{tag}   key={key[:16]}… results={n} age={age:.0f}s ttl={ttl}s "
            f"remaining={max(remaining, 0):.0f}s [{status}]"
        )


async def _run_once(args: argparse.Namespace) -> int:
    # One miner instance → shared Apify client + class-level Twitter search cache.
    miner = TwitterSearchMiner(miner=None)

    query = args.query
    count = args.count
    max_execution_time = 30

    def _make_synapse() -> TwitterSearchSynapse:
        return TwitterSearchSynapse(
            query=query,
            count=count,
            lang=args.lang,
            user=args.user,
            is_image=args.is_image,
            is_video=args.is_video,
            is_quote=args.is_quote,
            verified=args.verified,
            blue_verified=args.blue_verified,
            min_likes=args.min_likes,
            min_retweets=args.min_retweets,
            min_replies=args.min_replies,
            max_execution_time=max_execution_time,
        )

    loop = asyncio.get_running_loop()
    synapse = _make_synapse()

    print(f"[cache] state before first search:")
    _print_cache_state(miner)

    t0 = loop.time()
    response = await miner.search(synapse)
    elapsed = asyncio.get_running_loop().time() - t0

    print(f"[cache] state after first search:")
    _print_cache_state(miner, "after-1st")

    if args.bench_cache:
        synapse2 = _make_synapse()
        print(f"\n[bench-cache] running identical search a 2nd time ...")
        t1 = loop.time()
        response2 = await miner.search(synapse2)
        bench_elapsed = loop.time() - t1
        hit = bench_elapsed < 1.0
        print(
            f"[bench-cache] 2nd search elapsed_s={bench_elapsed:.3f} "
            f"results={len(response2.results)} "
            f"→ {'CACHE HIT ✓' if hit else 'CACHE MISS ✗ (took >1s, Apify was called again)'}"
        )
        _print_cache_state(miner, "after-2nd")

    # Make the response look like a "real" dendrite response for penalties that depend on timing.
    if getattr(response, "dendrite", None) is not None:
        response.dendrite.status_code = response.dendrite.status_code or 200
        response.dendrite.process_time = str(elapsed)

    print(f"[miner] results={len(response.results)} elapsed_s={elapsed:.2f}")
    # if args.print_urls:
    #     for result in response.results:
    #         print(f"[miner] url={result.get('text')}")
    if response.results:
        first = response.results[0]
        print(f"[miner] first.id={first.get('id')} first.text={first.get('url')}")

    # Validator scoring (builds ground truth by re-scraping sampled tweet URLs).
    neuron = _DummyNeuron()
    reward_model = TwitterBasicSearchContentRelevanceModel(
        device=neuron.config.neuron.device,
        scoring_type=None,
        neuron=neuron,
    )

    import torch

    uids = torch.tensor([0], dtype=torch.long)
    t_val0 = loop.time()
    # Same as get_rewards: ground-truth scrape, then score. We avoid calling get_rewards
    # and then diagnose/ref on the same synapse because check_tweet_content mutates
    # miner tweet dicts in place (preprocess_tweet), which breaks is_valid_tweet on a
    # second pass and made diagnose_score/ref disagree with the first score.
    _ = await reward_model.process_tweets([response])
    response_pre_score = copy.deepcopy(response.model_dump())
    score = reward_model.check_tweet_content(response)
    reward_events = [BaseRewardEvent()]
    reward_events[0].reward = score
    grouped = {0: score}
    val_elapsed = loop.time() - t_val0

    print(
        f"[timing] validator process_tweets + check_tweet_content elapsed_s={val_elapsed:.2f} "
        f"| total_since_miner_start_s={val_elapsed + elapsed:.2f}"
    )
    print(f"[score] twitter_basic_search_content_relevance={score}")
    print(f"[score] grouped={grouped}")

    pristine = TwitterSearchSynapse.model_validate(copy.deepcopy(response_pre_score))
    d_score, d_checks = diagnose_check_tweet_content(reward_model, pristine)
    pristine_ref = TwitterSearchSynapse.model_validate(copy.deepcopy(response_pre_score))
    ref = reward_model.check_tweet_content(pristine_ref)
    if abs(d_score - ref) > 1e-9 or abs(d_score - score) > 1e-9:
        print(f"[warn] diagnose_score={d_score} check_tweet_content={ref} score={score}")
    print_failed_checks(d_checks, d_score)

    if args.explain:
        _explain_tweet_match(response)

    # Optional penalties (useful to see if you under-return results, or are slow).
    count_penalty = TwitterCountPenaltyModel(max_penalty=1.0, neuron=neuron)
    _, _, applied_count = await count_penalty.apply_penalties([response], uids)
    print(f"[penalty] twitter_count applied={applied_count[0].item():.4f}")

    time_penalty = ExponentialTimePenaltyModel(max_penalty=1.0, neuron=neuron)
    _, _, applied_time = await time_penalty.apply_penalties([response], uids)
    print(f"[penalty] exponential_time applied={applied_time[0].item():.4f}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--query",
        default="conversation_id:2019784526361248082 -is:retweet",
        help="Twitter search query to run (default: 'bittensor')",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of tweets to request (default: 10)",
    )
    parser.add_argument("--lang", default=None)
    parser.add_argument("--user", default=None)

    parser.add_argument("--is-image", action="store_true", default=False)
    parser.add_argument("--is-video", action="store_true", default=False)
    parser.add_argument("--is-quote", action="store_true", default=False)
    parser.add_argument("--verified", action="store_true", default=False)
    parser.add_argument("--blue-verified", action="store_true", default=False)

    parser.add_argument("--min-likes", type=int, default=None)
    parser.add_argument("--min-retweets", type=int, default=None)
    parser.add_argument("--min-replies", type=int, default=None)

    parser.add_argument("--explain", action="store_true", default=True)
    parser.add_argument("--print-urls", action="store_true", default=True)
    parser.add_argument(
        "--fixture",
        type=str,
        default=None,
        metavar="PATH",
        help="Load synapse JSON from PATH (skip miner + APIs). OPENROUTER/APIFY not required.",
    )
    parser.add_argument(
        "--bench-cache",
        action="store_true",
        default=False,
        help="After the first search, run an identical search again to measure cache speed.",
    )
    args = parser.parse_args()

    if args.fixture:
        return asyncio.run(_run_fixture(args))

    _require_env()
    return asyncio.run(_run_once(args))


if __name__ == "__main__":
    raise SystemExit(main())

