import asyncio
import copy
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone

import bittensor as bt
from desearch.protocol import (
    TwitterSearchSynapse,
    TwitterIDSearchSynapse,
    TwitterURLsSearchSynapse,
)
from desearch.utils import call_openai
from neurons.validators.apify.twitter_scraper_actor import TwitterScraperActor

# Minimum age (in seconds) before a tweet is returned. Freshly-posted tweets
# accumulate views rapidly, so returning them immediately causes view_count to
# be far outside the validator's 60% tolerance when it re-scrapes.
MIN_TWEET_AGE_SECONDS = 120  # 2 minutes

# Cache identical TwitterSearchSynapse requests to skip repeat Apify runs (validators
# often send the same query). Set TWITTER_SEARCH_CACHE_TTL=0 to disable.
_DEFAULT_CACHE_TTL = 7200
TWITTER_SEARCH_CACHE_TTL = int(
    os.environ.get("TWITTER_SEARCH_CACHE_TTL", str(_DEFAULT_CACHE_TTL))
)

# Shorter TTL for empty result sets (Apify returned nothing or client-side filters
# dropped all tweets). Set to 0 to use the same TTL as non-empty results.
_DEFAULT_EMPTY_CACHE_TTL = 300
TWITTER_SEARCH_EMPTY_CACHE_TTL = int(
    os.environ.get(
        "TWITTER_SEARCH_EMPTY_CACHE_TTL", str(_DEFAULT_EMPTY_CACHE_TTL)
    )
)

# Apify search string: LLM simplification when enabled (no heuristic rewrite).
# Set TWITTER_SEARCH_SIMPLIFY=0 to use raw validator query (trimmed / length-capped only).

_SIMPLIFY_SYSTEM = """You convert verbose or natural-language requests into a short Twitter/X search string for a search API (Apify).

Output a single JSON object only, no markdown:
{"search_query": "<string>"}

Rules for search_query:
- One line, plain text suitable for Twitter search.
- Keep the main topic: names, teams, tickers, hashtags, locations, product names.
- Use parentheses and OR for a few alternatives when helpful, e.g. (Spain OR Serbia) (win OR goals).
- Add -is:retweet when it helps reduce noise; add lang:en only if the user clearly wants English.
- Strip market rules, "resolves Yes if", legal boilerplate, dates, URLs, and long explanations.
- Prefer broad recall over precision: if the topic is niche, use OR to include synonyms or related terms so the search returns some results.
- Do not include newlines inside search_query."""

_SIMPLIFY_USER_TEMPLATE = """Rewrite this into a compact Twitter search string (JSON only).

Query:
{query}
"""

def _cache_entry_valid(ent: dict | None, default_ttl: int) -> bool:
    """True if cache entry exists and is younger than its per-entry TTL."""
    if not ent:
        return False
    age = time.time() - ent["stored_at"]
    entry_ttl = ent.get("ttl", default_ttl)
    return age < entry_ttl


def _is_too_fresh(tweet_dict: dict) -> bool:
    """Return True if the tweet was posted less than MIN_TWEET_AGE_SECONDS ago.

    Very recent tweets accumulate views rapidly. Returning them immediately
    causes view_count to land far outside the validator's 60% numeric tolerance
    when it re-scrapes a few seconds/minutes later.
    """
    created_at = tweet_dict.get("created_at")
    if not created_at:
        return False
    try:
        tweet_time = datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
        age = datetime.now(timezone.utc) - tweet_time
        return age.total_seconds() < MIN_TWEET_AGE_SECONDS
    except (ValueError, TypeError):
        return False


def _normalize_tweet_dict(tweet_dict: dict) -> dict:
    """
    Normalize schema differences between what the miner's Apify actor returns
    and what the validator's re-scrape (kaitoeasyapi) returns, so field-by-field
    comparison in the validator's check_tweet_content passes cleanly.

    Known drift patterns:
    - user.verified / user.is_blue_verified: Apify → null, kaitoeasyapi → false
    - user.location: Apify → null, kaitoeasyapi → ""
    - entities.media: Apify → null, kaitoeasyapi → []
    """
    user = tweet_dict.get("user")
    if isinstance(user, dict):
        # Boolean verification flags: null and False are equivalent
        if user.get("verified") is None:
            user["verified"] = False
        if user.get("is_blue_verified") is None:
            user["is_blue_verified"] = False
        # Location: null and empty string are equivalent
        if user.get("location") is None:
            user["location"] = ""

    entities = tweet_dict.get("entities")
    if isinstance(entities, dict) and entities.get("media") is None:
        entities["media"] = []

    # Nested quote tweets from Apify sometimes have null engagement counts; Pydantic
    # TwitterScraperTweet requires int (not None) for reply/like/retweet/quote/bookmark.
    _coerce_required_tweet_ints(tweet_dict)

    return tweet_dict


_REQUIRED_COUNT_FIELDS = (
    "reply_count",
    "retweet_count",
    "like_count",
    "quote_count",
    "bookmark_count",
)


def _coerce_required_tweet_ints(d: dict) -> None:
    """In-place: None -> 0 for required TwitterScraperTweet count fields; recurse into quote."""
    if not isinstance(d, dict):
        return
    for k in _REQUIRED_COUNT_FIELDS:
        if k in d and d[k] is None:
            d[k] = 0
    q = d.get("quote")
    if isinstance(q, dict):
        _coerce_required_tweet_ints(q)


class TwitterSearchMiner:
    """Shared across requests when miner.py reuses a single instance per process."""

    # key -> {"stored_at": float, "results": list, "ttl": float}
    _results_cache: dict = {}
    _inflight: dict = {}  # key -> asyncio.Task[list]
    _inflight_lock = asyncio.Lock()

    def __init__(self, miner: any):
        self.miner = miner
        self.twitter_scraper_actor = TwitterScraperActor()

    @staticmethod
    def _search_cache_key(synapse: TwitterSearchSynapse) -> str:
        payload = {
            "query": synapse.query,
            "sort": synapse.sort,
            "start_date": synapse.start_date,
            "end_date": synapse.end_date,
            "lang": synapse.lang,
            "verified": synapse.verified,
            "blue_verified": synapse.blue_verified,
            "is_quote": synapse.is_quote,
            "is_video": synapse.is_video,
            "is_image": synapse.is_image,
            "min_retweets": synapse.min_retweets,
            "min_replies": synapse.min_replies,
            "min_likes": synapse.min_likes,
            "user": synapse.user,
            "count": synapse.count,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()

    async def _simplify_query_via_llm(self, query_text: str) -> str | None:
        user_msg = _SIMPLIFY_USER_TEMPLATE.format(query=query_text)
        messages = [
            {"role": "system", "content": _SIMPLIFY_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        res = await call_openai(
            messages=messages,
            temperature=0.2,
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
        )
        if not res:
            return None
        try:
            data = json.loads(res)
            q = (data.get("search_query") or data.get("query") or "").strip()
            return q
        except Exception:
            return None

    async def _resolve_apify_search_query(
        self, synapse: TwitterSearchSynapse
    ) -> str:
        """LLM rewrites validator text to a short Apify search string when enabled; else raw (capped)."""
        original_query = synapse.query or ""

        try:
            simplified = await self._simplify_query_via_llm(original_query)
            if simplified:
                bt.logging.info(
                    f"Twitter Apify query simplified "
                    f"({len(original_query)} -> {len(simplified)} chars)"
                )
                return simplified
            bt.logging.warning(
                "Twitter simplify LLM returned empty; using raw query (capped) for Apify"
            )
        except Exception as e:
            bt.logging.warning(
                f"Twitter simplify LLM failed: {e}; using raw query (capped) for Apify"
            )

        return original_query.strip()

    async def _enrich_quote_tweets(self, tweet_dicts: list) -> list:
        """Re-fetch quote tweets that are missing embedded quote data.

        The apidojo search actor often omits the nested quoted_tweet object.
        The validator uses kaitoeasyapi which always includes it, so any
        mismatch on `quote` / `quoted_status_id` causes a score penalty.
        Re-fetching via kaitoeasyapi (TwitterScraperActor.get_tweets) gives
        us the full structure that matches what the validator will see.
        """
        urls_to_refetch = [
            t["url"]
            for t in tweet_dicts
            if t.get("is_quote_tweet") and t.get("quote") is None and t.get("url")
        ]

        if not urls_to_refetch:
            return tweet_dicts

        bt.logging.info(
            f"Re-fetching {len(urls_to_refetch)} quote tweet(s) via kaitoeasyapi "
            "to populate missing quote data"
        )

        try:
            enriched_tweets = await self.twitter_scraper_actor.get_tweets(
                urls_to_refetch
            )
            enriched_map: dict = {}
            for t in enriched_tweets:
                d = _normalize_tweet_dict(t.model_dump())
                tid = d.get("id")
                if tid:
                    enriched_map[tid] = d

            result = []
            for tweet in tweet_dicts:
                tid = tweet.get("id")
                if tid and tid in enriched_map:
                    result.append(enriched_map[tid])
                else:
                    result.append(tweet)
            return result
        except Exception as e:
            bt.logging.warning(f"_enrich_quote_tweets failed, returning originals: {e}")
            return tweet_dicts

    async def _search_uncached(self, synapse: TwitterSearchSynapse) -> list:
        """Run Apify search + filters + quote enrichment; return results list."""
        apify_query = await self._resolve_apify_search_query(synapse)
        print(f"apify_query: {apify_query}")
        search_params = {
            "sort": synapse.sort,
            "start": synapse.start_date,
            "end": synapse.end_date,
            "tweetLanguage": synapse.lang,
            "onlyVerifiedUsers": synapse.verified,
            "onlyTwitterBlue": synapse.blue_verified,
            "onlyQuote": synapse.is_quote,
            "onlyVideo": synapse.is_video,
            "onlyImage": synapse.is_image,
            "minimumRetweets": synapse.min_retweets,
            "minimumReplies": synapse.min_replies,
            "minimumFavorites": synapse.min_likes,
            "author": synapse.user,
            "maxItems": synapse.count,
        }

        bt.logging.info(
            f"Executing apify search with searchTerms={apify_query!r} "
            f"(original query len={len(synapse.query or '')}) and params: {search_params}"
        )

        tweets = await self.twitter_scraper_actor.get_tweets_advanced(
            **search_params, searchTerms=[apify_query]
        )

        # Guard: actor returns a dict on error instead of a list
        if not isinstance(tweets, list):
            bt.logging.error(f"get_tweets_advanced returned unexpected value: {tweets}")
            return []

        seen_ids = set()
        unique_results = []
        skipped_fresh = 0
        for tweet in tweets:
            tweet_dict = _normalize_tweet_dict(tweet.model_dump())
            tid = tweet_dict.get("id")
            if not tid or tid in seen_ids:
                continue
            if _is_too_fresh(tweet_dict):
                skipped_fresh += 1
                continue
            seen_ids.add(tid)
            unique_results.append(tweet_dict)

        if skipped_fresh:
            bt.logging.info(f"Skipped {skipped_fresh} tweets younger than {MIN_TWEET_AGE_SECONDS}s (view_count not stabilized)")

        # Client-side enforcement of min_likes / min_retweets / min_replies.
        # Apify accepts these as hints but does not guarantee strict filtering,
        # so tweets that fall below the thresholds can still appear in results.
        # The validator will re-scrape a sampled tweet and fail the micro-check
        # if the tweet's count is below the requested minimum, so we drop it here.
        min_likes = synapse.min_likes or 0
        min_retweets = synapse.min_retweets or 0
        min_replies = synapse.min_replies or 0
        if min_likes or min_retweets or min_replies:
            before = len(unique_results)
            unique_results = [
                t for t in unique_results
                if (t.get("like_count") or 0) >= min_likes
                and (t.get("retweet_count") or 0) >= min_retweets
                and (t.get("reply_count") or 0) >= min_replies
            ]
            dropped = before - len(unique_results)
            if dropped:
                bt.logging.info(
                    f"Dropped {dropped} tweet(s) below min thresholds "
                    f"(min_likes={min_likes}, min_retweets={min_retweets}, min_replies={min_replies})"
                )

        # Limit to requested count first, then enrich only what we'll actually return
        capped_results = unique_results[: synapse.count]
        capped_results = await self._enrich_quote_tweets(capped_results)
        return capped_results

    async def search(self, synapse: TwitterSearchSynapse):
        ttl = TWITTER_SEARCH_CACHE_TTL
        cache_key = self._search_cache_key(synapse)

        if ttl > 0:
            ent = TwitterSearchMiner._results_cache.get(cache_key)
            if _cache_entry_valid(ent, ttl):
                synapse.results = copy.deepcopy(ent["results"])
                bt.logging.info(
                    f"Twitter search cache HIT key={cache_key[:12]}… "
                    f"results={len(synapse.results)}"
                )
                bt.logging.info(
                    f"Returning {len(synapse.results)} unique tweets (cache hit, requested: {synapse.count})"
                )
                return synapse

            async with TwitterSearchMiner._inflight_lock:
                ent = TwitterSearchMiner._results_cache.get(cache_key)
                if _cache_entry_valid(ent, ttl):
                    synapse.results = copy.deepcopy(ent["results"])
                    bt.logging.info(
                        f"Twitter search cache HIT (after lock) key={cache_key[:12]}…"
                    )
                    bt.logging.info(
                        f"Returning {len(synapse.results)} unique tweets (cache hit, requested: {synapse.count})"
                    )
                    return synapse
                if cache_key in TwitterSearchMiner._inflight:
                    task = TwitterSearchMiner._inflight[cache_key]
                else:
                    task = asyncio.create_task(self._search_uncached(synapse))
                    TwitterSearchMiner._inflight[cache_key] = task

            try:
                results = await task
            except BaseException:
                async with TwitterSearchMiner._inflight_lock:
                    TwitterSearchMiner._inflight.pop(cache_key, None)
                raise
            async with TwitterSearchMiner._inflight_lock:
                TwitterSearchMiner._inflight.pop(cache_key, None)

            # Always cache (including []): empty was skipped before because `if results:` is False.
            if TWITTER_SEARCH_EMPTY_CACHE_TTL > 0:
                entry_ttl = (
                    ttl
                    if results
                    else min(ttl, TWITTER_SEARCH_EMPTY_CACHE_TTL)
                )
            else:
                entry_ttl = ttl
            TwitterSearchMiner._results_cache[cache_key] = {
                "stored_at": time.time(),
                "results": copy.deepcopy(results),
                "ttl": entry_ttl,
            }
            synapse.results = copy.deepcopy(results)
        else:
            synapse.results = await self._search_uncached(synapse)
            results = synapse.results

        bt.logging.info(
            f"Returning {len(synapse.results)} unique tweets "
            f"(requested: {synapse.count}, "
            f"quote-enriched: {sum(1 for t in synapse.results if t.get('quote') is not None)})"
        )
        return synapse

    async def search_by_id(self, synapse: TwitterIDSearchSynapse):
        """
        Perform a Twitter search based on a specific tweet ID.
        """
        tweet_id = synapse.id

        # Log the search operation
        bt.logging.info(f"Searching for tweet by ID: {tweet_id}")

        url = [f"https://x.com/twitter/status/{tweet_id}"]

        tweets = await self.twitter_scraper_actor.get_tweets_advanced(
            urls=url,
            includeSearchTerms=False,
            onlyImage=False,
            onlyQuote=False,
            onlyTwitterBlue=False,
            onlyVerifiedUsers=False,
            onlyVideo=False,
        )

        synapse.results = [_normalize_tweet_dict(tweet.model_dump()) for tweet in tweets]

        return synapse

    async def search_by_urls(self, synapse: TwitterURLsSearchSynapse):
        """
        Perform a Twitter search based on multiple tweet URLs.

        Parameters:
            synapse (TwitterURLsSearchSynapse): Contains the list of tweet URLs.

        Returns:
            TwitterURLsSearchSynapse: The synapse with fetched tweets in the results field.
        """
        urls = synapse.urls

        # Log the search operation
        bt.logging.info(f"Searching for tweets by URLs: {urls}")

        tweets = await self.twitter_scraper_actor.get_tweets(urls)

        synapse.results = [_normalize_tweet_dict(tweet.model_dump()) for tweet in tweets]

        return synapse
