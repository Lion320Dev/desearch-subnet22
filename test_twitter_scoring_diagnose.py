"""
Instrumented mirror of TwitterBasicSearchContentRelevanceModel.check_tweet_content.

Used by test_twitter_scoring.py to print which micro-checks failed (e.g.
synapse:blue_verified_filter, nested extended_entities, etc.).
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, List, Tuple

import pytz

from desearch.protocol import (
    TwitterIDSearchSynapse,
    TwitterSearchSynapse,
    TwitterURLsSearchSynapse,
)
from desearch.utils import is_valid_tweet
from neurons.validators.reward.twitter_basic_search_content_relevance import (
    TWEET_EXACT_MATCH_FIELDS,
    TWEET_NESTED_FIELDS,
    TWEET_NUMERIC_FIELDS,
    USER_EXACT_FIELDS,
    USER_NESTED_FIELDS,
    USER_NUMERIC_FIELDS,
    TwitterBasicSearchContentRelevanceModel,
)

CheckDict = dict[str, Any]  # {"name": str, "ok": bool, "detail": str}


def _chk(name: str, ok: bool, detail: str = "") -> CheckDict:
    return {"name": name, "ok": ok, "detail": detail}


def diagnose_check_tweet_content(
    reward_model: TwitterBasicSearchContentRelevanceModel,
    response: TwitterSearchSynapse | TwitterIDSearchSynapse | TwitterURLsSearchSynapse,
) -> Tuple[float, List[List[CheckDict]]]:
    """
    Returns (score, checks_per_validator_tweet) matching check_tweet_content,
    with one named entry per micro-check.
    """
    try:
        miner_data_list = response.results
        validator_tweets = response.validator_tweets

        miner_map: dict[Any, dict] = {}
        for tweet_dict in miner_data_list:
            if "id" in tweet_dict:
                if miner_map.get(tweet_dict["id"]):
                    return 0.0, [
                        [
                            _chk(
                                "miner:duplicate_tweet_id",
                                False,
                                f"duplicate id={tweet_dict['id']!r}",
                            )
                        ]
                    ]
                miner_map[tweet_dict["id"]] = tweet_dict

        tweet_scores: List[float] = []
        all_checks: List[List[CheckDict]] = []

        for val_tweet in validator_tweets:
            checks: List[CheckDict] = []

            if not val_tweet.id or val_tweet.id not in miner_map:
                checks.append(
                    _chk(
                        "match:miner_has_val_id",
                        False,
                        f"val_id={getattr(val_tweet, 'id', None)!r}",
                    )
                )
                all_checks.append(checks)
                tweet_scores.append(0.0)
                continue

            miner_tweet = miner_map[val_tweet.id]

            if not is_valid_tweet(miner_tweet):
                checks.append(
                    _chk(
                        "valid:is_valid_tweet",
                        False,
                        "miner tweet failed Pydantic is_valid_tweet",
                    )
                )
                all_checks.append(checks)
                tweet_scores.append(0.0)
                continue

            if isinstance(response, TwitterIDSearchSynapse):
                ok = val_tweet.id == response.id
                checks.append(
                    _chk(
                        "synapse:twitter_id_match",
                        ok,
                        f"val={val_tweet.id!r} response.id={response.id!r}",
                    )
                )
                if not ok:
                    all_checks.append(checks)
                    tweet_scores.append(0.0)
                    continue

            if isinstance(response, TwitterURLsSearchSynapse):
                ok = bool(val_tweet.url and (val_tweet.url in response.urls))
                checks.append(
                    _chk(
                        "synapse:url_in_list",
                        ok,
                        f"url={val_tweet.url!r} urls={getattr(response, 'urls', None)!r}",
                    )
                )
                if not ok:
                    all_checks.append(checks)
                    tweet_scores.append(0.0)
                    continue

            tweet_score: List[int] = []

            if isinstance(response, TwitterSearchSynapse):
                synapse = response.model_dump()
                query = response.query.strip().lower()

                if "from:" in query:
                    try:
                        synapse["user"] = (
                            query.split("from:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                if "min_faves:" in query:
                    try:
                        synapse["min_likes"] = int(
                            query.split("min_faves:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                if "min_retweets:" in query:
                    try:
                        synapse["min_retweets"] = int(
                            query.split("min_retweets:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                if "min_replies:" in query:
                    try:
                        synapse["min_replies"] = int(
                            query.split("min_replies:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                if "filter:verified" in query:
                    synapse["verified"] = True

                if "filter:blue_verified" in query:
                    synapse["blue_verified"] = True

                if "filter:quote" in query:
                    synapse["is_quote"] = True

                if "filter:images" in query:
                    synapse["is_image"] = True

                if "filter:videos" in query:
                    synapse["is_video"] = True

                if "since:" in query:
                    try:
                        synapse["start_date"] = (
                            query.split("since:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                if "until:" in query:
                    try:
                        synapse["end_date"] = (
                            query.split("until:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                if "lang:" in query:
                    try:
                        synapse["lang"] = (
                            query.split("lang:")[1].split(" ")[0].strip()
                        )
                    except Exception:
                        pass

                query_words = synapse.get("query", "").strip().lower().split(" ")
                texts = [
                    val_tweet.text.lower(),
                    val_tweet.user.username.lower(),
                    val_tweet.user.name.lower(),
                ]
                if synapse.get("query") and not any(
                    word in text for word in query_words for text in texts
                ):
                    qw_ok = False
                else:
                    qw_ok = True
                checks.append(
                    _chk(
                        "synapse:query_word_in_text",
                        qw_ok,
                        f"words={query_words!r}",
                    )
                )
                tweet_score.append(1 if qw_ok else 0)

                if synapse.get("min_likes") is not None:
                    ml = synapse.get("min_likes")
                    ok = val_tweet.like_count is not None and val_tweet.like_count >= ml
                    checks.append(
                        _chk(
                            "synapse:min_likes",
                            ok,
                            f"like_count={val_tweet.like_count!r} min={ml!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("min_retweets") is not None:
                    mr = synapse.get("min_retweets")
                    ok = (
                        val_tweet.retweet_count is not None
                        and val_tweet.retweet_count >= mr
                    )
                    checks.append(
                        _chk(
                            "synapse:min_retweets",
                            ok,
                            f"retweet_count={val_tweet.retweet_count!r} min={mr!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("min_replies") is not None:
                    mr = synapse.get("min_replies")
                    ok = (
                        val_tweet.reply_count is not None
                        and val_tweet.reply_count >= mr
                    )
                    checks.append(
                        _chk(
                            "synapse:min_replies",
                            ok,
                            f"reply_count={val_tweet.reply_count!r} min={mr!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("user") is not None:
                    su, vu = synapse.get("user"), val_tweet.user.username
                    ok = su == vu
                    checks.append(
                        _chk(
                            "synapse:from_user_username",
                            ok,
                            f"synapse_user={su!r} val_username={vu!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("verified") is not None:
                    ok = synapse.get("verified") == val_tweet.user.verified
                    checks.append(
                        _chk(
                            "synapse:verified_filter",
                            ok,
                            f"synapse={synapse.get('verified')!r} val={val_tweet.user.verified!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("is_quote") is not None:
                    ok = synapse.get("is_quote") == val_tweet.is_quote_tweet
                    checks.append(
                        _chk(
                            "synapse:is_quote_filter",
                            ok,
                            f"synapse={synapse.get('is_quote')!r} val={val_tweet.is_quote_tweet!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("is_image") is not None:
                    has_image = any(m.type == "photo" for m in val_tweet.media)
                    ok = synapse.get("is_image") == has_image
                    checks.append(
                        _chk(
                            "synapse:is_image_filter",
                            ok,
                            f"synapse={synapse.get('is_image')!r} has_photo={has_image!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("is_video") is not None:
                    has_video = any(m.type == "video" for m in val_tweet.media)
                    ok = synapse.get("is_video") == has_video
                    checks.append(
                        _chk(
                            "synapse:is_video_filter",
                            ok,
                            f"synapse={synapse.get('is_video')!r} has_video={has_video!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                tweet_date = datetime.strptime(
                    val_tweet.created_at, "%a %b %d %H:%M:%S %z %Y"
                ).replace(tzinfo=pytz.UTC)

                if synapse.get("start_date") is not None:
                    try:
                        start_date = datetime.strptime(
                            synapse.get("start_date"), "%Y-%m-%d_%H:%M:%S_%Z"
                        ).replace(tzinfo=pytz.UTC)
                    except ValueError:
                        start_date = datetime.strptime(
                            synapse.get("start_date"), "%Y-%m-%d"
                        ).replace(tzinfo=pytz.UTC)
                    ok = tweet_date >= start_date
                    checks.append(
                        _chk(
                            "synapse:start_date",
                            ok,
                            f"tweet={tweet_date.isoformat()} start={synapse.get('start_date')!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("end_date") is not None:
                    try:
                        end_date = datetime.strptime(
                            synapse.get("end_date"), "%Y-%m-%d_%H:%M:%S_%Z"
                        ).replace(tzinfo=pytz.UTC)
                    except ValueError:
                        end_date = datetime.strptime(
                            synapse.get("end_date"), "%Y-%m-%d"
                        ).replace(tzinfo=pytz.UTC)
                    ok = tweet_date <= end_date
                    checks.append(
                        _chk(
                            "synapse:end_date",
                            ok,
                            f"tweet={tweet_date.isoformat()} end={synapse.get('end_date')!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("lang") is not None:
                    ok = synapse.get("lang") == val_tweet.lang
                    checks.append(
                        _chk(
                            "synapse:lang",
                            ok,
                            f"synapse={synapse.get('lang')!r} val={val_tweet.lang!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

                if synapse.get("blue_verified") is not None:
                    ok = (
                        synapse.get("blue_verified")
                        == val_tweet.user.is_blue_verified
                    )
                    checks.append(
                        _chk(
                            "synapse:blue_verified_filter",
                            ok,
                            f"synapse={synapse.get('blue_verified')!r} val={val_tweet.user.is_blue_verified!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

            val_tweet_dict = val_tweet.model_dump()

            if miner_tweet.get("quoted_status_id") != val_tweet_dict.get(
                "quoted_status_id"
            ):
                if (
                    val_tweet_dict.get("is_quote_tweet") is True
                    and val_tweet_dict.get("quote") is None
                ):
                    checks.append(
                        _chk(
                            "tweet:quoted_status_id",
                            True,
                            "excused (quote tweet, missing quote object)",
                        )
                    )
                    tweet_score.append(1)
                else:
                    checks.append(
                        _chk(
                            "tweet:quoted_status_id",
                            False,
                            f"miner={miner_tweet.get('quoted_status_id')!r} val={val_tweet_dict.get('quoted_status_id')!r}",
                        )
                    )
                    tweet_score.append(0)
            else:
                checks.append(_chk("tweet:quoted_status_id", True, ""))
                tweet_score.append(1)

            for f in TWEET_EXACT_MATCH_FIELDS:
                m, v = miner_tweet.get(f), val_tweet_dict.get(f)
                ok = m == v
                checks.append(_chk(f"tweet:exact:{f}", ok, f"miner={m!r} val={v!r}"))
                tweet_score.append(1 if ok else 0)

            text_ok = reward_model.compare_content(
                miner_tweet.get("text"), val_tweet_dict.get("text")
            )
            checks.append(_chk("tweet:text_normalized", text_ok, ""))
            tweet_score.append(1 if text_ok else 0)

            for f in TWEET_NUMERIC_FIELDS:
                ok = reward_model.compare_numeric(
                    f, miner_tweet.get(f), val_tweet_dict.get(f)
                )
                checks.append(
                    _chk(
                        f"tweet:numeric:{f}",
                        ok,
                        f"miner={miner_tweet.get(f)!r} val={val_tweet_dict.get(f)!r}",
                    )
                )
                tweet_score.append(1 if ok else 0)

            # Mutate copies only — do not corrupt response.results like the validator does.
            m = copy.deepcopy(miner_tweet)
            v = copy.deepcopy(val_tweet_dict)
            reward_model.preprocess_tweet(m)
            reward_model.preprocess_tweet(v)

            for f in TWEET_NESTED_FIELDS:
                path, val1, val2 = reward_model.compare_nested_fields(
                    m.get(f), v.get(f)
                )
                ok = not path
                checks.append(
                    _chk(
                        f"tweet:nested:{f}",
                        ok,
                        f"{f}{path} miner={val1!r} val={val2!r}" if path else "",
                    )
                )
                tweet_score.append(1 if ok else 0)

            if v.get("quote") and m.get("quote"):
                mq = m.get("quote", {})
                vq = v.get("quote", {})
                for f in TWEET_NUMERIC_FIELDS:
                    ok = reward_model.compare_numeric(f, mq.get(f), vq.get(f))
                    checks.append(
                        _chk(
                            f"quote:numeric:{f}",
                            ok,
                            f"miner={mq.get(f)!r} val={vq.get(f)!r}",
                        )
                    )
                    tweet_score.append(1 if ok else 0)

            miner_user = m.get("user")
            val_user = v.get("user")

            media_ok = reward_model.compare_media(
                m.get("media"), v.get("media")
            )
            checks.append(_chk("tweet:media_top_level", media_ok, ""))
            tweet_score.append(1 if media_ok else 0)

            for f in USER_EXACT_FIELDS:
                ok = miner_user.get(f) == val_user.get(f)
                checks.append(
                    _chk(
                        f"user:exact:{f}",
                        ok,
                        f"miner={miner_user.get(f)!r} val={val_user.get(f)!r}",
                    )
                )
                tweet_score.append(1 if ok else 0)

            for f in USER_NUMERIC_FIELDS:
                ok = reward_model.compare_numeric(
                    f, miner_user.get(f), val_user.get(f)
                )
                checks.append(
                    _chk(
                        f"user:numeric:{f}",
                        ok,
                        f"miner={miner_user.get(f)!r} val={val_user.get(f)!r}",
                    )
                )
                tweet_score.append(1 if ok else 0)

            for f in USER_NESTED_FIELDS:
                path, val1, val2 = reward_model.compare_nested_fields(
                    miner_user.get(f), val_user.get(f)
                )
                ok = not path
                checks.append(
                    _chk(
                        f"user:nested:{f}",
                        ok,
                        f"{f}{path} miner={val1!r} val={val2!r}" if path else "",
                    )
                )
                tweet_score.append(1 if ok else 0)

            per = sum(tweet_score) / len(tweet_score) if tweet_score else 0.0
            tweet_scores.append(per)
            all_checks.append(checks)

        final = (
            sum(tweet_scores) / len(tweet_scores) if tweet_scores else 0.0
        )
        return final, all_checks
    except Exception as e:
        return 0.0, [
            [
                _chk(
                    "diagnose:exception",
                    False,
                    f"{type(e).__name__}: {e}",
                )
            ]
        ]


def print_failed_checks(
    d_checks: List[List[CheckDict]],
    d_score: float,
    *,
    max_per_tweet: int = 50,
) -> None:
    print(f"[diagnose] aggregate_score={d_score:.12g}")
    if not d_checks:
        print("[diagnose] no validator_tweets (empty ground truth).")
        return
    for i, checks in enumerate(d_checks):
        failed = [c for c in checks if not c["ok"]]
        if not failed:
            print(f"[diagnose] validator_tweet[{i}] PASS ({len(checks)} checks)")
            continue
        print(
            f"[diagnose] validator_tweet[{i}] FAIL {len(failed)}/{len(checks)} checks:"
        )
        for c in failed[:max_per_tweet]:
            detail = c.get("detail") or ""
            if detail:
                print(f"[diagnose]   FAIL {c['name']}: {detail}")
            else:
                print(f"[diagnose]   FAIL {c['name']}")
        if len(failed) > max_per_tweet:
            print(f"[diagnose]   ... and {len(failed) - max_per_tweet} more")
