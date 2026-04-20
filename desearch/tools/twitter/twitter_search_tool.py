import json
import asyncio
from datetime import timezone
from typing import Type
import bittensor as bt
from pydantic import BaseModel, Field
from starlette.types import Send
from desearch.tools.base import BaseTool
from desearch.protocol import TwitterPromptAnalysisResult
from desearch.services.twitter_prompt_analyzer import TwitterPromptAnalyzer
from desearch.dataset.date_filters import get_specified_date_filter, DateFilterType
from neurons.validators.apify.twitter_scraper_actor import TwitterScraperActor


class TwitterSearchToolSchema(BaseModel):
    query: str = Field(
        ...,
        description="The search query for tweets.",
    )


class TwitterSearchTool(BaseTool):
    """Tool that gets tweets from Twitter."""

    name = "Twitter Search"

    slug = "get_tweets"

    description = "Get tweets for a given query."

    args_schema: Type[TwitterSearchToolSchema] = TwitterSearchToolSchema

    tool_id = "e831f03f-3282-4d5c-ae01-d7274515194d"

    def _run():
        pass

    @staticmethod
    def _build_search_variants(
        base_query: str, prompt_analysis: TwitterPromptAnalysisResult
    ) -> list[str]:
        variants = []
        if base_query:
            variants.append(base_query.strip())

        keywords = [k.strip() for k in (prompt_analysis.keywords or []) if k and k.strip()]
        if keywords:
            variants.append(" OR ".join(f'"{k}"' if " " in k else k for k in keywords[:5]))

        hashtags = [h.strip() for h in (prompt_analysis.hashtags or []) if h and h.strip()]
        if hashtags:
            variants.append(" OR ".join(hashtags[:5]))

        # De-duplicate while preserving order.
        seen = set()
        unique = []
        for v in variants:
            if v and v not in seen:
                seen.add(v)
                unique.append(v)
        return unique[:3]

    async def _arun(
        self,
        query: str,  # run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Generate query with LLM and fetch tweets via Apify actor."""
        openai_query_model = (
            self.tool_manager.miner.config.miner.openai_query_model
            if self.tool_manager
            else "gpt-3.5-turbo-0125"
        )
        openai_fix_query_model = (
            self.tool_manager.miner.config.miner.openai_fix_query_model
            if self.tool_manager
            else "gpt-4-1106-preview"
        )
        date_filter = (
            self.tool_manager.date_filter
            if self.tool_manager
            else get_specified_date_filter(DateFilterType.PAST_WEEK)
        )

        client = TwitterPromptAnalyzer(
            openai_query_model=openai_query_model,
            openai_fix_query_model=openai_fix_query_model,
        )

        prompt_query = await client.generate_query_params_from_prompt(query)
        prompt_analysis = client.fix_query_dict(prompt_query or {})
        prompt_analysis_result = client.fix_query_dict(prompt_analysis or {})
        parsed_prompt_analysis = TwitterPromptAnalysisResult()
        parsed_prompt_analysis.fill(prompt_analysis_result)
        client.set_max_results(parsed_prompt_analysis.api_params, max_results=10)
        client.set_filter_dates(
            api_params=parsed_prompt_analysis.api_params,
            start_date=date_filter.start_date,
            end_date=date_filter.end_date,
        )

        search_terms = (parsed_prompt_analysis.api_params or {}).get("query") or query
        tweet_language = self.tool_manager.language if self.tool_manager else "en"
        start = None
        end = None
        if date_filter.start_date:
            start = (
                date_filter.start_date.astimezone(timezone.utc).strftime("%Y-%m-%d")
                if date_filter.start_date.tzinfo
                else date_filter.start_date.strftime("%Y-%m-%d")
            )
        if date_filter.end_date:
            end = (
                date_filter.end_date.astimezone(timezone.utc).strftime("%Y-%m-%d")
                if date_filter.end_date.tzinfo
                else date_filter.end_date.strftime("%Y-%m-%d")
            )

        apify_actor = TwitterScraperActor()
        search_variants = self._build_search_variants(
            search_terms, parsed_prompt_analysis
        )
        max_items_per_request = 10 if len(search_variants) == 1 else 6
        tasks = [
            asyncio.create_task(
                apify_actor.get_tweets_advanced(
                    searchTerms=[variant],
                    maxItems=max_items_per_request,
                    tweetLanguage=tweet_language,
                    start=start,
                    end=end,
                )
            )
            for variant in search_variants
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        merged = []
        for raw in raw_results:
            if isinstance(raw, Exception) or not isinstance(raw, list):
                continue
            merged.extend(raw)

        # De-duplicate by tweet id and cap to requested amount.
        deduped = []
        seen_ids = set()
        for tweet in merged:
            tid = getattr(tweet, "id", None)
            if not tid or tid in seen_ids:
                continue
            seen_ids.add(tid)
            deduped.append(tweet)
            if len(deduped) >= 10:
                break

        result = [tweet.model_dump() for tweet in deduped]

        bt.logging.info(
            "================================== Prompt analysis ==================================="
        )
        bt.logging.info(parsed_prompt_analysis)
        bt.logging.info(
            "================================== Prompt analysis ===================================="
        )

        if self.tool_manager:
            self.tool_manager.twitter_data = result
            self.tool_manager.twitter_prompt_analysis = parsed_prompt_analysis

        return (result, parsed_prompt_analysis)

    async def send_event(self, send: Send, response_streamer, data):
        if not data:
            return

        tweets, prompt_analysis = data

        # # Send prompt_analysis
        # if prompt_analysis:
        #     prompt_analysis_response_body = {
        #         "type": "prompt_analysis",
        #         "content": prompt_analysis.dict(),
        #     }

        #     await send(
        #         {
        #             "type": "http.response.body",
        #             "body": json.dumps(prompt_analysis_response_body).encode("utf-8"),
        #             "more_body": True,
        #         }
        #     )
        #     bt.logging.info("Prompt Analysis sent")

        if tweets:
            tweets_response_body = {"type": "tweets", "content": tweets}

            await send(
                {
                    "type": "http.response.body",
                    "body": json.dumps(tweets_response_body).encode("utf-8"),
                    "more_body": True,
                }
            )
            bt.logging.info(
                f"Tweet data sent. Number of tweets: {len(tweets)}"
            )
