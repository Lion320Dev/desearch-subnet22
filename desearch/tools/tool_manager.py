from typing import List, Dict, Optional, Any
import asyncio
import os
import json
import time
import bittensor as bt
from desearch.tools.base import BaseTool
from desearch.tools.get_tools import (
    TOOLKITS,
    get_all_tools,
    find_toolkit_by_tool_name,
    find_toolkit_by_name,
)
from desearch.tools.twitter.twitter_toolkit import TwitterToolkit
from desearch.protocol import (
    ScraperTextRole,
    ScoringModel,
    _split_text_for_streaming_penalty_chunks,
)
from desearch.tools.response_streamer import ResponseStreamer
from desearch.protocol import TwitterPromptAnalysisResult
from desearch.llm_client import create_async_openai_client
from desearch.tools.smart_scraper_cache import (
    SmartScraperCache,
    build_smart_cache_key,
)
from desearch.tools.miner_link_scoring import compute_miner_link_scores

if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")):
    raise ValueError("Please set the OPENROUTER_API_KEY environment variable.")


TEMPLATE = """Answer the following question as best you can.
User Question: {input}

You have access to the following tools:
{tools}

You can use multiple tools to answer the question. Order of tools does not matter.

Here is example of JSON array format to return. Keep in mind that this is example:
[
  {{
    "action": "Twitter Search",
    "args": {{
      "query": "AI trends"
    }}
  }},
  {{
    "action": "Web Search",
    "args": {{
      "query": "What are AI trends?"
    }}
  }}
]
"""

# prompt_template = PromptTemplate.from_template(TEMPLATE)

client = create_async_openai_client(timeout=60.0)
smart_scraper_cache = SmartScraperCache()

# When these tools were executed, the stream must include a matching JSON event so
# validators can populate *_search_results / miner_tweets for link verification.
_TOOL_NAME_TO_REQUIRED_STREAM_TYPE: Dict[str, str] = {
    "Web Search": "search",
    "Wikipedia Search": "wikipedia_search",
    "Youtube Search": "youtube_search",
    "ArXiv Search": "arxiv_search",
    "Reddit Search": "reddit_search",
    "Hacker News Search": "hacker_news_search",
}

_STREAM_TYPES_EMIT_EMPTY: frozenset = frozenset(
    {
        "search",
        "wikipedia_search",
        "youtube_search",
        "arxiv_search",
        "reddit_search",
        "hacker_news_search",
    }
)


class ToolManager:
    openai_summary_model: str = "gpt-3.5-turbo-0125"
    all_tools: List[BaseTool]
    manual_tool_names: List[str]
    tool_name_to_instance: Dict[str, BaseTool]

    # is_intro_text: bool
    miner: any
    language: str
    region: str
    date_filter: str

    twitter_prompt_analysis: Optional[TwitterPromptAnalysisResult]
    twitter_data: Optional[Dict[str, Any]]

    def __init__(
        self,
        prompt,
        manual_tool_names,
        send,
        # is_intro_text,
        miner,
        language,
        region,
        date_filter,
        google_date_filter,
        system_message,
        max_execution_time=None,
        start_date=None,
        end_date=None,
        date_filter_type=None,
        scoring_system_message=None,
        scoring_model: Optional[ScoringModel] = None,
    ):
        self.prompt = prompt
        self.manual_tool_names = manual_tool_names
        self.miner = miner
        # self.is_intro_text = is_intro_text
        self.language = language
        self.region = region
        self.date_filter = date_filter
        self.google_date_filter = google_date_filter
        self.system_message = system_message
        self.scoring_system_message = scoring_system_message or None
        self.scoring_model = scoring_model
        self.max_execution_time = max_execution_time
        self.start_date = start_date
        self.end_date = end_date
        self.date_filter_type = date_filter_type
        self.request_deadline = (
            time.monotonic() + max(1.0, float(max_execution_time) - 1.0)
            if max_execution_time
            else None
        )

        # Validator compatibility mode:
        # avoid intermediate body chunks and emit only final completion event.
        self.stream_intermediate_events = False
        self.response_streamer = ResponseStreamer(
            send=send, stream_tokens=self.stream_intermediate_events
        )
        self.send = send
        self.openai_summary_model = self.miner.config.miner.openai_summary_model

        self.all_tools = get_all_tools()
        self.tool_name_to_instance = {tool.name: tool for tool in self.all_tools}
        self.toolkit_name_to_instance = {toolkit.name: toolkit for toolkit in TOOLKITS}
        self.twitter_prompt_analysis = None
        self.twitter_data = None
        self._raw_tool_results: Dict[str, Any] = {}
        self.cache_key = build_smart_cache_key(
            prompt=self.prompt,
            tools=self.manual_tool_names,
            start_date=self.start_date,
            end_date=self.end_date,
            date_filter_type=self.date_filter_type,
            language=self.language,
            region=self.region,
        )

    def _cache_payloads_cover_selected_tools(
        self, tool_payloads: List[Dict[str, Any]]
    ) -> bool:
        """
        Reject disk cache when it omits stream events required for link verification.
        Older caches often stored only tweets while the completion cited web URLs.
        """
        types_present = {
            p.get("type")
            for p in tool_payloads
            if isinstance(p, dict) and p.get("type")
        }
        for tool_name in self.manual_tool_names:
            required = _TOOL_NAME_TO_REQUIRED_STREAM_TYPE.get(tool_name)
            if required and required not in types_present:
                bt.logging.warning(
                    "Smart scraper cache missing required stream type %r for tool %r; "
                    "re-running full scrape.",
                    required,
                    tool_name,
                )
                return False
        return True

    async def run(self):
        heartbeat_task = None
        if self.stream_intermediate_events:
            # Emit one immediate keepalive so validators see an active stream
            # before the first tool payload arrives.
            await self._send_keepalive()
            heartbeat_task = asyncio.create_task(self._stream_keepalive())
        completion_sent = False
        try:
            self._raw_tool_results = {}
            cached_row = smart_scraper_cache.get_entry(self.cache_key)
            use_cache = bool(
                cached_row
                and cached_row.get("completion")
                and self._cache_payloads_cover_selected_tools(
                    cached_row.get("tool_payloads") or []
                )
            )
            if use_cache:
                bt.logging.info("ToolManager.run: cache hit for smart scraper prompt.")
                cached_completion = cached_row["completion"]
                tool_payloads = cached_row.get("tool_payloads") or []
                if ScraperTextRole.FINAL_SUMMARY not in self.response_streamer.role_order:
                    self.response_streamer.role_order.append(ScraperTextRole.FINAL_SUMMARY)
                self.response_streamer.texts[ScraperTextRole.FINAL_SUMMARY] = [
                    cached_completion
                ]
                # Stream order: narrative summary as text (fills text_chunks), then
                # structured tool payloads, then terminal completion (validator synapse).
                await self._send_summary_text_stream(cached_completion)
                await self._emit_tool_payloads(tool_payloads)
                await self._emit_miner_link_scores(cached_row.get("miner_link_scores") or {})
                await self.response_streamer.send_completion_event()
                return

            actions = await self.detect_tools_to_use()

            toolkit_actions = {}

            independent_tools = []

            for action in actions:
                tool_name = action["action"]

                toolkit = find_toolkit_by_tool_name(tool_name)
                if toolkit:
                    toolkit_name = toolkit.name
                    if toolkit_name not in toolkit_actions:
                        toolkit_actions[toolkit_name] = []
                    toolkit_actions[toolkit_name].append(action)
                else:
                    bt.logging.info(
                        f"Tool {tool_name} does not belong to any toolkit and is not an independent tool."
                    )

            toolkit_tasks = []

            for toolkit_name, actions in toolkit_actions.items():
                toolkit_task = asyncio.create_task(self.run_toolkit(toolkit_name, actions))
                toolkit_tasks.append(toolkit_task)

            tool_tasks = []

            for action in independent_tools:
                tool_task = asyncio.create_task(self.run_tool(action))
                tool_tasks.append(tool_task)

            streaming_tasks = []

            for completed_task in asyncio.as_completed(toolkit_tasks):
                toolkit_name, results = await completed_task

                if results:
                    response, role = await find_toolkit_by_name(toolkit_name).summarize(
                        prompt=self.prompt,
                        model=self.openai_summary_model,
                        data=results,
                        system_message=self.system_message,
                    )

                    streaming_task = asyncio.create_task(
                        self.response_streamer.stream_response(response=response, role=role)
                    )

                    streaming_tasks.append(streaming_task)

            await asyncio.gather(*streaming_tasks)

            await self.finalize_summary_and_stream(
                self.response_streamer.get_full_text(),
            )

            await asyncio.gather(*tool_tasks)

            final_text = self.response_streamer.get_full_text()
            if not final_text.strip():
                bt.logging.warning(
                    "ToolManager.run: no summary produced; sending fallback completion."
                )
                if ScraperTextRole.FINAL_SUMMARY not in self.response_streamer.role_order:
                    self.response_streamer.role_order.append(ScraperTextRole.FINAL_SUMMARY)
                self.response_streamer.texts[ScraperTextRole.FINAL_SUMMARY] = [
                    "Summary: Request processing exceeded miner time budget. Partial data was collected."
                ]
                final_text = self.response_streamer.get_full_text()

            # Persist cache before sending terminal event so network/stream errors
            # do not lose computed results for subsequent identical requests.
            tool_payloads = self._build_tool_payloads()
            miner_link_scores: Dict[str, str] = {}
            try:
                miner_link_scores = await compute_miner_link_scores(
                    prompt=self.prompt,
                    manual_tool_names=self.manual_tool_names,
                    raw_tool_results=self._raw_tool_results,
                    normalize_web=self._normalize_web_search_content,
                    normalize_link_rows=self._normalize_link_rows,
                    normalize_youtube=self._normalize_youtube_items,
                    normalize_wikipedia=self._normalize_wikipedia_items,
                    normalize_arxiv=self._normalize_arxiv_items,
                    scoring_model=self.scoring_model,
                    scoring_system_message=self.scoring_system_message,
                )
            except Exception as e:
                bt.logging.warning(f"ToolManager: miner_link_scores failed: {e}")

            smart_scraper_cache.set(
                self.cache_key,
                final_text,
                tool_payloads=tool_payloads,
                miner_link_scores=miner_link_scores,
            )

            if not self.response_streamer.stream_tokens:
                await self._send_summary_text_stream(
                    self.response_streamer.get_full_text()
                )
            if not self.stream_intermediate_events:
                await self._emit_tool_payloads(tool_payloads)
                await self._emit_miner_link_scores(miner_link_scores)

            await self.response_streamer.send_completion_event()
            completion_sent = True
        except Exception as e:
            bt.logging.error(f"ToolManager.run failed: {e}")
            # Keep the stream contract intact even when internal failures happen.
            fallback_completion = {
                "type": "completion",
                "content": self.response_streamer.get_full_text() or "",
            }
            if fallback_completion["content"]:
                smart_scraper_cache.set(
                    self.cache_key,
                    fallback_completion["content"],
                    tool_payloads=self._build_tool_payloads(),
                    miner_link_scores={},
                )
            await self.send(
                {
                    "type": "http.response.body",
                    "body": json.dumps(fallback_completion).encode("utf-8"),
                    "more_body": False,
                }
            )
            completion_sent = True
            raise
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass

    async def _send_keepalive(self):
        heartbeat_event = {
            "type": "flow",
            "content": {
                "id": "stream_keepalive",
                "type": "Description",
                "content": "Processing request",
                "status": "in_progress",
            },
        }
        await self.send(
            {
                "type": "http.response.body",
                "body": json.dumps(heartbeat_event).encode("utf-8"),
                "more_body": True,
            }
        )

    async def _stream_keepalive(self, interval_seconds: float = 1.5):
        while True:
            await asyncio.sleep(interval_seconds)
            await self._send_keepalive()

    async def detect_tools_to_use(self):
        # If user provided tools manually, use them
        if not self.manual_tool_names:
            raise ValueError(
                "No manual tool names provided. Please specify tools to use."
            )

        return [
            {"action": tool_name, "args": self.prompt}
            for tool_name in self.manual_tool_names
        ]

    async def run_toolkit(self, toolkit_name, actions):
        tasks = [asyncio.create_task(self.run_tool(action)) for action in actions]
        toolkit_instance = self.toolkit_name_to_instance[toolkit_name]

        if not toolkit_instance:
            return

        toolkit_instance.tool_manager = self
        toolkit_results = {}

        for completed_task in asyncio.as_completed(tasks):
            result, _, tool_name = await completed_task

            if result is not None:
                toolkit_results[tool_name] = result

        return toolkit_name, toolkit_results

    async def run_tool(self, action: Dict[str, str]):
        tool_name = action.get("action")
        tool_args = action.get("args")
        tool_instance = self.tool_name_to_instance.get(tool_name)

        if not tool_instance:
            return

        bt.logging.info(f"Running tool: {tool_name} with args: {tool_args}")

        tool_instance.tool_manager = self
        result = None

        try:
            if isinstance(tool_args, dict):
                result = await tool_instance._arun(**tool_args)
            elif isinstance(tool_args, str):
                result = await tool_instance._arun(tool_args)
        except Exception as e:
            bt.logging.error(f"Error running tool {tool_name}: {e}")

        if result is not None:
            self._raw_tool_results[tool_name] = result

        if (
            self.stream_intermediate_events
            and tool_instance.send_event
            and result is not None
        ):
            bt.logging.info(f"Sending event with data from {tool_name} tool")

            await tool_instance.send_event(
                send=self._send_intermediate_event,
                response_streamer=self.response_streamer,
                data=result,
            )

        return result, find_toolkit_by_tool_name(tool_name).name, tool_name

    async def _send_intermediate_event(self, message: Dict[str, Any]):
        """Guard intermediate ASGI events from accidentally closing the stream."""
        safe_message = dict(message)
        safe_message["type"] = "http.response.body"
        safe_message["more_body"] = True
        await self.send(safe_message)

    def _normalize_web_search_content(self, result: Any) -> List[Dict[str, Any]]:
        """
        SerpAPI returns a dict with organic_results; validators expect a list of
        {title, link, snippet} for search_results (see ScraperStreamingSynapse.get_search_results_by_tools).
        """
        if isinstance(result, str) or result is None:
            return []
        if isinstance(result, list):
            out: List[Dict[str, Any]] = []
            for item in result:
                if not isinstance(item, dict):
                    continue
                link = item.get("link") or item.get("url")
                if not link:
                    continue
                out.append(
                    {
                        "title": item.get("title", ""),
                        "link": link,
                        "snippet": item.get("snippet", ""),
                    }
                )
            return out[:50]
        if isinstance(result, dict):
            merged: List[Dict[str, Any]] = []
            for key in ("organic_results", "news_results"):
                block = result.get(key) or []
                if not isinstance(block, list):
                    continue
                for item in block:
                    if not isinstance(item, dict):
                        continue
                    link = item.get("link") or item.get("url")
                    if not link:
                        continue
                    merged.append(
                        {
                            "title": item.get("title", ""),
                            "link": link,
                            "snippet": item.get("snippet", ""),
                        }
                    )
            return merged[:50]
        return []

    def _normalize_link_rows(self, items: Any) -> List[Dict[str, Any]]:
        """
        Validators use get_links_from_search_results / verify_link_sources which require
        each row to have a \"link\" key (see neurons/validators/reward/summary_relevance.py).
        Serp/Reddit/HN rows often use \"url\" instead.
        """
        if not isinstance(items, list):
            return []
        out: List[Dict[str, Any]] = []
        for row in items[:50]:
            if not isinstance(row, dict):
                continue
            link = row.get("link") or row.get("url")
            if not link:
                continue
            out.append(
                {
                    "title": row.get("title", ""),
                    "link": link,
                    "snippet": row.get("snippet")
                    or row.get("summary", "")
                    or "",
                }
            )
        return out

    def _normalize_youtube_items(self, items: Any) -> List[Dict[str, Any]]:
        if not isinstance(items, list):
            return []
        out: List[Dict[str, Any]] = []
        for v in items[:50]:
            if not isinstance(v, dict):
                continue
            link = v.get("link") or v.get("url")
            if not link and v.get("url_suffix"):
                link = f"https://www.youtube.com{v['url_suffix']}"
            if not link:
                continue
            snip = (
                v.get("long_desc")
                or v.get("description")
                or v.get("channel")
                or ""
            )
            if not isinstance(snip, str):
                snip = str(snip)
            out.append(
                {
                    "title": v.get("title", ""),
                    "link": link,
                    "snippet": snip[:4000],
                }
            )
        return out

    def _normalize_wikipedia_items(self, items: Any) -> List[Dict[str, Any]]:
        return self._normalize_link_rows(items)

    def _normalize_arxiv_items(self, items: Any) -> List[Dict[str, Any]]:
        if not isinstance(items, list):
            return []
        out: List[Dict[str, Any]] = []
        for row in items[:50]:
            if not isinstance(row, dict):
                continue
            link = row.get("link") or row.get("arxiv_url") or row.get("url")
            if not link:
                continue
            out.append(
                {
                    "title": (row.get("title") or "").replace("\n", " ").strip(),
                    "link": link,
                    "snippet": row.get("snippet", "") or "",
                }
            )
        return out

    def _normalize_payload_content(self, payload_type: str, content: Any) -> Any:
        if payload_type == "search" and isinstance(content, dict):
            return self._normalize_web_search_content(content)
        if payload_type == "search":
            return self._normalize_link_rows(content)
        if payload_type == "youtube_search":
            return self._normalize_youtube_items(content)
        if payload_type == "wikipedia_search":
            return self._normalize_wikipedia_items(content)
        if payload_type == "arxiv_search":
            return self._normalize_arxiv_items(content)
        if payload_type in ("reddit_search", "hacker_news_search"):
            return self._normalize_link_rows(content)
        return content

    async def _send_summary_text_stream(self, text: str) -> None:
        """Stream the full answer as small text chunks (validator text_chunks + streaming penalty)."""
        role = ScraperTextRole.FINAL_SUMMARY.value
        pieces = _split_text_for_streaming_penalty_chunks(text)
        # Concatenate many JSON objects per ASGI body (still parsed as separate events).
        batch: List[str] = []
        batch_bytes = 0
        max_batch_bytes = 48_000
        for piece in pieces:
            one = json.dumps({"type": "text", "role": role, "content": piece})
            if batch and batch_bytes + len(one) > max_batch_bytes:
                await self.send(
                    {
                        "type": "http.response.body",
                        "body": "".join(batch).encode("utf-8"),
                        "more_body": True,
                    }
                )
                batch = []
                batch_bytes = 0
            batch.append(one)
            batch_bytes += len(one)
        if batch:
            await self.send(
                {
                    "type": "http.response.body",
                    "body": "".join(batch).encode("utf-8"),
                    "more_body": True,
                }
            )

    async def _emit_tool_payloads(self, payloads: List[Dict[str, Any]]) -> None:
        """Emit tweets / search JSON events (same schema as tool send_event)."""
        if not payloads:
            bt.logging.info("ToolManager: no tool payloads to emit (empty raw results?)")
            return
        bt.logging.info(
            "ToolManager: emitting %d tool stream payload(s): %s",
            len(payloads),
            [p.get("type") for p in payloads if isinstance(p, dict)],
        )
        for item in payloads:
            if not isinstance(item, dict) or "type" not in item:
                continue
            out = dict(item)
            ptype = out.get("type")
            if ptype == "tweets":
                pass
            else:
                raw = out.get("content")
                norm = self._normalize_payload_content(str(ptype), raw)
                if isinstance(norm, list) and not norm and ptype not in _STREAM_TYPES_EMIT_EMPTY:
                    continue
                if norm is not None:
                    out["content"] = norm
            await self.send(
                {
                    "type": "http.response.body",
                    "body": json.dumps(out, default=str).encode("utf-8"),
                    "more_body": True,
                }
            )

    async def _emit_miner_link_scores(self, scores: Dict[str, str]) -> None:
        """
        Emit miner_link_scores for MinerScorePenaltyModel (same keys/labels as
        validator grouped_val_score_responses). Empty dict yields max penalty.
        """
        if not self.stream_intermediate_events:
            await self.send(
                {
                    "type": "http.response.body",
                    "body": json.dumps(
                        {"type": "miner_link_scores", "content": scores or {}},
                        default=str,
                    ).encode("utf-8"),
                    "more_body": True,
                }
            )

    def _build_tool_payloads(self) -> List[Dict[str, Any]]:
        """Build stream payloads from raw tool results (order follows manual_tool_names)."""
        payloads: List[Dict[str, Any]] = []
        for name in self.manual_tool_names:
            result = self._raw_tool_results.get(name)
            if result is None:
                continue
            if name == "Twitter Search":
                tweets = result[0] if isinstance(result, tuple) else result
                if isinstance(tweets, list) and tweets:
                    payloads.append({"type": "tweets", "content": tweets})
            elif name == "Web Search":
                norm = self._normalize_web_search_content(result)
                payloads.append({"type": "search", "content": norm})
            elif name == "Wikipedia Search":
                norm = self._normalize_wikipedia_items(result)
                payloads.append({"type": "wikipedia_search", "content": norm})
            elif name == "Youtube Search":
                norm = self._normalize_youtube_items(result)
                payloads.append({"type": "youtube_search", "content": norm})
            elif name == "ArXiv Search":
                norm = self._normalize_arxiv_items(result)
                payloads.append({"type": "arxiv_search", "content": norm})
            elif name == "Reddit Search":
                norm = self._normalize_link_rows(result)
                payloads.append({"type": "reddit_search", "content": norm})
            elif name == "Hacker News Search":
                norm = self._normalize_link_rows(result)
                payloads.append(
                    {"type": "hacker_news_search", "content": norm}
                )
        return payloads

    def _remaining_seconds(self, default: float = 30.0) -> float:
        if self.request_deadline is None:
            return default
        remaining = self.request_deadline - time.monotonic()
        return max(0.2, remaining)

    async def intro_text(self, model, tool_names):
        bt.logging.trace("miner.intro_text => ", self.miner.config.miner.intro_text)
        # bt.logging.trace("Synapse.is_intro_text => ", self.is_intro_text)
        if not self.miner.config.miner.intro_text:
            return

        # if not self.is_intro_text:
        #     return

        bt.logging.trace("Run intro text")

        tool_names = ", ".join(tool_names)

        content = f"""
        Generate introduction for that prompt: "{self.prompt}".
        You are going to use {tool_names} to fetch information.

        Something like it: "To effectively address your query, my approach involves a comprehensive analysis and integration of relevant Twitter and web search data. Here's how it works:

        Question or Topic Analysis: I start by thoroughly examining your question or topic to understand the core of your inquiry or the specific area you're interested in.

        Twitter Data Search: Next, I delve into Twitter, seeking out information, discussions, and insights that directly relate to your prompt.
        Web search: Next, I search web, seeking out information, discussions, and insights that directly relate to your prompt.

        Synthesis and Response: After gathering and analyzing this data, I compile my findings and craft a detailed response, which will be presented below"

        Output: Just return only introduction text without your comment
        """
        messages = [{"role": "user", "content": content}]
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.4,
            stream=True,
        )

        response_streamer = ResponseStreamer(send=self.send)
        await response_streamer.stream_response(
            response=response, role=ScraperTextRole.INTRO, wait_time=0.1
        )

        return response_streamer.get_full_text()

    async def finalize_summary_and_stream(self, information):
        content = f"""
            In <UserPrompt> provided User's prompt (Question).
            In <Information>, provided highlighted key information and relevant links from Twitter and Web Search.

            <UserPrompt>
            {self.prompt}
            </UserPrompt>

                Output Guidelines (Tasks):
                1. Final Summary: Conduct a thorough analysis of <TwitterData> in relation to <UserPrompt> and generate a comprehensive summary.
                Synthesize insights from both the <UserPrompt> and the <TwitterData> to formulate a well-rounded response. But don't provide any twitter link, which is not related to <UserPrompt>.
                2. Highlight Key Information: Identify and emphasize any crucial information that will be beneficial to the user.
            <Information>
            {information}
            </Information>
        """

        system_message = """As a summary analyst, your task is to provide users with a clear and concise summary derived from the given information and the user's query.

        Output Guidelines (Tasks):
        1. Summary: Conduct a thorough analysis of <Information> in relation to <UserPrompt> and generate a comprehensive summary.

        Operational Rules:
        1. Emphasis on Critical Issues: Focus on and clearly explain any significant issues or points of interest that emerge from the analysis.
        2. Seamless Integration: Avoid explicitly stating "Based on the provided <Information>" in responses. Assume user awareness of the data integration process.
        3. Not return text like <UserPrompt> to your response, make response easy to understand to any user.
        4. Start text with bold text "Summary:".
        """

        if self.system_message:
            system_message += f"5. Follow the next rules for summarizing the content: {self.system_message}"

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": content},
        ]

        response = await client.chat.completions.create(
            model=self.openai_summary_model,
            messages=messages,
            temperature=0.1,
            stream=True,
        )

        bt.logging.info(
            "================================== Final Summary Response Start ==================================="
        )
        bt.logging.info(
            f"{response}"
        )
        bt.logging.info(
            "================================== Final Summary Response End ==================================="
        )

        await self.response_streamer.stream_response(
            response=response, role=ScraperTextRole.FINAL_SUMMARY
        )

        bt.logging.info(
            "================================== Completion Response ==================================="
        )
        bt.logging.info(
            f"{self.response_streamer.get_full_text()}"
        )  # Print the full text at the end
        bt.logging.info(
            "================================== Completion Response ==================================="
        )
