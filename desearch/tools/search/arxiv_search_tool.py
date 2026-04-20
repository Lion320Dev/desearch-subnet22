from typing import Type

import asyncio
import json
import bittensor as bt
from pydantic import BaseModel, Field
import arxiv
from desearch.tools.base import BaseTool
from desearch.tools.proxy import get_next_proxy, temporary_proxy_env


class ArxivSearchSchema(BaseModel):
    query: str = Field(
        ...,
        description="The search query for ArXiv search.",
    )


class ArxivSearchTool(BaseTool):
    """Tool that searches the Arxiv API."""

    name = "ArXiv Search"

    slug = "arxiv-search"

    description = (
        "A wrapper around Arxiv.org "
        "Useful for when you need to answer questions about Physics, Mathematics, "
        "Computer Science, Quantitative Biology, Quantitative Finance, Statistics, "
        "Electrical Engineering, and Economics "
        "from scientific articles on arxiv.org. "
        "Input should be a search query."
    )

    args_schema: Type[ArxivSearchSchema] = ArxivSearchSchema

    tool_id = "58e41492-40e2-40f4-b548-c72a3b36ac72"

    async def _arun(self, query: str) -> str:
        """Search Arxiv and return the results."""
        # Long prompts blow up the API URL and trigger 429s; keep a tight query.
        query = (query or "").strip()
        if len(query) > 400:
            query = query[:400]
        client = arxiv.Client()
        search = arxiv.Search(
            query=query, max_results=10, sort_by=arxiv.SortCriterion.Relevance
        )
        for attempt in range(3):
            try:
                results = []
                proxy_url = await get_next_proxy()
                with temporary_proxy_env(proxy_url):
                    for r in client.results(search):
                        results.append(
                            {
                                "title": r.title,
                                "arxiv_url": r.entry_id,
                            }
                        )
                return results
            except Exception as e:
                err_s = str(e).lower()
                if ("429" in str(e) or "too many requests" in err_s) and attempt < 2:
                    wait_s = 2.0 * (attempt + 1)
                    bt.logging.warning(
                        f"ArXiv rate limited; retrying in {wait_s}s ({e})"
                    )
                    await asyncio.sleep(wait_s)
                    continue
                bt.logging.error(f"Error running tool ArXiv Search: {e}")
                raise
        return []

    async def send_event(self, send, response_streamer, data):
        if not data:
            return

        search_results_response_body = {
            "type": "arxiv_search",
            "content": data,
        }

        await send(
            {
                "type": "http.response.body",
                "body": json.dumps(search_results_response_body).encode("utf-8"),
                "more_body": True,
            }
        )

        bt.logging.info("ArXiv search results data sent")
