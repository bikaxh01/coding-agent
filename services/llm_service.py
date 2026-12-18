import asyncio
from services.logger_service import logger

from openai import APIConnectionError, APIError, AsyncOpenAI, RateLimitError
from dotenv import load_dotenv
from collections.abc import AsyncGenerator
from services.response import TextDelta, StreamEvent, StreamEventType, TokenUsages
import os

load_dotenv()


class LLMClient:

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self.base_url = os.getenv("LLM_BASE_URL")
        self.api_key = os.getenv("LLM_API_KEY")
        self._max_retires = 3
        self._model = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"

    def get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            return self._client
        return self._client

    async def close(self):
        if self._client:
            await self._client.close()
            self._client = None

    async def chat_completion(
        self, messages: list[dict], stream: bool = False
    ) -> AsyncGenerator[StreamEvent]:

        for attempt in range(self._max_retires + 1):
            logger.debug("Attempt count {}", attempt)
            try:
                client = self.get_client()
                kwargs = {
                    "model": self._model,
                    "stream": stream,
                    "messages": messages,
                    # "reasoning_effort": "none",
                }

                if stream:
                    kwargs["stream_options"] = {"include_usage": True}
                    async for event in self._stream_response(
                        client=client, kwargs=kwargs
                    ):
                        yield event
                    break  # stream completed successfully; do not retry
                else:
                    event = await self._non_stream_response(
                        client=client, kwargs=kwargs
                    )
                    yield event
                    break  # non-stream completed successfully; do not retry
            except RateLimitError as e:

                if attempt < self._max_retires:
                    wait_time = 2**attempt
                    logger.opt(exception=True).warning(
                        "Rate limit hit (attempt {}/{}), retrying in {}s",
                        attempt + 1,
                        self._max_retires + 1,
                        wait_time,
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.exception("Rate limit max retries reached")
                    yield StreamEvent.make_error(err_msg=f"Rate limit max-retie reached {e}")
                    break
            except APIConnectionError as e:
                if attempt < self._max_retires:
                    wait_time = 2**attempt
                    logger.opt(exception=True).warning(
                        "API connection error (attempt {}/{}), retrying in {}s",
                        attempt + 1,
                        self._max_retires + 1,
                        wait_time,
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.exception("API connection error max retries reached")
                    yield StreamEvent.make_error(
                        err_msg=f"Api Connection error max-retie reached {e}",
                    )
                    break
            except APIError as e:
                if attempt < self._max_retires:
                    wait_time = 2**attempt
                    logger.opt(exception=True).warning(
                        "API error (attempt {}/{}), retrying in {}s",
                        attempt + 1,
                        self._max_retires + 1,
                        wait_time,
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.exception("API error max retries reached")
                    yield StreamEvent.make_error(
                        err_msg=f"Api error max-retie reached {e}",
                    )
                    break

    async def _stream_response(
        self, client: AsyncOpenAI, kwargs
    ) -> AsyncGenerator[StreamEvent, None]:
        stream = await client.chat.completions.create(**kwargs)
        finish_reason = None
        usages = None

        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            content = choice.delta.content if choice else None
            if choice and choice.finish_reason:
                finish_reason = choice.finish_reason

            if chunk.usage:
                usage = chunk.usage
                cached_tokens = 0
                if usage.prompt_tokens_details:
                    cached_tokens = getattr(
                        usage.prompt_tokens_details, "cached_tokens", 0
                    )

                usages = TokenUsages(
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    cached_tokens=cached_tokens,
                )

            if content:
                delta_content = TextDelta(content=content)
                yield StreamEvent(StreamEventType.TEXT_DELTA, text_delta=delta_content)

        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETED,
            usages=usages,
            finish_reason=finish_reason,
        )

    async def _non_stream_response(self, client: AsyncOpenAI, kwargs) -> StreamEvent:

        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        text_delta = None
        token_usages = None
        if message.content:
            text_delta = TextDelta(message.content)

        if response.usage:
            usage = response.usage
            cached_tokens = 0
            if usage.prompt_tokens_details:
                cached_tokens = getattr(usage.prompt_tokens_details, "cached_tokens", 0)

            token_usages = TokenUsages(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cached_tokens=cached_tokens,
            )

        return StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETED,
            text_delta=text_delta,
            usages=token_usages,
            finish_reason=choice.finish_reason,
        )
