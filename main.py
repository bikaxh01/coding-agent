from services.llm_service import LLMClient
from services.logger_service import logger


async def main():
    logger.info("Hello from coding-agent!")

    llm_client = LLMClient()
    messages = [
        {"role": "user", "content": "write 200 word of poem?"},
    ]
    async for res in llm_client.chat_completion(messages=messages, stream=True):
        if res.text_delta:
            logger.opt(raw=True).info(str(res.text_delta))
        if res.usages:
            logger.info("")
            logger.info("Token usages: {}", res.usages)
        if res.finish_reason:
            logger.info("Finish reason: {}", res.finish_reason)

        if res.error:
            logger.error(res.error)

    await llm_client.close()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
