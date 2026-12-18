import asyncio

import click

from services.llm_service import LLMClient
from services.logger_service import logger


async def _ask(prompt: str) -> None:
    llm_client = LLMClient()

    messages = [
        {"role": "system", "content": "Act as coding agent"},
        {"role": "user", "content": prompt},
    ]
    async for res in llm_client.chat_completion(messages=messages, stream=True):
        if res.text_delta:
            click.echo(str(res.text_delta), nl=False)
        if res.usages:
            logger.info("")
            logger.info("Token usages: {}", res.usages)
        if res.finish_reason:
            logger.info("Finish reason: {}", res.finish_reason)
        if res.error:
            logger.error("{}", res.error)

    await llm_client.close()


@click.command()
@click.option("--prompt", prompt="How may I help you today")
def main(prompt):
    asyncio.run(_ask(prompt))


if __name__ == "__main__":
    main()
