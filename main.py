import asyncio

import click

from agent.agent import Agent
from agent.events import AgentEventTypes
from services.logger_service import logger


class CLI:

    def __init__(self):

        self._agent: Agent | None = None

    async def run_singe(self, prompt):
        async with Agent() as agent:
            self._agent = agent
            await self._process_message(prompt)

    async def _process_message(self, prompt: str = ""):

        async for res in self._agent.run(prompt=prompt):
            if res.type is AgentEventTypes.TEXT_DELTA:
                click.echo(res.data.get("content") or "", nl=False)
            elif res.type is AgentEventTypes.AGENT_END:
                if res.data.get("usages"):
                    logger.info("")
                    logger.info("Token usages: {}", res.data["usages"])
                finish_reason = (res.data.get("response") or {}).get("finish_reason")
                if finish_reason:
                    logger.info("Finish reason: {}", finish_reason)
            elif res.type is AgentEventTypes.AGENT_ERROR:
                logger.error("{}", res.data.get("error"))


@click.command()
@click.option("--prompt", prompt="How may I help you today")
def main(prompt):
    cli = CLI()
    asyncio.run(cli.run_singe(prompt))


if __name__ == "__main__":
    main()
