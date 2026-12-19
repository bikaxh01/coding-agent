import asyncio

import click

from agent.agent import Agent
from agent.events import AgentEventTypes
from ui import TUI


class CLI:

    def __init__(self):
        self._agent: Agent | None = None
        self._tui = TUI()

    async def run_singe(self, prompt):
        self._tui.banner()
        async with Agent() as agent:
            self._agent = agent
            await self._process_message(prompt)

    async def _process_message(self, prompt: str = ""):
        try:
            async for res in self._agent.run(user_query=prompt):
                if res.type is AgentEventTypes.TEXT_DELTA:
                    self._tui.stream_text(res.data.get("content") or "")
                elif res.type is AgentEventTypes.AGENT_END:
                    self._tui.end_stream()
                    if res.data.get("usages"):
                        self._tui.show_usages(res.data["usages"])
                    finish_reason = (res.data.get("response") or {}).get("finish_reason")
                    self._tui.show_finish_reason(finish_reason)
                elif res.type is AgentEventTypes.AGENT_ERROR:
                    self._tui.end_stream()
                    self._tui.show_error(res.data.get("error"))
        finally:
            self._tui.end_stream()


@click.command()
@click.option("--prompt", prompt="How may I help you today")
def main(prompt):
    cli = CLI()
    asyncio.run(cli.run_singe(prompt))


if __name__ == "__main__":
    main()
