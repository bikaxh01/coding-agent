from services.llm_service import LLMClient


async def main():
    print("Hello from coding-agent!")

    llm_client = LLMClient()
    messages = [
        {"role": "user", "content": "write 200 word of poem?"},
    ]
    async for res in llm_client.chat_completion(messages=messages, stream=True):
        if res.text_delta:
            print(res.text_delta, end="", flush=True)
        if res.usages:
            print("\n")
            print(res.usages)
        if res.finish_reason:
            print("\n")
            print(res.finish_reason)

    await llm_client.close()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
