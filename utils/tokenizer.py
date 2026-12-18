import tiktoken


def get_token_count(content: str, model: str = "gpt-4o"):

    enc = tiktoken.encoding_for_model(model)
    tokens = enc.encode(content)
    return len(tokens)
