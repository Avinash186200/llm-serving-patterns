"""Token counting.

I use a simple word/punctuation split instead of a real tokenizer so the
repo has no tokenizer dependency. For English text, BPE tokenizers give
roughly 1.3 tokens per word, so these counts are a lower bound. All
comparisons in this repo are relative (strategy A vs B), and the same
counter is used everywhere, so the ratios hold.
"""
import re

_TOKEN = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))
