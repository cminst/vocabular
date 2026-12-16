"""Prepare stock and user-compressed Qwen chats with the same assistant targets."""

from collections.abc import Iterator
import json
import re
from unicodedata import normalize

from experiments.qwen_instruct_distill import InstructPrompts
from experiments.qwen_supermerge_rules import complete_pretokens


USER_SPAN = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)
THINK_REPLY = re.compile(r"<think>\s*(.*?)\s*</think>\s*(.+)", re.S)
CONTROL = re.compile(r"<\|[^<>\n]+\|>")


def conversation(row: dict, thinking: bool) -> list[dict] | None:
    values = row["messages"]
    if isinstance(values, str):
        values = json.loads(values)
    messages = []
    for value in values:
        role, content = value["role"], value["content"]
        if (role not in {"system", "user", "assistant"} or not isinstance(content, str)
                or not content.strip() or CONTROL.search(content)
                or value.get("functions") or value.get("function_calls") or value.get("tool_calls")):
            return None
        content = normalize("NFC", content.strip())
        if ("<think>" in content or "</think>" in content) and (not thinking or role != "assistant"):
            return None
        messages.append(dict(role=role, content=content))
    turns = messages[1:] if messages and messages[0]["role"] == "system" else messages
    if (not turns or len(turns) % 2
            or any(turn["role"] != ("assistant" if i % 2 else "user") for i, turn in enumerate(turns))):
        return None
    return messages


def encode_user_prompt(prompts: InstructPrompts, messages: list[dict], thinking: bool):
    rendered = prompts.render(messages, thinking=thinking)
    expected = [normalize("NFC", m["content"].strip()) for m in messages if m["role"] == "user"]
    spans = list(USER_SPAN.finditer(rendered))
    if [match[1] for match in spans] != expected:
        raise ValueError("Qwen rendered unexpected user-message boundaries")
    encoding = prompts.tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False)
    ids = encoding.ids
    tokenizer = prompts.super_tokenizer
    eligible = complete_pretokens(ids, encoding.word_ids, tokenizer.regular_base)
    allowed = [False] * len(ids)
    span = 0
    for i, (start, end) in enumerate(encoding.offsets):
        while span < len(spans) and start >= spans[span].end(1):
            span += 1
        if span == len(spans):
            break
        low, high = spans[span].span(1)
        allowed[i] = eligible[i] and low <= start < end <= high
    compressed, ends = tokenizer.merge_qwen(ids, allowed)
    start = 0
    for value, end in zip(compressed, ends, strict=True):
        if end == start + 1:
            if value != ids[start]:
                raise ValueError("a Qwen token changed without a merge")
        elif not all(allowed[start:end]):
            raise ValueError("SuperBPE crossed a user-message boundary")
        start = end
    return ids, compressed, rendered


def encode_conversation(prompts: InstructPrompts, messages: list[dict], thinking: bool,
                        max_sequence: int) -> Iterator[dict]:
    tokenizer = prompts.tokenizer.backend_tokenizer
    end_turn = prompts.tokenizer.eos_token
    if end_turn != "<|im_end|>":
        raise ValueError("unexpected Qwen end-of-turn marker")
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        reply = message["content"]
        if thinking:
            match = THINK_REPLY.fullmatch(reply)
            if match is None or not match[1].strip() or not match[2].strip():
                continue
            if any(tag in part for part in match.groups() for tag in ("<think>", "</think>")):
                continue
            reply = match[1].strip() + "\n</think>\n\n" + match[2].strip()
        original, compressed, rendered = encode_user_prompt(prompts, messages[:i], thinking)
        answer = tokenizer.encode(reply + end_turn, add_special_tokens=False).ids
        if len(original) + len(answer) > max_sequence or len(original) == len(compressed):
            continue
        if tokenizer.decode(original + answer, skip_special_tokens=False) != rendered + reply + end_turn:
            raise ValueError("Qwen IDs do not reproduce the shared response and original prompt")
        yield dict(original=original, compressed=compressed, answer=answer, turn=i)
