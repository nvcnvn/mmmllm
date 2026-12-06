"""Qwen4's chat template and tokenizer, as transformers renders them, for tests/test_tokenizer.cpp.

  HF_HOME=/Volumes/T5/huggingface .venv/bin/python py/dump_qwen4_chat.py [MODEL] [OUT]

OUT defaults to $MLLM_CACHE/golden/qwen4-chat.json: {"strings": [[str, ids]], "chats": [{"messages", "effort", "ids"}]}.
apply_chat_template(add_generation_prompt=True, tokenize=True) of the golden chats (dump_golden.py) at effort high (the
default), off (enable_thinking=False) and low. An assistant message's <think>...</think> is passed as its
reasoning_content, which is how the C++ encode_chat reads it (the jinja reads only that field).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from dump_golden import MULTI, PAD, STRINGS
from mmmllm.ane import CACHE
from test_engine import PROMPTS

MODEL = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen4-35B-A3B-4bit"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(CACHE) / "golden" / "qwen4-chat.json"
EFFORTS = {"high": {}, "off": {"enable_thinking": False}, "low": {"reasoning_effort": "low"}}


def for_template(message):
    match = re.fullmatch(r"\s*<think>(.*?)</think>(.*)", message["content"], re.S)
    if message["role"] != "assistant" or not match:
        return message
    return {**message, "reasoning_content": match[1], "content": match[2]}


tokenizer = AutoTokenizer.from_pretrained(snapshot_download(MODEL, local_files_only=True))
chats = []
for messages in PROMPTS + [MULTI, PAD]:
    for effort, options in EFFORTS.items():
        ids = tokenizer.apply_chat_template([for_template(m) for m in messages], add_generation_prompt=True,
                                            tokenize=True, **options)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        chats.append({"messages": messages, "effort": effort, "ids": list(ids)})
strings = [[s, tokenizer.encode(s, add_special_tokens=False)] for s in STRINGS]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"model": MODEL, "strings": strings, "chats": chats}, ensure_ascii=False))
print(f"{OUT}: {len(strings)} strings, {len(chats)} chats")
