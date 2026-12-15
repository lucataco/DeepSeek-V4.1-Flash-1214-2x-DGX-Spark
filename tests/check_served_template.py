"""Compare the served chat template with DeepSeek's own 1214 template on API-shaped requests.

TensorFold's native engine cannot compile 1214's own template (it uses a `**{k: v}` call, which the engine's Jinja does not
support), so the server uses the recipe's model/chat_template.jinja. That template misses three of 1214's five golden
encodings, each on a message field an OpenAI-style request cannot carry: `tools` on a system message, DeepSeek's internal
`task` field, and image content blocks (which the server turns into placeholders before rendering). This test reshapes
each golden case the way it reaches the server over the API (tools as the top-level `tools` field, no `task`, images as
placeholders; DeepSeek's `latest_reminder` role is kept, though the server's API refuses it) and checks the served template renders the same prompt as DeepSeek's template, with and without the
generation prompt, in chat and thinking mode, at each reasoning effort.

  python3 tests/check_served_template.py recipe/model/chat_template.jinja
"""
import copy
import json
import sys
import urllib.request

import jinja2.exceptions
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522"
IMG = "<｜deepseek_image｜>"


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def env():
    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    e.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)
    e.globals["raise_exception"] = raise_exception
    return e


official_src = get(f"{BASE}/chat_template.jinja")
# DeepSeek's guards refuse the placeholder the server writes for each image; drop them as install-chat-template.sh does
guard_str = ('    {%- if content is string and IMG in content -%}\n'
             '        {{- raise_exception("Message content contains image special token " ~ IMG ~ ". Images should be '
             'provided as image content blocks.") -}}\n    {%- endif -%}\n')
msg = '{{- raise_exception("Text block contains image placeholder " ~ IMG ~ ". Images should be separate content blocks.") -}}'
for guard in (guard_str, '{%- if IMG in (b.text or "") -%}' + msg + '{%- endif -%}',
              '{%- if IMG in (s.get("text") or "") -%}' + msg + '{%- endif -%}'):
    assert guard in official_src
    official_src = official_src.replace(guard, "")
served = env().from_string(open(sys.argv[1]).read())
official = env().from_string(official_src)
cfg = json.loads(get(f"{BASE}/tokenizer_config.json"))
specials = {k: (v.get("content") if isinstance(v, dict) else v)
            for k, v in cfg.items() if k in ("bos_token", "eos_token", "pad_token", "unk_token")}


def api_shape(case):
    """The request as the server sees it after its own preprocessing."""
    case = copy.deepcopy(case if isinstance(case, dict) else {"messages": case})
    tools = case.get("tools") or []
    messages = []
    for m in case["messages"]:
        m = {k: v for k, v in m.items() if k not in ("task", "mask")}
        if m.get("tools"):
            tools += m.pop("tools")
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = "\n\n".join(IMG if p.get("type") in ("image", "image_url") else p.get("text", "") for p in c)
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", tc)
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    pass
        messages.append(m)
    return messages, tools or None


total = same = 0
for i in range(1, 6):
    messages, tools = api_shape(json.loads(get(f"{BASE}/encoding/tests/test_input_{i}.json")))
    for mode in ("chat", "thinking"):
        for effort in ("low", "high", "max"):
            for agp in (False, True):
                kw = dict(specials, messages=messages, tools=tools, add_generation_prompt=agp,
                          thinking_mode=mode, enable_thinking=mode == "thinking", reasoning_effort=effort)
                a, b = served.render(**kw), official.render(**kw)
                total += 1
                if a == b:
                    same += 1
                else:
                    n = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    print(f"case {i} {mode} effort={effort} gen={agp}: DIFF at {n}: served {a[max(0, n - 30):n + 50]!r} "
                          f"official {b[max(0, n - 30):n + 50]!r}")
print(f"{same}/{total} API-shaped renders identical")
sys.exit(0 if same == total else 1)
