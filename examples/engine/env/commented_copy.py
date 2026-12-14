# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Commented-copy task for the long-context RL example: synthetic prompts and a rule-based reward.

A prompt is a long synthetic Python module, as long as the caller's token budget, followed by a request to
copy one of its functions and comment it. The reward is ``density`` when the copy is exact (``fidelity``
is 1) and 0 otherwise:

* ``fidelity``: the share of matching lines, in [0, 1], between the response's code with comments and
  docstrings removed and the requested function. The function sits at a random depth of the prompt and its
  names and constants are random, so a high value needs the long context.
* ``density``: with ``amount = comment characters / (comment_ratio * code characters)``, it rises with
  ``amount`` to 1, stays 1 up to ``amount = 1.2`` and falls to 0 at ``amount = 2``. The prompt asks for
  comments but not for an amount, so a pretrained model starts low and the reward leaves room to climb.

A reward of ``fidelity * density`` with an uncapped amount does not plateau: it pays a rewritten function
with many comments more than an exact copy with few, and the policy learns to write ever longer comments
and to change the code. Hence the exact-copy gate and the fall beyond the asked amount.

Only the standard library is used, so the task can be tested without a GPU or a model.
"""

from __future__ import annotations

import ast
import io
import random
import re
import tokenize
from dataclasses import dataclass
from difflib import SequenceMatcher


INSTRUCTION = (
    "Copy the function `{name}` from the code above and add comments that explain it. "
    "Answer with one ```python code block that contains only this function."
)

_VERBS = ("load", "merge", "scale", "clamp", "fold", "route", "pack", "trim", "blend", "rank", "shift", "audit")
_NOUNS = (
    "offset",
    "weight",
    "limit",
    "total",
    "count",
    "ratio",
    "delta",
    "index",
    "width",
    "score",
    "batch",
    "level",
    "phase",
    "margin",
    "stride",
    "budget",
)
_OPERATORS = ("+", "-", "*", "//", "%")
_FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)
# Density in multiples of the asked comment amount: 1 up to _FULL_UNTIL, then down to 0 at _ZERO_AT.
_FULL_UNTIL = 1.2
_ZERO_AT = 2.0


@dataclass
class CopyPrompt:
    """One prompt: its chat-templated token ids and the function the response is graded against."""

    index: int
    prompt_ids: list[int]
    target_name: str
    target_source: str


def _expression(rng: random.Random, names: list[str]) -> str:
    right = rng.choice(names) if rng.random() < 0.5 else str(rng.randint(2, 997))
    return f"{rng.choice(names)} {rng.choice(_OPERATORS)} {right}"


def _function_source(rng: random.Random, name: str) -> str:
    """One comment-free function with random names and constants: it can be copied but not guessed."""
    names = rng.sample(_NOUNS, 3)
    lines = [f"def {name}({', '.join(names)}):"]
    for _ in range(rng.randint(4, 8)):
        target = rng.choice(_NOUNS)
        value = _expression(rng, names)
        kind = rng.random()
        if kind < 0.5:
            lines.append(f"    {target} = {value}")
        elif kind < 0.75:
            lines.append(f"    if {_expression(rng, names)} > {rng.randint(2, 997)}:")
            lines.append(f"        {target} = {value}")
        else:
            lines.append(f"    for step in range({rng.randint(2, 64)}):")
            lines.append(f"        {target} = {value} + step")
        if target not in names:
            names.append(target)
    lines.append(f"    return {_expression(rng, names)}")
    return "\n".join(lines) + "\n"


def build_prompt(index: int, tokenizer, *, prompt_tokens: int, seed: int, thinking: bool) -> CopyPrompt:
    """Prompt ``index`` of the stream ``seed``: the same on every rank and at most ``prompt_tokens`` long.

    Args:
        index: Position in the stream; also the ``CopyPrompt.index`` that groups a prompt's samples.
        tokenizer: HF tokenizer of the policy (chat template and token count).
        prompt_tokens: Token budget of the chat-templated prompt.
        seed: Stream seed; ``(seed, index)`` fixes the module, the requested function and its depth.
        thinking: The chat template's ``enable_thinking``; reasoning is not graded and costs generation.

    Returns:
        The prompt, filled to within a few percent of the budget.
    """
    rng = random.Random(f"{seed}:{index}")
    salt, depth = rng.randrange(0x10000), rng.random()

    def function(position: int) -> str:
        # An odd multiplier is a bijection modulo 2**16: unique tags that do not reveal the position.
        tag = (position * 40503 + salt) % 0x10000
        function_rng = random.Random(f"{seed}:{index}:{position}")
        name = f"{function_rng.choice(_VERBS)}_{function_rng.choice(_NOUNS)}_{tag:04x}"
        return _function_source(function_rng, name)

    def render(count: int) -> CopyPrompt:
        functions = [function(position) for position in range(count)]
        target = functions[int(depth * count)]
        name = target[len("def ") : target.index("(")]
        content = "\n\n".join(functions) + "\n\n" + INSTRUCTION.format(name=name)
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=thinking,
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return CopyPrompt(index=index, prompt_ids=list(ids), target_name=name, target_source=target)

    # The token count is close to linear in the number of functions: scale a probe to the budget, then
    # scale down again for as long as the result is over it.
    count, used = 64, len(render(64).prompt_ids)
    while True:
        scaled = count * prompt_tokens // used
        count = min(count - 1, scaled) if used > prompt_tokens else scaled
        if count < 1:
            raise ValueError(f"prompt_tokens={prompt_tokens} does not fit one function and the request.")
        prompt = render(count)
        used = len(prompt.prompt_ids)
        if used <= prompt_tokens:
            return prompt


def _size(text: str) -> int:
    """Characters of ``text`` without whitespace, so indentation and padding do not count."""
    return len("".join(text.split()))


def _strip_comments(code: str) -> tuple[str, int] | None:
    """``code`` without comments and docstrings, normalized by ``ast.unparse``, and the size of what was removed.

    Returns ``None`` when ``code`` is not valid Python.
    """
    try:
        tree = ast.parse(code)
        comments = [
            token.string.lstrip("#")
            for token in tokenize.generate_tokens(io.StringIO(code).readline)
            if token.type == tokenize.COMMENT
        ]
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                docstring = ast.get_docstring(node, clean=False)
                if docstring is not None:
                    comments.append(docstring)
                    node.body = node.body[1:] or [ast.Pass()]
        return ast.unparse(tree), sum(_size(comment) for comment in comments)
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
        return None


def grade(response: str, target_source: str, *, comment_ratio: float) -> tuple[float, float]:
    """``(fidelity, density)`` of one response; both are 0 when its code is not valid Python.

    The code is the first fenced block after any reasoning, or the whole answer when there is no fence.
    Density is measured against the requested function's size, not the response's, so that leaving code
    out cannot raise it. It is 1 for one to ``_FULL_UNTIL`` times the asked amount of comments and falls
    to 0 at ``_ZERO_AT`` times, so that writing more than was asked for is not paid.
    """
    answer = response.rsplit("</think>", 1)[-1]
    fenced = _FENCE.search(answer)
    stripped = _strip_comments(fenced.group(1) if fenced else answer)
    if stripped is None:
        return 0.0, 0.0
    code, comment_size = stripped
    reference = ast.unparse(ast.parse(target_source))
    fidelity = SequenceMatcher(None, reference.splitlines(), code.splitlines(), autojunk=False).ratio()
    amount = comment_size / (comment_ratio * _size(reference))
    density = max(0.0, min(amount, 1.0, (_ZERO_AT - amount) / (_ZERO_AT - _FULL_UNTIL)))
    return fidelity, density


def score(sample, *, comment_ratio: float) -> float:
    """Reward of one sample: ``density`` for an exact copy, else 0; both parts are kept in ``sample.extras``."""
    fidelity, density = grade(sample.text, sample.prompt.target_source, comment_ratio=comment_ratio)
    sample.extras.update(fidelity=fidelity, density=density)
    return density if fidelity == 1.0 else 0.0


_NOT_CODE = (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)


def _code_lines(code: str) -> dict[int, tuple[int, str]] | None:
    """The lines of ``code`` that hold code, by 1-based line number: indentation and tokens, spacing normalized.

    Comments and docstrings are not code. Returns ``None`` when ``code`` is not valid Python.
    """
    try:
        tree = ast.parse(code)
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
        return None
    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                docstring_lines.update(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    lines: dict[int, tuple[int, str]] = {}
    for token in tokens:
        number, column = token.start
        if token.type in _NOT_CODE or number in docstring_lines:
            continue
        indent, text = lines.get(number, (column, ""))
        lines[number] = (indent, f"{text} {token.string}")
    return lines


def line_credits(response: str, target_source: str) -> list[int] | None:
    """Credit for the copy of every line of ``response``, the lines being ``response.split("\\n")``.

    1 is a code line of the requested function in its place; -1 a code line that is not (changed, added, or
    written where a line of the function was left out); 0 a line without code (comment, docstring, blank,
    fence, prose). Returns ``None`` when the response's code is not valid Python.

    A response-level reward tells the policy that a copy was wrong but not where. These credits are for a
    per-token advantage that holds the copied lines in place while the comments are trained.
    """
    answer = response.rsplit("</think>", 1)[-1]
    fenced = _FENCE.search(answer)
    code_start = len(response) - len(answer) + (fenced.start(1) if fenced else 0)
    mine = _code_lines(fenced.group(1) if fenced else answer)
    if mine is None:
        return None
    first_line = response.count("\n", 0, code_start)
    numbers = sorted(mine)
    reference = _code_lines(target_source)
    wanted = [reference[number] for number in sorted(reference)]
    matcher = SequenceMatcher(None, wanted, [mine[number] for number in numbers], autojunk=False)
    credits = [0] * (response.count("\n") + 1)
    left_out = []
    for tag, _, _, start, end in matcher.get_opcodes():
        for position in range(start, end):
            credits[first_line + numbers[position] - 1] = 1 if tag == "equal" else -1
        if tag == "delete" and start < len(numbers):
            left_out.append(start)
    for position in left_out:  # the line written where a line of the function was due
        credits[first_line + numbers[position] - 1] = -1
    return credits


def token_credits(response: str, target_source: str, pieces: list[str]) -> list[int] | None:
    """``line_credits`` for every response token, given the text each token decodes to.

    A token has the credit of the line its first character is on. Returns ``None`` when the code is not
    valid Python or when ``pieces`` do not hold the response's line breaks, so the caller can fall back to
    one advantage for the whole response.
    """
    credits = line_credits(response, target_source)
    if credits is None or sum(piece.count("\n") for piece in pieces) != len(credits) - 1:
        return None
    line = 0
    per_token = []
    for piece in pieces:
        per_token.append(credits[line])
        line += piece.count("\n")
    return per_token
