*This project has been created as part of the curriculum by mgracio-*

# Call Me Maybe

## Description

Call Me Maybe translates natural-language prompts into structured JSON function
calls using a small language model (Qwen3-0.6B). Rather than *answering* a
request, it outputs the function call that would answer it — the function name
and its arguments.

The core problem is reliability: a 0.6B model told to emit JSON freely is
unreliable at producing valid structured output. This project uses
**constrained decoding** to guarantee that every output is valid,
schema-compliant JSON *by construction*.

## Instructions

```sh
cd /sgoinfre/$USER
git clone <repository URL> call_me_maybe
cd call_me_maybe
```

```sh
curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/sgoinfre/$USER/.local/bin sh
export PATH="/sgoinfre/$USER/.local/bin:$PATH"
uv --version
```

```sh
export UV_PYTHON_INSTALL_DIR="/sgoinfre/$USER/.local/share/uv/python"
export UV_CACHE_DIR="/sgoinfre/$USER/.cache/uv"
export HF_HOME="/sgoinfre/$USER/.cache/huggingface"
export PIP_CACHE_DIR="/sgoinfre/$USER/.cache/pip"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
```

```sh
make install
make run
```

### Algorithm explanation

The program never asks the model for JSON and hopes. It generates only what
must come from the model — the function name and each argument value — and
assembles the JSON itself with pydantic + `json.dump`.

**Generation primitive.** The SDK exposes only `get_logits_from_input_ids`,
which returns a raw score (logit) for every token in the ~152k vocabulary. At
each step, `masked_argmax` sets the logit of every disallowed token to −∞ and
takes the argmax. Since −∞ can never be the maximum, only an allowed token can
ever be chosen — validity by construction.

**Function name.** Each function name is pre-tokenized into its token sequence.
`choose_name` walks those sequences like a tree: at each step the allowed set is
the next token of every name still matching what has been generated. The
model's logits pick the branch where the names diverge, so the result is always
exactly one valid name. The function descriptions are included in the context
to guide the choice.

**Arguments.** For the chosen function, each parameter is filled by type:
`number` and `integer` allow only digit tokens (plus `.` for `number`) and
convert the collected digits with `float()` / `int()`; `string` allows broad
content and stops at the closing quote. A JSON skeleton built with the values so
far is used as context, so each value is conditioned on the request and the
previous arguments.

### Design choices

- **Assemble JSON in Python, don't generate it.** The model only produces the
  name and values; `json.dump` on validated pydantic models guarantees valid
  JSON and the exact schema.
- **Function descriptions as context.** Including each function's description
  sharply improved function-selection accuracy — without hardcoding.
- **Abort on malformed input.** Missing files, invalid JSON, duplicate keys, or
  schema mismatches produce a clear message and a clean exit.
- **Generic pydantic models** (not per-function) so they generalize to any
  function set, not just the examples.
- **Duplicate JSON keys rejected at parse time** via `object_pairs_hook`, since
  `json.load` silently drops them (last-wins) before pydantic can see them.

### Performance analysis

- **Validity:** 100% of outputs are valid, schema-compliant JSON by
  construction.
- **Function selection:** correct on all provided-set prompts.
- **Arguments:** numbers and integers are extracted reliably; string arguments
  are accurate for clearly-specified values but can be imperfect for complex
  strings (long paths, escaped characters, regexes) due to the 0.6B model's
  generation quality.
- **Reliability:** generation is deterministic (argmax), so results are stable
  across runs, and the program runs within the time budget.

### Challenges faced

- The SDK needs torch, which has no Intel-Mac build, so development and testing
  were done on the 42 cluster.
- Byte-level tokenization: digits are single tokens, and a closing quote often
  arrives inside a *merged* token, which broke a naive token-ID stop condition —
  solved with decode-based handling.
- Function over-selection: with only the bare prompt as context the model
  over-picked one function; adding the descriptions fixed it.
- Small-model limits on faithfully reproducing complex strings (paths, embedded
  quotes) and on writing correct regexes.
- Typing an SDK that ships no type information — handled with a mypy module
  override and explicit coercions.

### Testing strategy

- Exploration scripts to inspect the vocabulary, tokenization, and logits.
- Each component (`choose_name`, `generate_number` / `generate_integer` /
  `generate_string`) tested in isolation before integration.
- End-to-end runs on the provided set and the moulinette private set.
- Robustness checks: missing file, invalid JSON, non-array JSON, schema
  mismatch, duplicate keys, and Ctrl+C — all handled gracefully.
- `flake8` and `mypy` kept clean throughout (`make lint`).

### Example usage

```sh
$ uv run python -m src
$ cat data/output/function_calls.json
[
  {
    "prompt": "add 2 and 3",
    "name": "fn_add_numbers",
    "parameters": { "a": 2.0, "b": 3.0 }
  }
]
```

## Resources

- Qwen / Qwen3 model documentation
- Background reading on constrained / structured decoding and function calling
  in LLMs

## AI Usage

AI (Claude) was used as a Socratic tutor: explaining concepts (tokenization,
logits, constrained decoding), reviewing code, and helping debug. All code was
written and is fully understood by the author; AI was not used to generate
unexplained solutions.