import json

import numpy as np
import regex

# Structured output: at each step, only allow tokens that can still lead to valid text. The model keeps its preferences
# among those, and the result always parses.


def schema_pattern(schema):
  """A regular expression for the compact JSON that fits a small JSON schema, with every property in order."""
  if "enum" in schema:
    return "(?:" + "|".join(regex.escape(json.dumps(v)) for v in schema["enum"]) + ")"
  kind = schema["type"]
  if kind == "object":
    fields = [regex.escape(json.dumps(name)) + ":" + schema_pattern(value) for name, value in schema["properties"].items()]
    return r"\{" + ",".join(fields) + r"\}"
  if kind == "array":
    item = schema_pattern(schema["items"])
    return rf"\[(?:{item}(?:,{item})*)?\]"
  simple = {
      "string": r'"[^"\\\x00-\x1f]*"',  # shortcut: no escapes inside strings, add them when a field needs quotes
      "integer": r"-?(?:0|[1-9]\d*)",
      "number": r"-?(?:0|[1-9]\d*)(?:\.\d+)?",
      "boolean": "(?:true|false)",
      "null": "null",
  }
  return simple[kind]


def generate_matching(next_logits, tokens, pattern, max_tokens, temperature=0.0, eos_id=None):
  """Generates text that matches `pattern`. next_logits(ids so far) -> (V,) scores; tokens[i] is token i's text."""
  pattern = regex.compile(pattern)
  text, ids = "", []

  def legal(i):
    if i == eos_id:
      return pattern.fullmatch(text) is not None
    # partial=True also accepts text that is only the start of a match
    return tokens[i] != "" and pattern.fullmatch(text + tokens[i], partial=True) is not None

  for _ in range(max_tokens):
    logits = np.asarray(next_logits(ids), dtype=np.float64)
    if temperature:
      # the largest of (logits / temperature + Gumbel noise) is an exact softmax sample. Walking down the order to the
      # first legal token therefore samples from the softmax over the legal ones
      logits = logits / temperature + np.random.gumbel(size=len(logits))
    choice = next((int(i) for i in np.argsort(-logits) if legal(i)), None)
    if choice is None or choice == eos_id:  # nothing can follow, or the model is done
      break
    ids.append(choice)
    text += tokens[choice]
  if not pattern.fullmatch(text):
    raise ValueError(f"stopped in the middle of {text!r}")
  return text, ids
