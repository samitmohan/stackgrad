import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stackgrad.text.search import BM25, top

# What stands between a model's text and code that runs. The model writes the arguments, and any web page or document it
# read may have told it what to write, so both are checked here, in code the text can't change.

TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def problems(value, schema, path="arguments"):
  """Everything wrong with `value` under a small JSON schema, as sentences the model can read and act on."""
  kind = schema.get("type")
  is_bool_as_number = isinstance(value, bool) and kind in ("integer", "number")  # Python counts True as 1
  if kind and (not isinstance(value, TYPES[kind]) or is_bool_as_number):
    return [f"{path} must be {kind}, got {type(value).__name__}"]
  found = []
  if "enum" in schema and value not in schema["enum"]:
    found.append(f"{path} must be one of {schema['enum']}")
  if "maxLength" in schema and len(value) > schema["maxLength"]:
    found.append(f"{path} is longer than {schema['maxLength']}")
  if "minimum" in schema and value < schema["minimum"]:
    found.append(f"{path} is below {schema['minimum']}")
  if "maximum" in schema and value > schema["maximum"]:
    found.append(f"{path} is above {schema['maximum']}")
  if kind == "object":
    known = schema.get("properties", {})
    found += [f"{path}.{name} is missing" for name in schema.get("required", []) if name not in value]
    for name, item in value.items():
      found += problems(item, known[name], f"{path}.{name}") if name in known else [f"{path}.{name} is not a known field"]
  if kind == "array":
    for i, item in enumerate(value):
      found += problems(item, schema.get("items", {}), f"{path}[{i}]")
  return found


@dataclass
class Tool:
  name: str
  description: str
  schema: dict
  run: object                    # keyword arguments -> text
  reads_untrusted: bool = False  # returns text that strangers wrote: a web page, an email, a document
  has_side_effect: bool = False  # sends, deletes, buys


class Toolbox:
  """Runs tool calls for one conversation.

  Prompt injection can't be filtered out reliably, because an instruction can be phrased in endless ways. So this doesn't
  try to spot one: after the model has read untrusted text, anything with a side effect needs a person's yes.
  """
  def __init__(self, tools, approve=lambda tool, arguments: False):
    self.tools = {t.name: t for t in tools}
    self.approve = approve
    self.has_read_untrusted = False

  def call(self, name, arguments):
    """Returns (text, is_error). Errors are text too: the model reads them and tries again."""
    tool = self.tools.get(name)
    if tool is None:
      return f"no tool named {name!r}; there are {sorted(self.tools)}", True
    wrong = problems(arguments, tool.schema)
    if wrong:
      return "; ".join(wrong), True
    if tool.has_side_effect and self.has_read_untrusted and not self.approve(tool, arguments):
      return f"{name} was not approved", True
    try:
      result = tool.run(**arguments)
    except Exception as e:  # noqa: BLE001 - a broken tool is something the model should hear about, not a crash
      return f"{name} failed: {e}", True
    if tool.reads_untrusted:
      self.has_read_untrusted = True
      # a label helps the model tell data from orders, but the approval above is what holds if it doesn't
      result = f"<untrusted source={json.dumps(name)}>\n{result.replace('</untrusted', '&lt;/untrusted')}\n</untrusted>"
    return result, False


def default_tools(documents):
  """A calculator, and keyword search over a list of texts."""
  from agent import calculate
  index = BM25(documents)

  def search(query, k=3):
    return "\n\n".join(f"[{i + 1}] {documents[i]}" for i in top(index.scores(query), k))
  text = {"type": "string", "maxLength": 1000}
  return [
      Tool("calculator", "Evaluate arithmetic, e.g. 48 * (7 - 2)", {"type": "object", "properties": {"expression": text}, "required": ["expression"]},
           calculate),
      Tool("search", "Find the passages that best match a query",
           {"type": "object", "properties": {"query": text, "k": {"type": "integer", "minimum": 1, "maximum": 10}}, "required": ["query"]},
           search, reads_untrusted=True),
  ]
