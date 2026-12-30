import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools import Toolbox, default_tools

# A Model Context Protocol server: any MCP client can list these tools and call them. The protocol is JSON-RPC, one JSON
# object per line, read from stdin and answered on stdout. Try it by hand:
#   echo '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}' | uv run python apps/mcp_server.py notes.txt

# shortcut: the handshake version of the protocol. 2026-07-28 replaced initialize with server/discover; a client that speaks both
# sees the error below and falls back to this one. Add discover when a client you use stops speaking 2025-11-25
VERSION = "2025-11-25"
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


class Server:
  def __init__(self, toolbox):
    self.toolbox = toolbox

  def handle(self, line):
    """One line in, one line out, or None for a notification, which gets no answer."""
    try:
      message = json.loads(line)
    except json.JSONDecodeError:
      return self.error(None, PARSE_ERROR, "not JSON")
    if not isinstance(message, dict) or not isinstance(message.get("method"), str):
      return self.error(None, INVALID_REQUEST, "expected an object with a method")
    if "id" not in message:
      return None

    method, params = message["method"], message.get("params") or {}
    if method == "initialize":
      result = {"protocolVersion": VERSION, "capabilities": {"tools": {}}, "serverInfo": {"name": "stackgrad", "version": "1"}}
    elif method == "ping":
      result = {}
    elif method == "tools/list":
      tools = self.toolbox.tools.values()
      result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.schema} for t in tools]}
    elif method == "tools/call":
      if not isinstance(params, dict) or params.get("name") not in self.toolbox.tools:
        return self.error(message["id"], INVALID_PARAMS, "unknown tool")
      text, is_error = self.toolbox.call(params["name"], params.get("arguments") or {})
      # a tool that failed is a normal result with isError set, so the model sees it. A JSON-RPC error would only reach the client
      result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    else:
      return self.error(message["id"], METHOD_NOT_FOUND, f"no method {method}")
    return json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result})

  @staticmethod
  def error(message_id, code, text):
    return json.dumps({"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": text}})


def main():
  if len(sys.argv) < 2:
    raise SystemExit("usage: mcp_server.py notes.txt ... (the texts its search tool covers)")
  paragraphs = [p.strip() for path in sys.argv[1:] for p in Path(path).read_text().split("\n\n") if p.strip()]
  server = Server(Toolbox(default_tools(paragraphs)))
  for line in sys.stdin:
    if line.strip():
      answer = server.handle(line)
      if answer:
        print(answer, flush=True)  # nothing else may print to stdout: the client would read it as a message


if __name__ == "__main__":
  main()
