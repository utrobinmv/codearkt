from dotenv import load_dotenv

import os
from codearkt.server import run_server
from codearkt.codeact import CodeActAgent
from codearkt.llm import LLM
from phoenix.otel import register
from codearkt.otel import CodeActInstrumentor


load_dotenv()

PHOENIX_URL = os.getenv("PHOENIX_URL", "http://localhost:6006")
PHOENIX_PROJECT_NAME = os.getenv("PHOENIX_PROJECT_NAME", "codearkt")

ACADEMIA_MCP_URL = os.getenv("ACADEMIA_MCP_URL", "http://0.0.0.0:5056/mcp")
MCP_CONFIG = {
    "mcpServers": {"academia": {"url": ACADEMIA_MCP_URL, "transport": "streamable-http"}}
}


def get_simple_agent() -> CodeActAgent:
    return CodeActAgent(
        name="manager",
        description="A simple agent",
        llm=LLM(model_name="deepseek/deepseek-chat-v3-0324"),
        tool_names=["arxiv_download", "arxiv_search"],
    )


def main() -> None:
    register(
        project_name=PHOENIX_PROJECT_NAME,
        endpoint=f"{PHOENIX_URL}/v1/traces",
        auto_instrument=True,
    )
    CodeActInstrumentor().instrument()
    agent = get_simple_agent()
    run_server(agent, MCP_CONFIG)


if __name__ == "__main__":
    main()
