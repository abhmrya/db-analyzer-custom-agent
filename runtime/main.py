"""Run the LangGraph agent with the optional Agent Bricks chat app."""

import os
from pathlib import Path

import uvicorn
from databricks_agentkit import DurableAgentServer
from dotenv import load_dotenv

from agent.agent import configure
from runtime.adapter import invoke, recover
from runtime.ui import install_ui

# Injected DATABRICKS_* variables take priority over values in the .env file.
# These may be provided by `agentbricks dev -p` or the deployment platform.
load_dotenv(
    dotenv_path=Path(__file__).parent.parent / ".env",
    override=False,
)

configure()

app = DurableAgentServer()
app.invoke(invoke)
app.recover(recover)
install_ui(app)


def main() -> None:
    """Start the Agent Bricks application server."""
    uvicorn.run(
        "runtime.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )
