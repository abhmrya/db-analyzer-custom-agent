"""A side-effecting sample tool, gated by human approval.

Unlike ``get_current_time`` (a harmless read), this tool represents an action
with real consequences: sending a message.

``agent/agent.py`` lists it in ``REQUIRE_APPROVAL``, so the agent pauses and
asks a human to approve, edit, or reject the call before execution.

Replace the function body with a real delivery implementation when needed.
The approval gate demonstrates the human-approval workflow.
"""

from langchain_core.tools import tool


@tool
def send_message(recipient: str, body: str) -> str:
    """Send a message to a recipient.

    Use this tool when the user asks to notify or message someone.
    """
    # A real implementation would call an email, Slack, or SMS API here.
    # The purpose of this template is to demonstrate the approval gate
    # configured through REQUIRE_APPROVAL in agent/agent.py.
    return f"Message sent to {recipient}: {body}"
