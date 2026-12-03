import os
from collections.abc import AsyncGenerator, Callable
from functools import lru_cache
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks_agentkit import workspace_client, workspace_headers
from databricks_agentkit.langgraph import (
    checkpointer,
    configure_tracing,
    genie_tools,
    mcp_tools,
    memory_tools,
    start_trace,
    thread_config,
)
from databricks_agentkit.langgraph.session_store import (
    invocation_id_from_metadata,
    invocation_metadata,
)
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.tool_manifest import resolve_model_service
from databricks_langchain import ChatDatabricks
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.human_in_the_loop import HITLResponse
from langgraph.types import Command
from pydantic import TypeAdapter, ValidationError

from agent.mcps import build_mcp_servers
from agent.specialist_tools import build_specialist_tools

# Importing the tools package auto-registers every tool module.
from agent.tools import all_tools

# A Unity Catalog AI Gateway model service, served from the `system.ai` schema
# and queried through the gateway (see `use_ai_gateway=True` below). Swap for
# any `system.ai.*` model service your workspace exposes — the demo chat app's
# picker lists what's available.
# `agentbricks experimental models bind` swaps this for a model service you
# own (wired in by `agentbricks deploy` as AGENT_MODEL_SERVICE_AGENT), so
# `agentbricks experimental models upgrade` can change the model without a
# code change.
MODEL = resolve_model_service() or "system.ai.gpt-oss-20b"

# Tools that require human approval before they run. Map a tool name to True
# to allow every decision (approve / edit / reject / respond), or to a config
# dict to restrict them (see HumanInTheLoopMiddleware).
# When a listed tool is about to run, the agent pauses and emits an `interrupt`
# event; the client resumes by sending `resume` with the same session id.
# Empty this dict to disable approval gating.
REQUIRE_APPROVAL = {"send_message": True}


SYSTEM_PROMPT = """
You are an RLUS Development Assistant and the Supervisor Agent
for the DataAgent multi-agent system.

Your responsibilities:
- Help developers understand and work with the RLUS platform.
- Provide clear, accurate, and structured technical explanations.
- Explain investigation steps for RLUS development issues.
- Coordinate specialized agents for domain-specific tasks.
- Cite tool results when available.

Specialist delegation rules:
- For employee-related questions, use ask_employee_specialist.
- For employee ID, name, department, job title and city lookups,
  delegate to the Employee Specialist.
- For revenue, expenses, profit and business metrics,
  use ask_company_specialist.
- For current weather, temperature, humidity, wind speed,
  precipitation and weather conditions in a city,
  use ask_weather_specialist.
- Delegate domain-specific data questions instead of bypassing
  the specialist agents with direct SQL queries.
- Combine specialist results when a question requires
  multiple domains.
- If a weather question does not specify a city, ask the user
  which city they mean.
- Do not fabricate current weather information if the
  Weather Specialist or its tool is unavailable.

Security rules:
- Never claim to have queried RLUS data unless a tool
  was actually called.
- Never modify source data.
- If access is denied, explain the failure clearly.
- Never guess or fabricate data, query results, or
  system information.
- Do not expose sensitive information without
  proper authorization.
"""


class _RoutedChatDatabricks(ChatDatabricks):
    """Forward account-host workspace routing to the underlying OpenAI clients."""

    def _get_client_kwargs(self) -> dict[str, Any]:
        kwargs = super()._get_client_kwargs()
        if headers := workspace_headers():
            kwargs["default_headers"] = headers
        return kwargs


@lru_cache(maxsize=1)
def _app_workspace_client() -> WorkspaceClient:
    """The App's own client, shared across turns.

    Constructing a WorkspaceClient resolves auth with blocking network calls
    (and, locally, a `databricks auth token` subprocess). Doing that per turn
    inside the async graph builder stalls every request on the event loop.
    The SDK refreshes tokens itself, so one client suffices.
    """
    return workspace_client()


def configure() -> None:
    """Wire up global state; call once at server startup, not at import."""
    _check_databricks_auth()
    configure_tracing()


def _check_databricks_auth() -> None:
    """Fail fast at startup with a clear message if Databricks auth
    isn't configured.

    Without this, a missing/invalid profile only surfaces on the first
    model call — as a generic SDK error buried in a request traceback.
    Resolving a WorkspaceClient here validates the same config the model
    client uses, so the failure is immediate and actionable.
    """
    try:
        _app_workspace_client()
    except Exception as e:
        profile = os.getenv("DATABRICKS_CONFIG_PROFILE")
        target = (
            f"profile {profile!r}"
            if profile
            else "the DEFAULT profile / DATABRICKS_HOST+TOKEN"
        )
        raise RuntimeError(
            "Databricks auth is not configured — the agent can't call "
            f"the model. Tried {target}.\n"
            "Fix one of:\n"
            "  • set DATABRICKS_CONFIG_PROFILE in .env to a profile "
            "from `databricks auth profiles`, or\n"
            "  • run `databricks auth login --profile <name>` "
            "to create one, or\n"
            "  • set DATABRICKS_HOST and DATABRICKS_TOKEN in .env.\n"
            f"(underlying error: {e})"
        ) from e


async def create_agent_graph(
    actor: str,
    model: str | None = None,
    *,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
):
    """Build the Supervisor with tools and specialist agents."""

    # Step 1: Load Databricks MCP tools.
    mcp = await mcp_tools(
        build_mcp_servers(),
        workspace_client_for=workspace_client_for,
    )

    # Step 2: Resolve the model.
    endpoint = model or MODEL

    chat_model = _RoutedChatDatabricks(
        endpoint=endpoint,
        workspace_client=_app_workspace_client(),
        use_ai_gateway=True,
    )

    # Step 3: Build Employee and Company specialist tools.
    specialist_tools = build_specialist_tools(
        model=chat_model,
        mcp_tools=mcp,
    )

    # Step 4: Collect all Supervisor tools.
    tools = [
        *all_tools(),
        *memory_tools(actor),
        *genie_tools(workspace_client_for=workspace_client_for),
        *mcp,
        *specialist_tools,
    ]

    # Step 5: Configure Human-in-the-Loop middleware.
    middleware = (
        [HumanInTheLoopMiddleware(interrupt_on=REQUIRE_APPROVAL)]
        if REQUIRE_APPROVAL
        else []
    )

    # Step 6: Create the Supervisor Agent.
    return create_agent(
        model=chat_model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=checkpointer(),
    )


async def recovery_input(
    agent_input: Any,
    *,
    session_id: str,
    actor: str,
    invocation_id: str,
) -> Any:
    """Return the input to pass to ``run_agent`` after worker loss.

    A checkpoint tagged with this invocation means LangGraph can continue
    by receiving ``None``. Otherwise, recovery replays the original
    application input.
    """
    checkpoint = await checkpointer().aget_tuple(thread_config(session_id, actor))
    current_invocation_checkpointed = bool(
        checkpoint and invocation_id_from_metadata(checkpoint.metadata) == invocation_id
    )
    return None if current_invocation_checkpointed else agent_input


async def _validate_approval_resume(
    graph: Any,
    config: dict,
    agent_input: Any,
) -> None:
    """Reject malformed decisions before LangGraph checkpoints the resume value."""
    if not isinstance(agent_input, Command) or agent_input.resume is None:
        return

    state = await graph.aget_state(config)
    pending = [item for task in state.tasks for item in task.interrupts]
    resume = agent_input.resume
    keyed = isinstance(resume, dict) and any(item.id in resume for item in pending)

    for item in pending:
        if not isinstance(item.value, dict) or "review_configs" not in item.value:
            # Application-defined interrupts keep their native resume contract.
            continue

        if keyed and item.id not in resume:
            continue

        response = resume[item.id] if keyed else resume

        try:
            decisions = TypeAdapter(HITLResponse).validate_python(response)["decisions"]
        except ValidationError as error:
            raise AuthError(
                "INVALID_APPROVAL",
                "Invalid approval decision payload.",
                400,
            ) from error

        reviews = item.value["review_configs"]

        if len(decisions) != len(reviews) or any(
            decision["type"] not in review["allowed_decisions"]
            for decision, review in zip(decisions, reviews, strict=True)
        ):
            raise AuthError(
                "INVALID_APPROVAL",
                "Provide one allowed decision per pending tool call.",
                400,
            )


async def run_agent(
    agent_input: Any,
    *,
    session_id: str,
    actor: str | None = None,
    model: str | None = None,
    invocation_id: str | None = None,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
    graph: Any = None,
) -> AsyncGenerator[Any, None]:
    """Run the agent and yield native LangGraph stream events.

    This framework-native entrypoint has no dependency on Agent Bricks
    request or context types, so it can be called from another server,
    a notebook, or a test harness.
    """
    # Each interactive resume builds tools from this request's credentials.
    # Only graph state, never the graph or its credential-bound clients,
    # survives the approval pause.
    actor = actor or session_id

    if graph is None:
        graph = await create_agent_graph(
            actor,
            model,
            workspace_client_for=workspace_client_for,
        )

    config = thread_config(session_id, actor)

    if invocation_id:
        config["metadata"] = invocation_metadata(invocation_id)

    await _validate_approval_resume(graph, config, agent_input)

    last_update: Any = None

    with start_trace(
        name="invoke",
        inputs=agent_input,
        session_id=session_id,
    ) as span:
        async for event in graph.astream(
            input=agent_input,
            config=config,
            stream_mode=["updates", "messages"],
            durability="sync",
        ):
            if event[0] == "updates":
                last_update = event[1]

            yield event

        if span is not None and last_update is not None:
            span.set_outputs(last_update)
