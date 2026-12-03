import os
from collections.abc import AsyncGenerator, Callable
from functools import lru_cache
from time import perf_counter
from typing import Any

from databricks_langchain import DatabricksMultiServerMCPClient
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
from agent.tools import all_tools

MODEL = resolve_model_service() or "system.ai.gpt-oss-20b"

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

Response rules:
- Give clear, concise, and well-structured answers.
- Answer the user's actual question before adding explanations.
- Use headings and bullet points when they improve readability.
- Do not generate execution time, token usage, tool counts,
  agent execution details, or performance metrics yourself.
- These metrics are collected by the runtime and displayed
  separately below the assistant response.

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
    """The App's own client, shared across turns."""
    return workspace_client()


def configure() -> None:
    """Wire up global state; call once at server startup, not at import."""
    _check_databricks_auth()
    configure_tracing()


def _check_databricks_auth() -> None:
    """Validate Databricks authentication at startup."""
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
    

 
    mcp = await mcp_tools(
        build_mcp_servers(),
        workspace_client_for=workspace_client_for,
    )

    print(
        "[DEBUG] MCP tools discovered:",
        [item.name for item in mcp],
        flush=True,
    )

    endpoint = model or MODEL

    chat_model = _RoutedChatDatabricks(
        endpoint=endpoint,
        workspace_client=_app_workspace_client(),
        use_ai_gateway=True,
    )

    specialist_tools = build_specialist_tools(
        model=chat_model,
        mcp_tools=mcp,
    )

    tools = [
        *all_tools(),
        *memory_tools(actor),
        *genie_tools(workspace_client_for=workspace_client_for),
        *mcp,
        *specialist_tools,
    ]

    middleware = (
        [HumanInTheLoopMiddleware(interrupt_on=REQUIRE_APPROVAL)]
        if REQUIRE_APPROVAL
        else []
    )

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
    """Return the input to pass to run_agent after worker loss."""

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
    """Run the agent and yield native LangGraph events plus execution metrics."""

    execution_start = perf_counter()

    update_events = 0
    message_events = 0
    last_update: Any = None
    execution_status = "completed"

    try:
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
                mode, payload = event

                if mode == "updates":
                    update_events += 1
                    last_update = payload

                    if isinstance(payload, dict) and payload.get("__interrupt__"):
                        execution_status = "interrupted"

                elif mode == "messages":
                    message_events += 1

                yield event

            execution_metrics = {
                "total_execution_seconds": round(perf_counter() - execution_start, 3),
                "update_events": update_events,
                "message_events": message_events,
                "status": execution_status,
            }

            if span is not None:
                span.set_outputs(
                    {
                        "result": last_update,
                        "execution_metrics": execution_metrics,
                    }
                )

    except Exception:
        execution_metrics = {
            "total_execution_seconds": round(perf_counter() - execution_start, 3),
            "update_events": update_events,
            "message_events": message_events,
            "status": "failed",
        }

        yield ("execution_metrics", execution_metrics)
        raise

    else:
        yield ("execution_metrics", execution_metrics)
