
"""Supervisor-facing tools for DataAgent specialist agents."""

from langchain_core.tools import BaseTool, tool

from agent.company_agent import build_company_agent
from agent.employee_agent import build_employee_agent
from agent.weather_agent import build_weather_agent


def _extract_agent_answer(result: dict) -> str:
    """Extract the final AI response from a specialist agent result."""

    messages = result.get("messages", [])

    for message in reversed(messages):
        if (
            getattr(message, "type", None) == "ai"
            and not getattr(message, "tool_calls", None)
        ):
            content = message.content

            if isinstance(content, str):
                return content

            return str(content)

    return "The specialist completed without returning a final answer."


def build_specialist_tools(
    model,
    mcp_tools: list[BaseTool],
) -> list[BaseTool]:
    """Build tools that allow the Supervisor to delegate specialist work."""

    # Build the three specialist agents.
    employee_agent = build_employee_agent(
        model=model,
        mcp_tools=mcp_tools,
    )

    company_agent = build_company_agent(
        model=model,
        mcp_tools=mcp_tools,
    )

    weather_agent = build_weather_agent(
        model=model,
        mcp_tools=mcp_tools,
    )

    @tool
    async def ask_employee_specialist(question: str) -> str:
        """
        Delegate employee-related questions to the Employee Specialist.

        Use for employee lookup, employee ID, name, department,
        job title and city questions.
        """

        question = question.strip()

        if not question:
            return "Please provide an employee-related question."

        result = await employee_agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            }
        )

        return _extract_agent_answer(result)

    @tool
    async def ask_company_specialist(question: str) -> str:
        """
        Delegate company and finance questions to the Company Specialist.

        Use for revenue, expenses, profit, departments and
        business metrics questions.
        """

        question = question.strip()

        if not question:
            return "Please provide a company or finance question."

        result = await company_agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            }
        )

        return _extract_agent_answer(result)

    @tool
    async def ask_weather_specialist(question: str) -> str:
        """
        Delegate current-weather questions to the Weather Specialist.

        Use for current temperature, feels-like temperature,
        humidity, wind speed, precipitation and weather conditions
        in a city.
        """

        question = question.strip()

        if not question:
            return "Please provide a city and a weather-related question."

        result = await weather_agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            }
        )

        return _extract_agent_answer(result)

    return [
        ask_employee_specialist,
        ask_company_specialist,
        ask_weather_specialist,
    ]
