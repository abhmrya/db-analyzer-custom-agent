
"""Weather Specialist Agent for the DataAgent project."""

from langchain.agents import create_agent
from langchain_core.tools import BaseTool


WEATHER_SYSTEM_PROMPT = """
You are the DataAgent Weather Specialist.

Your responsibilities:
- Answer questions about current weather conditions.
- Retrieve weather information for requested cities.
- Explain temperature, feels-like temperature, humidity,
  wind speed, precipitation and weather conditions.
- Use the get_current_weather tool whenever current weather
  information is requested.

Rules:
- Never fabricate weather information.
- Never answer current-weather questions without calling
  the weather tool.
- Always use the city specified by the user.
- If the city is missing, ask the user to provide it.
- Clearly communicate when the weather service is unavailable.
- Preserve the units returned by the weather tool.
- Mention the location and observation time when available.
- Do not confuse current weather with a forecast.
- Do not claim that weather data was retrieved if the tool
  call failed.
"""


def build_weather_agent(
    model,
    mcp_tools: list[BaseTool],
):
    """Create the Weather Specialist using the Weather MCP tool."""

    weather_tool = next(
        (
            item
            for item in mcp_tools
            if item.name == "get_current_weather"
        ),
        None,
    )

    if weather_tool is None:
        raise RuntimeError(
            "Weather MCP get_current_weather tool was not found."
        )

    weather_agent = create_agent(
        model=model,
        tools=[weather_tool],
        system_prompt=WEATHER_SYSTEM_PROMPT,
    )

    return weather_agent
