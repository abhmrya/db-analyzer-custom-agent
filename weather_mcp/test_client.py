
"""Test client for the DataAgent Weather MCP server."""

import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def main():
    server_url = "http://127.0.0.1:8001/mcp"

    async with streamablehttp_client(server_url) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(read_stream, write_stream) as session:

            # Initialize the MCP connection.
            await session.initialize()
            print("\nMCP connection established.")

            # Discover available tools.
            tools = await session.list_tools()

            print("\nAvailable MCP tools:")
            for item in tools.tools:
                print(f"- {item.name}: {item.description}")

            # Execute the weather tool.
            print("\nFetching weather for Delhi...")

            result = await session.call_tool(
                "get_current_weather",
                arguments={"city": "Delhi"},
            )

            print("\nWeather tool response:")
            for content in result.content:
                if hasattr(content, "text"):
                    print(content.text)

            if result.isError:
                print("\nThe MCP tool returned an error.")


if __name__ == "__main__":
    asyncio.run(main())
