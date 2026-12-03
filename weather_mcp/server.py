
"""Open-Meteo Weather MCP Server for DataAgent."""

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP


# --------------------------------------------------
# 1. Server Configuration
# --------------------------------------------------

# Detect Databricks Apps environment.
IS_DATABRICKS_APP = bool(os.getenv("DATABRICKS_APP_PORT"))

# Databricks Apps requires 0.0.0.0.
# Local development uses 127.0.0.1.
SERVER_HOST = (
    "0.0.0.0"
    if IS_DATABRICKS_APP
    else "127.0.0.1"
)

# Use the assigned Databricks port or local port 8001.
SERVER_PORT = int(
    os.getenv("DATABRICKS_APP_PORT", "8001")
)


# --------------------------------------------------
# 2. Initialize MCP Server
# --------------------------------------------------

mcp = FastMCP(
    name="dataagent-weather",
    host=SERVER_HOST,
    port=SERVER_PORT,
    streamable_http_path="/mcp",
)


# --------------------------------------------------
# 3. Open-Meteo API Configuration
# --------------------------------------------------

GEOCODING_URL = (
    "https://geocoding-api.open-meteo.com/v1/search"
)

FORECAST_URL = (
    "https://api.open-meteo.com/v1/forecast"
)

REQUEST_TIMEOUT = 15.0


# --------------------------------------------------
# 4. Weather Tool
# --------------------------------------------------

@mcp.tool()
async def get_current_weather(city: str) -> dict[str, Any]:
    """
    Get current weather conditions for a city.

    Args:
        city: City name, for example Delhi, London, or Singapore.

    Returns:
        Current temperature, feels-like temperature, humidity,
        wind speed, precipitation, weather code and location.
    """

    city = city.strip()

    if not city or len(city) > 100:
        return {
            "success": False,
            "error": "City must contain between 1 and 100 characters.",
        }

    try:
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT,
            follow_redirects=True,
        ) as client:

            # Step 1: Geocoding - city name to coordinates.
            geo_response = await client.get(
                GEOCODING_URL,
                params={
                    "name": city,
                    "count": 1,
                    "language": "en",
                    "format": "json",
                },
            )

            geo_response.raise_for_status()

            geo_data = geo_response.json()
            locations = geo_data.get("results") or []

            if not locations:
                return {
                    "success": False,
                    "error": f"No location found for city: {city}",
                }

            location = locations[0]

            # Step 2: Fetch current weather.
            weather_response = await client.get(
                FORECAST_URL,
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "current": (
                        "temperature_2m,"
                        "relative_humidity_2m,"
                        "apparent_temperature,"
                        "is_day,"
                        "precipitation,"
                        "weather_code,"
                        "wind_speed_10m"
                    ),
                    "timezone": "auto",
                },
            )

            weather_response.raise_for_status()

            weather_data = weather_response.json()
            current = weather_data.get("current")

            if not current:
                return {
                    "success": False,
                    "error": "Current weather data is unavailable.",
                }

            # Step 3: Return structured weather data.
            return {
                "success": True,

                "location": {
                    "city": location.get("name"),
                    "region": location.get("admin1"),
                    "country": location.get("country"),
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "timezone": weather_data.get("timezone"),
                },

                "current_weather": {
                    "time": current.get("time"),
                    "temperature_celsius": current.get(
                        "temperature_2m"
                    ),
                    "feels_like_celsius": current.get(
                        "apparent_temperature"
                    ),
                    "humidity_percent": current.get(
                        "relative_humidity_2m"
                    ),
                    "wind_speed_kmh": current.get(
                        "wind_speed_10m"
                    ),
                    "precipitation_mm": current.get(
                        "precipitation"
                    ),
                    "weather_code": current.get(
                        "weather_code"
                    ),
                    "is_day": current.get("is_day"),
                },

                "units": weather_data.get(
                    "current_units", {}
                ),

                "source": "Open-Meteo",
            }

    except httpx.TimeoutException:
        return {
            "success": False,
            "error": "Weather service timed out. Please try again.",
        }

    except httpx.HTTPStatusError as exc:
        return {
            "success": False,
            "error": (
                f"Weather service returned HTTP "
                f"{exc.response.status_code}."
            ),
        }

    except httpx.RequestError:
        return {
            "success": False,
            "error": "Unable to connect to the weather service.",
        }

    except (KeyError, ValueError, TypeError):
        return {
            "success": False,
            "error": "Weather service returned an unexpected response.",
        }


# --------------------------------------------------
# 5. Start MCP Server
# --------------------------------------------------

if __name__ == "__main__":

    print(
        f"Starting DataAgent Weather MCP Server "
        f"on {SERVER_HOST}:{SERVER_PORT}"
    )

    print(
        f"MCP Endpoint: http://{SERVER_HOST}:{SERVER_PORT}/mcp"
    )

    mcp.run(transport="streamable-http")
