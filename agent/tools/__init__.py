"""Agent tools package.

Every module here is auto-imported, and every LangChain ``BaseTool`` it defines
(via the ``@tool`` decorator) is collected by ``all_tools()``.

Drop a new ``*.py`` file into this folder with a ``@tool``-decorated function,
and it will be picked up automatically. No additional wiring is required.

``create_agent_graph`` uses ``all_tools()`` to collect the tools.
"""

import importlib
import inspect
import pkgutil

from langchain_core.tools import BaseTool


def all_tools() -> list[BaseTool]:
    """Return every BaseTool defined across this package's modules."""
    tools: list[BaseTool] = []

    for module in pkgutil.iter_modules(__path__):
        mod = importlib.import_module(f"{__name__}.{module.name}")

        for _, obj in inspect.getmembers(mod, lambda item: isinstance(item, BaseTool)):
            # Collect a tool only once, even if multiple modules import it.
            if obj not in tools:
                tools.append(obj)

    return tools
