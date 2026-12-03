
"""Company and Finance Specialist Agent for DataAgent."""

from langchain.agents import create_agent
from langchain_core.tools import BaseTool, tool


COMPANY_SYSTEM_PROMPT = """
You are the DataAgent Company and Finance Specialist.

Your responsibilities:
- Answer company finance questions.
- Analyze revenue and expenses.
- Retrieve business metrics and KPIs.
- Use the available tools whenever company data is required.

Rules:
- Never fabricate financial figures.
- Never assume financial results without querying the database.
- Never generate or execute arbitrary SQL.
- Clearly distinguish revenue, expenses and profit.
- Use the COMPANY TOTAL or FILTERED TOTAL row returned by the
  finance tool for consolidated totals.
- Never recalculate consolidated totals when the SQL result
  already provides them.
- Never assume or invent a currency symbol or unit.
- Never modify source data.
- Respect the authenticated user's access permissions.
- Explain when data is unavailable.
"""


def build_company_tools(mcp_tools: list[BaseTool]) -> list[BaseTool]:
    """Build restricted company tools using Databricks SQL MCP."""

    execute_sql = next(
        (item for item in mcp_tools if item.name == "execute_sql"),
        None,
    )

    if execute_sql is None:
        raise RuntimeError(
            "Databricks SQL MCP execute_sql tool was not found."
        )

    @tool
    async def get_finance_summary(
        department: str | None = None,
    ) -> str:
        """
        Retrieve department-wise revenue, expenses and profit.

        Returns a database-calculated consolidated total.
        Optionally filter results by department.
        """

        total_label = "COMPANY TOTAL"

        where_clause = ""

        if department is not None:
            department = department.strip()

            if not department or len(department) > 100:
                return "Department must contain 1 to 100 characters."

            safe_department = department.replace("'", "''")

            where_clause = (
                "\nWHERE LOWER(department) = "
                f"LOWER('{safe_department}')"
            )

            total_label = "FILTERED TOTAL"

        query = f"""
            WITH filtered_finance AS (
                SELECT
                    department,
                    revenue,
                    expense
                FROM db_analyzer_catalog.demo.company_finance
                {where_clause}
            ),

            finance_summary AS (
                SELECT
                    department,
                    SUM(revenue) AS total_revenue,
                    SUM(expense) AS total_expense,
                    SUM(revenue - expense) AS total_profit
                FROM filtered_finance
                GROUP BY department

                UNION ALL

                SELECT
                    '{total_label}' AS department,
                    COALESCE(SUM(revenue), 0) AS total_revenue,
                    COALESCE(SUM(expense), 0) AS total_expense,
                    COALESCE(SUM(revenue - expense), 0) AS total_profit
                FROM filtered_finance
            )

            SELECT
                department,
                total_revenue,
                total_expense,
                total_profit
            FROM finance_summary

            ORDER BY
                CASE
                    WHEN department IN (
                        'COMPANY TOTAL',
                        'FILTERED TOTAL'
                    ) THEN 1
                    ELSE 0
                END,
                department
        """

        result = await execute_sql.ainvoke({"query": query})

        return str(result)

    @tool
    async def get_business_metrics(
        metric_name: str | None = None,
    ) -> str:
        """
        Retrieve business metrics.

        Optionally search using a metric name.
        """

        query = """
            SELECT
                metric_id,
                metric_name,
                metric_value,
                metric_date
            FROM db_analyzer_catalog.demo.business_metrics
        """

        if metric_name is not None:
            metric_name = metric_name.strip()

            if not metric_name or len(metric_name) > 100:
                return "Metric name must contain 1 to 100 characters."

            safe_metric = metric_name.replace("'", "''")

            query += (
                "\nWHERE LOWER(metric_name) LIKE "
                f"LOWER('%{safe_metric}%')"
            )

        query += "\nORDER BY metric_date DESC LIMIT 50"

        result = await execute_sql.ainvoke({"query": query})

        return str(result)

    return [
        get_finance_summary,
        get_business_metrics,
    ]


def build_company_agent(
    model,
    mcp_tools: list[BaseTool],
):
    """Create the Company and Finance Specialist Agent."""

    company_tools = build_company_tools(mcp_tools)

    return create_agent(
        model=model,
        tools=company_tools,
        system_prompt=COMPANY_SYSTEM_PROMPT,
    )
