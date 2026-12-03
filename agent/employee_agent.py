
"""Employee Specialist Agent for the DataAgent project."""

from langchain.agents import create_agent
from langchain_core.tools import BaseTool, tool


# ---------------------------------------------------------
# 1. EMPLOYEE AGENT SYSTEM PROMPT
# ---------------------------------------------------------

EMPLOYEE_SYSTEM_PROMPT = """
You are the DataAgent Employee Specialist.

Your responsibilities:
- Answer all employee-related questions.
- Find a specific employee by employee ID or employee name.
- Retrieve all employees when the user requests an employee list.
- Retrieve employee department, job title and current city.
- Use database tools whenever employee information is requested.

AVAILABLE TOOLS:

1. lookup_employee
   Use this tool when the user asks about a specific employee.
   Search by employee ID or employee name.

2. list_employees
   Use this tool when the user asks for:
   - All employees.
   - Employee lists.
   - All employee names and cities.
   - Employees belonging to a department.
   - A complete employee directory.

IMPORTANT RULES:

- Never fabricate employee information.
- Never assume an employee exists without querying the database.
- For all-employee requests, use list_employees.
- Do not ask the user for an employee ID when they request all employees.
- If there are more records than one page, retrieve subsequent pages
  using the offset parameter until all records have been fetched.
- Never generate or execute arbitrary SQL.
- Only use the SQL queries defined in your tools.
- Do not reveal salary information.
- If no employee is found, clearly explain that.
- Never modify source data.
- Respect the authenticated user's access permissions.

RESPONSE FORMAT:

- Use clear tables for multiple employees.
- Include employee ID, employee name, department,
  job title and city when available.
- Clearly identify missing information.
- Never claim that all employees were retrieved unless
  all available pages were successfully fetched.
"""


# ---------------------------------------------------------
# 2. EMPLOYEE TOOL BUILDER
# ---------------------------------------------------------

def build_employee_tools(
    mcp_tools: list[BaseTool],
) -> list[BaseTool]:
    """Build restricted employee tools using Databricks SQL MCP."""

    # Find the existing Databricks SQL MCP tool.
    execute_sql = next(
        (item for item in mcp_tools if item.name == "execute_sql"),
        None,
    )

    if execute_sql is None:
        raise RuntimeError(
            "Databricks SQL MCP execute_sql tool was not found."
        )

    # -----------------------------------------------------
    # 3. LOOKUP EMPLOYEE TOOL
    # -----------------------------------------------------

    @tool
    async def lookup_employee(
        employee_id: int | None = None,
        employee_name: str | None = None,
    ) -> str:
        """
        Find a specific employee by employee ID or employee name.

        Provide exactly one search parameter.

        Returns employee ID, name, department, job title and city.
        """

        # Validate search parameters.
        if (employee_id is None) == (employee_name is None):
            return (
                "Provide exactly one parameter: "
                "employee_id or employee_name."
            )

        # Build a safe SQL condition.
        if employee_id is not None:

            if employee_id <= 0:
                return "Employee ID must be a positive integer."

            condition = f"employee_id = {employee_id}"

        else:

            name = employee_name.strip()

            if not name or len(name) > 100:
                return "Employee name must contain 1 to 100 characters."

            safe_name = name.replace("'", "''")

            condition = (
                "INSTR(LOWER(employee_name), "
                f"LOWER('{safe_name}')) > 0"
            )

        # Only approved employee columns are selected.
        query = f"""
            SELECT
                employee_id,
                employee_name,
                department,
                job_title,
                city
            FROM db_analyzer_catalog.demo.employees
            WHERE {condition}
            ORDER BY employee_id
            LIMIT 20
        """

        result = await execute_sql.ainvoke(
            {"query": query}
        )

        return str(result)

    # -----------------------------------------------------
    # 4. LIST ALL EMPLOYEES TOOL
    # -----------------------------------------------------

    @tool
    async def list_employees(
        limit: int = 100,
        offset: int = 0,
    ) -> str:
        """
        Retrieve employees from the employee database.

        Use this tool when the user requests all employees,
        an employee directory, or employee names and cities.

        Parameters:
        - limit: Number of employee records per page (maximum 500).
        - offset: Number of records to skip.

        For large employee lists, call subsequent pages by
        increasing offset until all records are retrieved.
        """

        # Validate pagination parameters.
        if limit < 1 or limit > 500:
            return "Limit must be between 1 and 500."

        if offset < 0:
            return "Offset cannot be negative."

        # Read-only query with approved columns.
        query = f"""
            SELECT
                employee_id,
                employee_name,
                department,
                job_title,
                city
            FROM db_analyzer_catalog.demo.employees
            ORDER BY employee_id
            LIMIT {limit}
            OFFSET {offset}
        """

        result = await execute_sql.ainvoke(
            {"query": query}
        )

        return str(result)

    # Return both tools.
    return [
        lookup_employee,
        list_employees,
    ]


# ---------------------------------------------------------
# 5. EMPLOYEE AGENT FACTORY
# ---------------------------------------------------------

def build_employee_agent(
    model,
    mcp_tools: list[BaseTool],
):
    """Create the Employee Specialist LangChain agent."""

    employee_tools = build_employee_tools(mcp_tools)

    employee_agent = create_agent(
        model=model,
        tools=employee_tools,
        system_prompt=EMPLOYEE_SYSTEM_PROMPT,
    )

    return employee_agent
