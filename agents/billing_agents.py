# agents/billing_agents.py
import os
import warnings
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase

warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv()

# -------------------------------------------------
# ✅ Define a simple standalone tool
# -------------------------------------------------

db = SQLDatabase.from_uri("sqlite:///data/telecom.db")


@tool("Run an SQL query on the telecom billing database")
def run_sql_query(sql_text: str) -> str:
    """Execute an SQL query safely on the billing database."""
    try:
        result = db.run(sql_text)
        return str(result)
    except Exception as e:
        return f"SQL Error: {e}"


# -------------------------------------------------
# ✅ Create the Billing Crew
# -------------------------------------------------
def create_billing_crew():
    """Create and return a CrewAI crew for handling billing queries."""

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.1,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )

    billing_specialist = Agent(
        role="Telecom Billing Analyst",
        goal="Analyze customer bills and explain why their charges changed.",
        backstory="Experienced telecom billing analyst skilled in interpreting customer bills.",
        tools=[run_sql_query],  # ✅ standalone callable
        llm=llm,
        verbose=True,
    )

    service_advisor = Agent(
        role="Telecom Service Advisor",
        goal="Recommend better plans and identify cost-saving opportunities.",
        backstory="Helps customers optimize their telecom plans.",
        tools=[run_sql_query],
        llm=llm,
        verbose=True,
    )

    task1 = Task(
    description=(
        "Analyze {customer_id}'s recent bills using SQL queries. "
        "The billing data can be derived from the 'customers', 'customer_usage', and 'service_plans' tables. "
        "Identify usage patterns, plan costs, and possible reasons for bill increase."
    ),
    agent=billing_specialist,
    expected_output="Billing analysis summary."
)


    task2 = Task(
    description=(
        "Review {customer_id}'s plan and usage details. "
        "Use the 'service_plans' and 'customer_usage' tables to find better plans and cost-saving opportunities."
    ),
    agent=service_advisor,
    expected_output="Plan recommendations and cost analysis."
)


    task3 = Task(
        description="Combine both analyses into a single structured final summary.",
        agent=service_advisor,
        expected_output="Final detailed billing and recommendation summary."
    )

    crew = Crew(
        agents=[billing_specialist, service_advisor],
        tasks=[task1, task2, task3],
        process=Process.sequential,
        verbose=True,
    )

    return crew


# -------------------------------------------------
# ✅ Entry point
# -------------------------------------------------
def process_billing_query(customer_id: str, query: str):
    """Run CrewAI billing agents to process billing-related questions."""
    try:
        crew = create_billing_crew()
        result = crew.kickoff(inputs={"customer_id": customer_id, "query": query})
        return f"""
==============================
📄 Telecom Billing Summary
==============================
{result}
"""
    except Exception as e:
        return f"Billing engine error: {e}"


if __name__ == "__main__":
    print(process_billing_query("CUST001", "Why did my bill increase this month?"))
