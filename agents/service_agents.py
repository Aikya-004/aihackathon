"""
Service Recommendation Agent (LangChain 1.x - ReAct Framework)
---------------------------------------------------------------
Provides telecom plan recommendations using LangChain's ReAct reasoning agent
with SQL database integration.
Compatible with LangChain 1.1.0+ modular structure.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_core.prompts import PromptTemplate

# ---------------------------------------------------------------------
# ✅ Environment Setup
# ---------------------------------------------------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("❌ Missing OpenAI API key in environment variables.")

# ---------------------------------------------------------------------
# ✅ Database Setup
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "telecom.db")

if not os.path.exists(DB_PATH):
    raise FileNotFoundError(f"❌ Database not found at: {DB_PATH}")

DB_URI = f"sqlite:///{DB_PATH}"
database = SQLDatabase.from_uri(DB_URI)
sql_tool = QuerySQLDatabaseTool(db=database)

# ---------------------------------------------------------------------
# ✅ LLM Configuration
# ---------------------------------------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    openai_api_key=OPENAI_API_KEY,
)

# ---------------------------------------------------------------------
# ✅ Custom Prompt Template
# ---------------------------------------------------------------------
recommendation_prompt = PromptTemplate(
    input_variables=["query"],
    template=(
        "You are a telecom plan recommendation assistant.\n"
        "The customer query is: {query}\n"
        "Use the telecom plans database to find the most suitable plan.\n"
        "Consider factors like price, data, roaming, and user type (family, student, etc.)\n"
        "Return your result in this structured format:\n"
        "Plan Name | Monthly Cost | Key Benefits | Why Recommended"
    ),
)

# ---------------------------------------------------------------------
# ✅ Create SQL ReAct Agent (LangChain 1.x API)
# ---------------------------------------------------------------------
agent_executor = create_sql_agent(
    llm=llm,
    db=database,
    verbose=True,
)

# ---------------------------------------------------------------------
# ✅ Service Query Processor
# ---------------------------------------------------------------------
def process_service_query(query: str) -> str:
    """Process user query through SQL ReAct agent."""
    try:
        formatted_prompt = recommendation_prompt.format(query=query)
        result = agent_executor.invoke({"input": formatted_prompt})
        output = result.get("output", "No recommendation generated.")
        return f"""
==============================
📊 Telecom Plan Recommendation
==============================
Customer Query: {query}

{output}
"""
    except Exception as e:
        return f"Service recommendation engine error: {e}"


# ---------------------------------------------------------------------
# ✅ Standalone Test
# ---------------------------------------------------------------------
if __name__ == "__main__":
    test_query = "Which is the best plan for a family of four with roaming?"
    print(process_service_query(test_query))
