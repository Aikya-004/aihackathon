# agents/network_agents.py
import os
from dotenv import load_dotenv
import autogen
from langchain_community.tools import QuerySQLDatabaseTool as SQLDatabaseTool

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.utilities import SQLDatabase

os.environ["AUTOGEN_USE_DOCKER"] = "0"

# -------------------------------------------------
# ✅ Environment Setup
# -------------------------------------------------
load_dotenv()

# Build absolute DB path (works anywhere)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "telecom.db")

if not os.path.exists(DB_PATH):
    raise FileNotFoundError(f"❌ Database not found at {DB_PATH}")

DB_URI = f"sqlite:///{DB_PATH}"

# -------------------------------------------------
# ✅ Create Network Troubleshooting Agents
# -------------------------------------------------
def create_network_agents():
    """Create and return an AutoGen group chat for network troubleshooting."""

    llm_config = {
        "config_list": [
            {
                "model": "gpt-4o-mini",
                "api_key": os.getenv("OPENAI_API_KEY"),
                "temperature": 0.2,
            }
        ]
    }

    # -----------------------------------------------------------------
    # Tools setup
    # -----------------------------------------------------------------
    network_db = SQLDatabase.from_uri(DB_URI)
    sql_tool = SQLDatabaseTool(db=network_db)

    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    vectorstore = None
    vector_index_path = os.path.join(BASE_DIR, "data", "device_docs.index")
    if os.path.exists(vector_index_path):
        vectorstore = FAISS.load_local(
            vector_index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

    # -----------------------------------------------------------------
    # Define wrapper tool functions
    # -----------------------------------------------------------------
    def run_sql_query(sql_text: str):
        """Execute SQL queries on the telecom network database."""
        return sql_tool.run(sql_text)

    def search_device_docs(query: str):
        """Search device documentation for troubleshooting steps."""
        if vectorstore:
            return vectorstore.similarity_search(query)
        return "No device documentation index available."

    # -----------------------------------------------------------------
    # Agents Definition
    # -----------------------------------------------------------------
    user_proxy = autogen.UserProxyAgent(
        name="UserProxyAgent",
        system_message=(
            "You represent a telecom customer with a network issue.\n"
            "State the issue clearly and summarize the solution once resolved."
        ),
        human_input_mode="NEVER",
    )

    network_diagnostics_agent = autogen.AssistantAgent(
        name="NetworkDiagnosticsAgent",
        llm_config=llm_config,
        system_message=(
            "You are a network diagnostics expert.\n"
            "Responsibilities:\n"
            "1. Check for outages or poor coverage in the database.\n"
            "2. Determine if the problem is local or network-wide."
        ),
    )
    # Register SQL tool as callable dict (modern API)
    network_diagnostics_agent.register_function(
        {"name": "run_sql_query", "description": "Execute SQL on the telecom database", "function": run_sql_query}
    )

    device_expert_agent = autogen.AssistantAgent(
        name="DeviceExpertAgent",
        llm_config=llm_config,
        system_message=(
            "You are a device troubleshooting expert.\n"
            "Responsibilities:\n"
            "1. Suggest device-specific fixes.\n"
            "2. Differentiate hardware vs software issues.\n"
            "3. Ask for device model if needed."
        ),
    )
    if vectorstore:
        device_expert_agent.register_function(
            {"name": "search_device_docs", "description": "Search device troubleshooting docs", "function": search_device_docs}
        )

    solution_integrator_agent = autogen.AssistantAgent(
        name="SolutionIntegratorAgent",
        llm_config=llm_config,
        system_message=(
            "You integrate technical findings into a clear troubleshooting plan.\n"
            "Responsibilities:\n"
            "1. Summarize results from other agents.\n"
            "2. Present a simple, ordered list of solutions."
        ),
    )

    # -----------------------------------------------------------------
    # Group Chat & Manager
    # -----------------------------------------------------------------
    group_chat = autogen.GroupChat(
        agents=[
            user_proxy,
            network_diagnostics_agent,
            device_expert_agent,
            solution_integrator_agent,
        ],
        messages=[],
        max_round=10,
    )

    manager = autogen.GroupChatManager(groupchat=group_chat, llm_config=llm_config)
    return user_proxy, manager


# ---------------------------------------------------------------------
# ✅ Run the Network Troubleshooting Process
# ---------------------------------------------------------------------
def process_network_query(query: str):
    """Run a simulated network troubleshooting session."""
    try:
        user_proxy, manager = create_network_agents()

        user_proxy.initiate_chat(
            manager,
            message=(
                f"A customer reports: '{query}'.\n"
                "Collaborate to determine if it's a network outage, device issue, "
                "or configuration problem. Provide a clear step-by-step resolution plan."
            ),
        )

        return "\n✅ Network troubleshooting session completed successfully."
    except Exception as e:
        return f"Network troubleshooting engine error: {e}"


# ---------------------------------------------------------------------
# ✅ Run Standalone
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print(process_network_query("My 5G network keeps disconnecting on my iPhone 13."))