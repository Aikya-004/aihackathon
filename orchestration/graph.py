# orchestration/graph.py
from typing import Dict, Any
import os
import traceback

from langgraph.graph import StateGraph, END
from orchestration.state import TelecomAssistantState

# === Imports for your 4 agent modules ===
# Ensure these files exist with the functions below:
# - agents/billing_agents.py: process_billing_query(customer_id, query)
# - agents/network_agents.py: process_network_query(query)
# - agents/service_agents.py: process_recommendation_query(query)
# - agents/knowledge_agents.py: process_knowledge_query(query)

try:
    from agents.billing_agents import process_billing_query
except Exception as e:
    process_billing_query = None
    BILLING_IMPORT_ERR = str(e)

try:
    from agents.network_agents import process_network_query
except Exception as e:
    process_network_query = None
    NETWORK_IMPORT_ERR = str(e)

try:
    from agents.service_agents import process_recommendation_query
except Exception as e:
    process_recommendation_query = None
    SERVICE_IMPORT_ERR = str(e)

try:
    from agents.knowledge_agents import process_knowledge_query
except Exception as e:
    process_knowledge_query = None
    KNOWLEDGE_IMPORT_ERR = str(e)


# =========================
# 1) Classification
# =========================
USE_LLM_CLASSIFIER = os.getenv("USE_LLM_CLASSIFIER", "false").lower() in ("1","true","yes")

def _keyword_classify(query: str) -> str:
    q = query.lower()

    # Billing / account
    if any(k in q for k in ["bill", "billing", "invoice", "charges", "charge", "payment", "account", "autopay"]):
        return "billing_account"

    # Network troubleshooting
    if any(k in q for k in ["network", "signal", "coverage", "no service", "call drop", "5g", "4g", "slow", "latency", "connection", "apn", "volte"]):
        return "network_troubleshooting"

    # Service recommendation
    if any(k in q for k in ["plan", "recommend", "best", "upgrade", "family", "roaming", "international", "cheap", "cheapest"]):
        return "service_recommendation"

    # Technical docs / knowledge
    if any(k in q for k in ["how to", "how do i", "what is", "configure", "setup", "settings", "apn", "volte", "coverage area", "compatibility"]):
        return "knowledge_retrieval"

    return "fallback"


def classify_query(state: TelecomAssistantState) -> TelecomAssistantState:
    query = state.get("query", "")
    classification = _keyword_classify(query)

    # Optional LLM fallback (only if you wire one up; off by default)
    if USE_LLM_CLASSIFIER and classification == "fallback":
        try:
            # Example stub for your future LLM classifier:
            # result = your_llm_classify_function(query)
            # classification = result or classification
            pass
        except Exception:
            pass

    state["classification"] = classification
    return state


# =========================
# 2) Router
# =========================
def route_query(state: TelecomAssistantState) -> str:
    mapping = {
        "billing_account": "crew_ai_node",
        "network_troubleshooting": "autogen_node",
        "service_recommendation": "langchain_node",
        "knowledge_retrieval": "llamaindex_node",
        "fallback": "fallback_handler",
    }
    return mapping.get(state.get("classification", "fallback"), "fallback_handler")


# =========================
# 3) Nodes
# =========================
def crew_ai_node(state: TelecomAssistantState) -> TelecomAssistantState:
    """Billing & account via CrewAI."""
    query = state["query"]
    customer_id = state.get("customer_info", {}).get("customer_id")

    try:
        if process_billing_query is None:
            raise RuntimeError(f"CrewAI billing module not available: {BILLING_IMPORT_ERR}")

        if not customer_id:
            raise ValueError("Missing customer_id in customer_info for billing query.")

        result = process_billing_query(customer_id=customer_id, query=query)
        state["intermediate_responses"] = {"crew_ai": result}
    except Exception as e:
        tb = traceback.format_exc(limit=1)
        state["intermediate_responses"] = {
            "crew_ai": f"Billing engine error: {e}\n{tb}\nPlease provide a valid customer ID or try again."
        }
    return state


def autogen_node(state: TelecomAssistantState) -> TelecomAssistantState:
    """Network troubleshooting via AutoGen."""
    query = state["query"]
    try:
        if process_network_query is None:
            raise RuntimeError(f"AutoGen network module not available: {NETWORK_IMPORT_ERR}")

        result = process_network_query(query=query)
        state["intermediate_responses"] = {"autogen": result}
    except Exception as e:
        tb = traceback.format_exc(limit=1)
        state["intermediate_responses"] = {
            "autogen": f"Network troubleshooting engine error: {e}\n{tb}\nTry adding device model & location."
        }
    return state


def langchain_node(state: TelecomAssistantState) -> TelecomAssistantState:
    """Service recommendation via LangChain (ReAct)."""
    query = state["query"]
    try:
        if process_recommendation_query is None:
            raise RuntimeError(f"LangChain service module not available: {SERVICE_IMPORT_ERR}")

        result = process_recommendation_query(query=query)
        state["intermediate_responses"] = {"langchain": result}
    except Exception as e:
        tb = traceback.format_exc(limit=1)
        state["intermediate_responses"] = {
            "langchain": f"Recommendation engine error: {e}\n{tb}\nAdd more details about usage or budget."
        }
    return state


def llamaindex_node(state: TelecomAssistantState) -> TelecomAssistantState:
    """Knowledge retrieval via LlamaIndex (FAISS)."""
    query = state["query"]
    try:
        if process_knowledge_query is None:
            raise RuntimeError(f"LlamaIndex knowledge module not available: {KNOWLEDGE_IMPORT_ERR}")

        result = process_knowledge_query(query=query)
        state["intermediate_responses"] = {"llamaindex": result}
    except Exception as e:
        tb = traceback.format_exc(limit=1)
        state["intermediate_responses"] = {
            "llamaindex": f"Knowledge engine error: {e}\n{tb}\nTry rephrasing your question."
        }
    return state


def fallback_handler(state: TelecomAssistantState) -> TelecomAssistantState:
    state["intermediate_responses"] = {
        "fallback": (
            "I'm not sure how to help with that. Try asking about billing, "
            "network issues, plan recommendations, or technical setup."
        )
    }
    return state


def formulate_response(state: TelecomAssistantState) -> TelecomAssistantState:
    """Pick the response from the node that ran (simple strategy)."""
    irm: Dict[str, Any] = state.get("intermediate_responses", {})
    # Return the first (and only) key’s value
    final = next(iter(irm.values())) if irm else "No response generated."
    state["final_response"] = final
    return state


# =========================
# 4) Build & expose graph
# =========================
def create_graph():
    workflow = StateGraph(TelecomAssistantState)

    # Nodes
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("crew_ai_node", crew_ai_node)
    workflow.add_node("autogen_node", autogen_node)
    workflow.add_node("langchain_node", langchain_node)
    workflow.add_node("llamaindex_node", llamaindex_node)
    workflow.add_node("fallback_handler", fallback_handler)
    workflow.add_node("formulate_response", formulate_response)

    # Conditional edges
    workflow.add_conditional_edges(
        "classify_query",
        route_query,
        {
            "crew_ai_node": "crew_ai_node",
            "autogen_node": "autogen_node",
            "langchain_node": "langchain_node",
            "llamaindex_node": "llamaindex_node",
            "fallback_handler": "fallback_handler",
        },
    )

    # Post-processing to final
    workflow.add_edge("crew_ai_node", "formulate_response")
    workflow.add_edge("autogen_node", "formulate_response")
    workflow.add_edge("langchain_node", "formulate_response")
    workflow.add_edge("llamaindex_node", "formulate_response")
    workflow.add_edge("fallback_handler", "formulate_response")
    workflow.add_edge("formulate_response", END)

    # Entry
    workflow.set_entry_point("classify_query")
    return workflow.compile()


# Convenience helper your UI can call
_graph = None
def run_query(query: str, customer_info: Dict[str, Any] = None, chat_history=None) -> str:
    global _graph
    if _graph is None:
        _graph = create_graph()

    state: TelecomAssistantState = {
        "query": query,
        "customer_info": customer_info or {},
        "classification": "",
        "intermediate_responses": {},
        "final_response": "",
        "chat_history": chat_history or [],
    }
    result = _graph.invoke(state)
    return result.get("final_response", "No response.")
