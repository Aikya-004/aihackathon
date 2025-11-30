# orchestration/state.py
from typing import TypedDict, Dict, Any, List, Optional

class TelecomAssistantState(TypedDict, total=False):
    # Core
    query: str
    classification: str
    final_response: str

    # Context
    customer_info: Dict[str, Any]   # e.g., {"customer_id": "CUST001", "email": "..."}
    chat_history: List[Dict[str, str]]

    # Working memory
    intermediate_responses: Dict[str, Any]

def initial_state(
    query: str,
    customer_info: Optional[Dict[str, Any]] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> TelecomAssistantState:
    return {
        "query": query,
        "customer_info": customer_info or {},
        "classification": "",
        "intermediate_responses": {},
        "final_response": "",
        "chat_history": chat_history or [],
    }
