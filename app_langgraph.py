import asyncio
from fastapi import FastAPI
from typing import List, Optional
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
from dotenv import load_dotenv
import operator
from tools.vector_db import search_vector_db_tool
from tools.api import get_list_api, run_get_data_api_tool
from conversation_services.conversation_manager import ConversationManager

load_dotenv()


app = FastAPI()

# Initialize conversation manager
conversation_manager = ConversationManager()


class AgentState(TypedDict):
    messages: Annotated[List, operator.add]
    user_input: str
    vector_search_done: bool


# Constants
LIST_API = get_list_api()
SYSTEM_PROMPT = f"""You are a personal assistant that will help no matter what. You have access to these routes:
{LIST_API}

Use the retrieved knowledge from vector database and other tools to answer user questions."""

CHAT = ChatOpenAI(model="gpt-4o-mini")
TOOLS = [run_get_data_api_tool, search_vector_db_tool]
OTHER_TOOLS = [tool for tool in TOOLS if tool.name != "search_vector_db"]


class ChatRequest(BaseModel):
    user_id: str
    input: str


class ChatResponse(BaseModel):
    response: str


class ConversationHistory(BaseModel):
    user_id: str
    role: str
    content: str
    timestamp: str
    metadata: Optional[dict] = None


# Nodes
def vector_search_node(state: AgentState):
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    result = search_vector_db_tool.invoke({"query": state["user_input"]})

    return {
        "messages": [AIMessage(content=f"Vector search for '{state['user_input']}':\n{result}")],
        "vector_search_done": True
    }


def agent_node(state: AgentState):
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = CHAT.bind_tools(OTHER_TOOLS).invoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState):
    return "tools" if state["messages"][-1].tool_calls else END


# Graph builder (stateless)
def build_graph():
    """Build stateless LangGraph workflow"""
    workflow = StateGraph(AgentState)

    workflow.add_node("vector_search", vector_search_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(OTHER_TOOLS))

    workflow.set_entry_point("vector_search")
    workflow.add_edge("vector_search", "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    return workflow.compile(debug=False)


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint that accepts user_id and input message"""
    # Save user input to database
    conversation_manager.save_message(
        user_id=request.user_id,
        conversation_id=request.user_id,
        role="user",
        content=request.input
    )

    # Load last 20 messages from DB for context
    history = conversation_manager.get_conversation_history(
        conversation_id=request.user_id,
        limit=20
    )

    # Convert history to messages
    messages = []
    for msg in history[:-1]:  # Exclude the last message (current user input)
        if msg['role'] == 'user':
            messages.append(HumanMessage(content=msg['content']))
        elif msg['role'] == 'assistant':
            messages.append(AIMessage(content=msg['content']))

    # Add current user input
    messages.append(HumanMessage(content=request.input))

    # Create initial state
    initial_state = {
        "messages": messages,
        "user_input": request.input,
        "vector_search_done": False
    }

    # Build fresh graph (stateless)
    graph = build_graph()

    final_state = await graph.ainvoke(initial_state)

    # Extract response
    response_content = ""
    if final_state["messages"]:
        last_message = final_state["messages"][-1]
        if hasattr(last_message, 'content') and last_message.content:
            response_content = last_message.content

    # Save assistant response to database
    conversation_manager.save_message(
        user_id=request.user_id,
        conversation_id=request.user_id,
        role="assistant",
        content=response_content
    )

    return ChatResponse(response=response_content)


@app.get("/conversations/{user_id}", response_model=List[ConversationHistory])
async def get_user_conversation_history(user_id: str, limit: Optional[int] = None):
    """Get conversation history for a specific user"""
    history = conversation_manager.get_conversation_history(
        conversation_id=user_id,
        limit=limit
    )
    return history


@app.delete("/conversations/{user_id}")
async def delete_user_conversation_history(user_id: str):
    """Delete all conversation history for a specific user"""
    conversation_manager.delete_conversation(user_id)
    return {"message": f"Conversation history deleted for user {user_id}"}


@app.get("/")
async def root():
    return {"message": "Chatbot API with LangGraph is running"}