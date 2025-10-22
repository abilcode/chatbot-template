import asyncio
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv
import operator
from tools.vector_db import search_vector_db_tool
from tools.api import get_list_api, run_get_data_api_tool

load_dotenv()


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


# Nodes
async def vector_search_node(state: AgentState):
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    result = await search_vector_db_tool.ainvoke({"query": state["user_input"]})

    return {
        "messages": [AIMessage(content=f"Vector search for '{state['user_input']}':\n{result}")],
        "vector_search_done": True
    }


async def agent_node(state: AgentState):
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = await CHAT.bind_tools(OTHER_TOOLS).ainvoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState):
    return "tools" if state["messages"][-1].tool_calls else END


# Graph builder
def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("vector_search", vector_search_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(OTHER_TOOLS))

    workflow.set_entry_point("vector_search")
    workflow.add_edge("vector_search", "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=MemorySaver(), debug=True)


async def main():
    print("LangGraph Agent initialized. Type 'exit' or 'x' to quit.")
    config = {"configurable": {"thread_id": "main_conversation"}}

    while True:
        user_input = input('Questions: ')
        if user_input in ['exit', 'x']:
            break

        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "user_input": user_input,
            "vector_search_done": False
        }

        try:
            app = build_graph()
            final_state = await app.ainvoke(initial_state, {
                **config,
                "tags": ["demo-poc-llm", "production"],
                "metadata": {"user_input": user_input}
            })

            if final_state["messages"]:
                last_message = final_state["messages"][-1]
                if hasattr(last_message, 'content') and last_message.content:
                    print(f"Assistant: {last_message.content}")
                    print("Run logged to LangSmith project: demo-poc-llm")

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())