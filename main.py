import asyncio
from langchain_openai import ChatOpenAI
from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder
)
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langchain.agents import OpenAIFunctionsAgent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
load_dotenv()

from tools.vector_db import search_vector_db_tool
from tools.api import get_list_api, run_get_data_api_tool, BASE_URL

# Langfuse v3.x uses observe decorator
from langfuse import Langfuse
from langfuse import observe
from langfuse.langchain import CallbackHandler
import os

# Initialize Langfuse client
# LANGFUSE_PUBLIC_KEY=os.getenv("LANGFUSE_PUBLIC_KEY")
# LANGFUSE_SECRET_KEY=os.getenv("LANGFUSE_SECRET_KEY")
# LANGFUSE_HOST=os.getenv("LANGFUSE_HOST")

# print(f"Langfuse Public Key: {LANGFUSE_PUBLIC_KEY}")
# print(f"Langfuse Secret Key: {LANGFUSE_SECRET_KEY}")
# print(f"Langfuse Host: {LANGFUSE_HOST}")

USER_ID = "testing"
MODEL = "gpt-4.1-mini"
langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)
# Get production prompt
prompt = langfuse.get_prompt("testing prompt 1 on project template")

handler = CallbackHandler()

chat = ChatOpenAI(model = MODEL)
list_api = get_list_api()


prompt = ChatPromptTemplate(
    messages=[
        SystemMessage(content=(f"""{prompt}"""
        )),
        MessagesPlaceholder(variable_name="chat_history"),
        HumanMessagePromptTemplate.from_template("{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ]
)

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
tools = [
    run_get_data_api_tool,
    search_vector_db_tool
]

agent = OpenAIFunctionsAgent(
    llm=chat,
    prompt=prompt,
    tools=tools,
)

agent_executor = AgentExecutor(
    agent=agent,
    verbose=True,
    tools=tools,
    memory=memory
)

@observe(name="llm-call")
async def run_with_vector_search_first(user_input: str, user_id: str = USER_ID):
    """Custom execution that forces vector search before agent"""

    # Step 1: Force vector search
    print("\n[Step 1: Searching vector database...]")
   
    vector_result = search_vector_db_tool.invoke(
        {"query": user_input},
        config={
        "callbacks": [handler],
        "metadata": {
            "langfuse_user_id": user_id,
            },
        }
    )
    
    print(f"Vector DB Result: {vector_result}\n")

    # Step 2: Add vector context to the input
    enhanced_input = f"""User Question: {user_input}

Vector DB Context: {vector_result}

Use the vector DB context above along with any other tools if needed to answer the question."""

    # Step 3: Run agent with enhanced context
    print("[Step 2: Running agent with other tools...]")
   
    result = await agent_executor.ainvoke(
        {'input': enhanced_input},
        config={
        "callbacks": [handler],
        "metadata": {
            "langfuse_user_id": USER_ID,
            },
        }
        )


    # Flush to ensure data is sent to Langfuse
    langfuse.flush()

    return result


async def main():
    while True:
        input_value = input('Questions: ')
        if input_value in ['exit','x']:
            break

        await run_with_vector_search_first(input_value)


if __name__ == "__main__":
    asyncio.run(main())


