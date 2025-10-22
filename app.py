from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import uuid
from langchain_openai import ChatOpenAI
from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder
)
from langchain.schema import SystemMessage
from langchain.agents import OpenAIFunctionsAgent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
load_dotenv()

from tools.api import get_list_api, run_get_data_api_tool, BASE_URL
from tools.vector_db import search_vector_db_tool
from conversation_services.conversation_manager import ConversationManager


app = FastAPI()

# Initialize conversation manager
conversation_manager = ConversationManager()

# Store memory per user
user_memories = {}

chat = ChatOpenAI(model = "gpt-4.1-mini")
list_api = get_list_api()

prompt = ChatPromptTemplate(
    messages=[
        SystemMessage(content=(f""" you are a personal asistance that will help me no mater what. you have the access to this following route
                                    {list_api}

                               """
        )),
        MessagesPlaceholder(variable_name="chat_history"),
        HumanMessagePromptTemplate.from_template("{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ]
)

tools = [
    run_get_data_api_tool,
    search_vector_db_tool
]

agent = OpenAIFunctionsAgent(
    llm=chat,
    prompt=prompt,
    tools=tools,
)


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


def get_agent_executor(user_id: str):
    """Get or create agent executor for a specific user with last 10 turns from DB"""
    if user_id not in user_memories:
        # Create new memory
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        # Load last 10 turns (20 messages: 10 user + 10 assistant) from database
        history = conversation_manager.get_conversation_history(
            conversation_id=user_id,
            limit=20
        )

        # Populate memory with historical messages
        for msg in history:
            if msg['role'] == 'user':
                memory.chat_memory.add_user_message(msg['content'])
            elif msg['role'] == 'assistant':
                memory.chat_memory.add_ai_message(msg['content'])

        user_memories[user_id] = memory

    return AgentExecutor(
        agent=agent,
        verbose=True,
        tools=tools,
        memory=user_memories[user_id]
    )


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint that accepts user_id and input message"""
    # Save user input to database
    conversation_manager.save_message(
        user_id=request.user_id,
        conversation_id=request.user_id,  # Use user_id as conversation_id
        role="user",
        content=request.input
    )

    # Get agent executor and process request
    agent_executor = get_agent_executor(request.user_id)
    result = await agent_executor.ainvoke({'input': request.input})

    # Save assistant response to database
    conversation_manager.save_message(
        user_id=request.user_id,
        conversation_id=request.user_id,
        role="assistant",
        content=result['output']
    )

    return ChatResponse(response=result['output'])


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

    # Also clear in-memory state
    if user_id in user_memories:
        del user_memories[user_id]

    return {"message": f"Conversation history deleted for user {user_id}"}


@app.get("/")
async def root():
    return {"message": "Chatbot API is running"}