# Technical Documentation - Chatbot Production Template

## System Overview

This chatbot application is a production-ready AI assistant built with FastAPI, LangChain, and PostgreSQL. The system provides conversational AI capabilities with persistent storage, vector-based knowledge retrieval, and external API integration.

## Architecture

### High-Level Components

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI Server                        │
│                    (app.py / app_langgraph.py)              │
└───────────────┬──────────────────────────────────────────────┘
                │
                ├──── Conversation Services (PostgreSQL)
                │
                ├──── Knowledge Services (Vector DB)
                │
                ├──── Monitoring Services (Langfuse)
                │
                └──── Tools (API + Vector Search)
```

---

## 1. Application Layer (app.py)

### Purpose
Main FastAPI application that orchestrates the chatbot's conversational logic using LangChain's AgentExecutor framework.

### Technology Stack
- **Framework**: FastAPI
- **AI/LLM**: OpenAI GPT-4o-mini (via LangChain)
- **Agent Framework**: LangChain OpenAIFunctionsAgent
- **Memory**: ConversationBufferMemory (in-memory) + PostgreSQL (persistent)

### Key Features

#### 1.1 Agent Architecture
- **Agent Type**: `OpenAIFunctionsAgent` - allows LLM to intelligently call tools/functions
- **Memory Management**: Hybrid approach
  - In-memory: `ConversationBufferMemory` for session state
  - Persistent: PostgreSQL via `ConversationManager`
- **Context Window**: Loads last 20 messages (10 conversation turns) from database

#### 1.2 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/chat` | POST | Main chat interface - accepts user input and returns AI response |
| `/conversations/{user_id}` | GET | Retrieve conversation history for a user |
| `/conversations/{user_id}` | DELETE | Delete all conversations for a user |
| `/` | GET | Health check endpoint |

#### 1.3 Request/Response Models

**ChatRequest**
```python
{
    "user_id": str,      # Unique identifier for user
    "input": str         # User's message
}
```

**ChatResponse**
```python
{
    "response": str      # AI assistant's response
}
```

#### 1.4 Tools Integration
The agent has access to two primary tools:
1. **API Tool** (`run_get_data_api_tool`): Fetches data from external REST APIs
2. **Vector Search Tool** (`search_vector_db_tool`): Semantic search in knowledge base

#### 1.5 State Management
- **Stateful Design**: Maintains `user_memories` dictionary mapping user_id to memory objects
- **Session Persistence**: Each user's conversation state persists across API calls
- **Database Sync**: All messages saved to PostgreSQL for long-term storage

---

## 2. Conversation Services

### Purpose
Manages persistent conversation storage and retrieval using PostgreSQL as the backend database.

### Technology Stack
- **Database**: PostgreSQL 16
- **Driver**: psycopg2
- **Connection Pool**: Direct connections (no pooling)

### 2.1 Database Schema

**conversations table**
```sql
CREATE TABLE conversations (
    id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,                    -- 'user' or 'assistant'
    content TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSONB,                        -- Flexible metadata storage
    UNIQUE(conversation_id, timestamp)     -- Prevent duplicate messages
);

-- Indexes for performance
CREATE INDEX idx_user_id ON conversations(user_id);
CREATE INDEX idx_conversation_id ON conversations(conversation_id);
```

### 2.2 ConversationManager Class

#### Connection Parameters (Default)
```python
host: localhost
port: 5431
user: postgres
password: postgres
database: chat_pg_template
```

#### Core Methods

| Method | Purpose | Parameters |
|--------|---------|-----------|
| `save_message()` | Store a message | user_id, conversation_id, role, content, metadata |
| `get_conversation_history()` | Retrieve messages | conversation_id, limit (optional) |
| `get_user_conversations()` | List all conversation IDs for a user | user_id |
| `delete_conversation()` | Delete a conversation | conversation_id |
| `delete_user_conversations()` | Delete all user conversations | user_id |
| `search_conversations()` | Full-text search in messages | user_id, query, limit |

#### 2.3 Design Patterns
- **Connection per operation**: Creates new connection for each DB operation
- **Automatic cleanup**: Closes connections after each operation
- **JSONB metadata**: Flexible schema for storing additional message context
- **Case-insensitive search**: Uses PostgreSQL `ILIKE` operator

---

## 3. Knowledge Services

### Purpose
Manages document ingestion, vectorization, and semantic search capabilities for the chatbot's knowledge base.

### Technology Stack
- **Vector Database**: PostgreSQL with pgvector extension
- **Embeddings**: OpenAI text-embedding-3-small
- **Document Processing**: LangChain TextLoader + RecursiveCharacterTextSplitter
- **Vector Store**: PGVector (LangChain PostgreSQL integration)

### 3.1 Database Configuration

```python
Connection: postgresql+psycopg://postgres:postgres@localhost:6024/knowlegde_template
Collection: Default (unnamed)
Use JSONB: True
```

### 3.2 Document Processing Pipeline (vectorize_knowledge.py)

#### Step 1: Document Loading
- **Loader**: `TextLoader` - loads text documents from files
- **Source**: `api_docs.txt` (API documentation)

#### Step 2: Text Splitting
- **Strategy**: RecursiveCharacterTextSplitter
- **Chunk Size**: 1000 characters
- **Chunk Overlap**: 100 characters (maintains context across chunks)

#### Step 3: Embedding Generation
- **Model**: text-embedding-3-small (OpenAI)
- **Dimensionality**: 1536 dimensions

#### Step 4: Vector Storage
- **Storage**: PostgreSQL with pgvector
- **Indexing**: Uses `SQLRecordManager` for tracking documents
- **Deduplication**: Incremental cleanup mode prevents duplicate embeddings
- **Metadata Enhancement**: Adds file modification timestamps for change detection

### 3.3 Vector Search (vector_db.py)

#### Search Configuration
- **Similarity Metric**: Cosine similarity (pgvector default)
- **Top K**: Returns top 3 most relevant documents
- **Relevance Scores**: Includes similarity scores in results

#### Search Tool Interface
```python
search_vector_db_tool(query: str) -> str
```

**Output Format**:
```
Content: {document_content}
Relevance Score: {score}

---

Content: {document_content}
Relevance Score: {score}
```

---

## 4. Monitoring Services

### Purpose
Observability and monitoring infrastructure for tracking LLM interactions, performance, and debugging.

### Technology Stack
- **Platform**: Langfuse (self-hosted via Docker)
- **Deployment**: Docker Compose

### 4.1 Langfuse Components

The monitoring stack includes:
- **Langfuse Web UI**: Main dashboard for viewing traces
- **Langfuse Worker**: Background job processor
- **PostgreSQL**: Metadata storage
- **ClickHouse**: Analytics database
- **Redis**: Caching layer
- **MinIO**: Object storage for artifacts

### 4.2 Docker Configuration

Key services running:
```
- langfuse-web (port: 3000)
- langfuse-worker
- postgres (port: 5433)
- clickhouse (port: 9000)
- redis (port: 6379)
- minio (port: 9010)
```

### 4.3 Observability Features

**What Langfuse Tracks**:
- LLM calls and responses
- Token usage and costs
- Latency metrics
- Error rates
- Tool/function calls
- User sessions
- Conversation flows

---

## 5. Tools System

### 5.1 API Tool (tools/api.py)

#### Purpose
Provides the chatbot with ability to fetch data from external REST APIs.

#### Supported Resources (JSONPlaceholder Demo API)
```
Base URL: https://jsonplaceholder.typicode.com/

Resources:
- /posts            - All blog posts
- /posts/{id}       - Specific post
- /comments         - All comments
- /comments/{id}    - Specific comment
- /users            - All users
- /users/{id}       - Specific user
```

#### Implementation
- **HTTP Client**: requests library
- **Error Handling**: Graceful degradation with exception catching
- **Tool Schema**: Pydantic model for type validation

### 5.2 Vector Search Tool (tools/vector_db.py)

#### Purpose
Enables semantic search across the knowledge base using vector embeddings.

#### Configuration
```python
Embedding Model: text-embedding-3-small
Database: PostgreSQL with pgvector
Top K Results: 3
Score Threshold: None (returns all top 3)
```

#### Dual Storage Support
The system supports two vector store backends:
1. **PGVector** (PostgreSQL) - Production, persistent
2. **Chroma** (Local file) - Development/testing

---

## 6. Application Variants

### 6.1 app.py (LangChain Agent)
- **Agent Type**: OpenAIFunctionsAgent
- **State**: Stateful (in-memory user_memories)
- **Memory**: ConversationBufferMemory
- **Execution**: AgentExecutor

### 6.2 app_langgraph.py (LangGraph)
- **Architecture**: State machine with nodes and edges
- **State**: Stateless (rebuilds graph per request)
- **Memory**: Loaded from PostgreSQL only
- **Execution**: Custom workflow with vector search → agent → tools flow

#### LangGraph Workflow
```
Entry → Vector Search → Agent → [Tools | END]
                                   ↓
                                 Agent (loop)
```

**Node Functions**:
1. `vector_search_node`: Always runs first, searches knowledge base
2. `agent_node`: LLM decision making, tool selection
3. `tool_node`: Executes selected tools
4. `should_continue`: Routing logic (tools vs END)

---

## 7. Data Flow

### Typical Chat Request Flow

```
1. User sends message via POST /chat
   ↓
2. Save user message to PostgreSQL (ConversationManager)
   ↓
3. Load last 20 messages from PostgreSQL
   ↓
4. Create/get agent executor with conversation history
   ↓
5. Agent processes input with access to tools:
   - Vector search tool (knowledge base)
   - API tool (external data)
   ↓
6. Agent generates response
   ↓
7. Save assistant response to PostgreSQL
   ↓
8. Return response to user
```

---

## 8. Deployment Configuration

### 8.1 Database Services

**Conversation Database (PostgreSQL)**
```bash
docker run --name chat-postgres-template \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=postgres \
  -p 5432:5432 \
  -d postgres:16
```

**Knowledge Database (PGVector)**
```bash
docker run --name pgvector-knowledge-template \
  -e POSTGRES_USER=langchain \
  -e POSTGRES_PASSWORD=langchain \
  -e POSTGRES_DB=langchain \
  -p 6024:5432 \
  -d pgvector/pgvector:pg16
```

### 8.2 Application Server

```bash
uvicorn app:app --reload
# or
uvicorn app_langgraph:app --reload

Access: http://localhost:8000
API Docs: http://localhost:8000/docs
```

### 8.3 Monitoring Stack

```bash
cd monitoring_servives/langfuse
docker compose up

Access Langfuse UI: http://localhost:3000
```

---

## 9. Environment Variables

Required environment variables (`.env`):

```bash
# OpenAI API
OPENAI_API_KEY=sk-...

# Embedding Model
EMBEDDING_MODEL=text-embedding-3-small

# Database (Conversation)
POSTGRES_HOST=localhost
POSTGRES_PORT=5431
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=chat_pg_template

# Database (Knowledge/Vector)
VECTOR_DB_HOST=localhost
VECTOR_DB_PORT=6024
VECTOR_DB_USER=postgres
VECTOR_DB_PASSWORD=postgres
VECTOR_DB_NAME=knowlegde_template

# Langfuse (if enabled)
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
```

---

## 10. Key Design Decisions

### 10.1 Hybrid Memory Strategy
- **In-memory**: Fast access during conversation
- **PostgreSQL**: Persistent, multi-session storage
- **Trade-off**: Complexity for reliability and scalability

### 10.2 Vector Database Choice
- **PGVector**: Single database platform, easier ops
- **Alternative**: Specialized vector DBs (Pinecone, Weaviate) for scale

### 10.3 Stateless vs Stateful
- **app.py**: Stateful (keeps user memories in RAM)
- **app_langgraph.py**: Stateless (pure DB-backed)
- **Trade-off**: Performance vs horizontal scalability

### 10.4 Tool Architecture
- **Extensible**: Easy to add new tools
- **Type-safe**: Pydantic schemas for validation
- **Error handling**: Graceful degradation

---

## 11. Future Enhancements

### Potential Improvements
1. **Connection Pooling**: Use pgbouncer or SQLAlchemy pools
2. **Caching**: Redis for frequently accessed conversations
3. **Authentication**: JWT-based user authentication
4. **Rate Limiting**: Prevent abuse
5. **Streaming Responses**: SSE for real-time chat
6. **Multi-tenancy**: Proper user isolation
7. **Vector DB Optimization**: Add metadata filtering, re-ranking
8. **Monitoring**: Integrate Langfuse tracing in production

---

## 12. Performance Considerations

### Database
- **Indexes**: Optimized for user_id and conversation_id lookups
- **Connection handling**: No pooling - consider adding for production
- **Query limits**: Default 20 messages prevents large result sets

### Vector Search
- **Chunk size**: 1000 chars balances context and granularity
- **Top K**: Limited to 3 results for speed
- **Embeddings**: Cached in PostgreSQL, no re-computation

### API
- **Async**: FastAPI async endpoints for I/O-bound operations
- **In-memory state**: Fast but limits horizontal scaling (app.py)
- **Stateless variant**: app_langgraph.py enables multi-instance deployment

---

## 13. Security Considerations

### Current State
⚠️ **Development setup - not production-ready**

### Required for Production
1. **API Authentication**: JWT tokens, API keys
2. **Database encryption**: SSL/TLS for PostgreSQL connections
3. **Input validation**: Sanitize user inputs
4. **Rate limiting**: Prevent DoS attacks
5. **Secret management**: Use secrets manager (not .env files)
6. **CORS**: Properly configured for frontend domains
7. **SQL injection**: Using parameterized queries (already implemented)

---

## 14. Troubleshooting

### Common Issues

**PostgreSQL connection errors**
- Verify Docker containers are running: `docker ps`
- Check port conflicts: `netstat -ano | findstr :5432`
- Verify connection parameters match .env

**Vector search returns no results**
- Ensure documents are vectorized: `python vectorize_knowledge.py`
- Check pgvector extension is installed in PostgreSQL
- Verify embedding model matches

**Agent not calling tools**
- Check tool descriptions are clear
- Verify OpenAI API key is valid
- Review LangChain logs for errors

---

## Conclusion

This chatbot application provides a solid foundation for production AI assistants with:
- ✅ Persistent conversation storage
- ✅ Semantic knowledge retrieval
- ✅ External API integration
- ✅ Observability and monitoring
- ✅ Scalable architecture options

The dual implementation (LangChain Agent vs LangGraph) allows choosing between ease of use and fine-grained control based on specific requirements.
