from langchain.embeddings.base import Embeddings
from langchain.embeddings import OpenAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain_chroma import Chroma
from pydantic.v1 import BaseModel
from langchain.tools import Tool
from typing import List
import os

from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
vector_db = Chroma(
    persist_directory="data\emb",
    embedding_function=embeddings
)
# PostgreSQL connection string
# DATABASE_URL = os.getenv(
#     "DATABASE_URL",
#     f"postgresql+psycopg://{os.getenv('POSTGRES_USER', 'postgres')}:"
#     f"{os.getenv('POSTGRES_PASSWORD', 'postgres')}@"
#     f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
#     f"{os.getenv('POSTGRES_PORT', '5432')}/"
#     f"{os.getenv('POSTGRES_DB', 'chatbot_db')}"
# )

# COLLECTION_NAME = os.getenv("VECTOR_COLLECTION_NAME", "knowledge_base")

CONN = "postgresql+psycopg://postgres:postgres@localhost:6024/knowlegde_template"

vector_db = PGVector(
    embeddings=embeddings,
    #collection_name=COLLECTION_NAME,
    connection=CONN,
    use_jsonb=True,
)




def search_vector_db(query):
    """Search the vector database for similar documents"""
    try:
        results = vector_db.similarity_search_with_relevance_scores(
            query, 
            k=3,
            #score_threshold = 0.03
            )
        formatted_results = []
        for doc, score in results:
            formatted_results.append(f"Content: {doc.page_content}\nRelevance Score: {score:.4f}")
        return "\n\n---\n\n".join(formatted_results)
    except Exception as e:
        return f"Error searching vector database: {str(e)}"

class SearchVectorDbArgsSchema(BaseModel):
    query: str

search_vector_db_tool = Tool.from_function(
    name="search_vector_db",
    description="Search the vector database for relevant documents based on a query. Returns top 3 most similar documents with relevance scores.",
    func=search_vector_db,
    args_schema=SearchVectorDbArgsSchema
)

def get_vector_db_info():
    """Get information about the vector database"""
    try:
        # Get collection info
        collection = vector_db._collection
        count = collection.count()
        return f"Vector database contains {count} documents stored in 'data/vector_knowledge' directory."
    except Exception as e:
        return f"Error getting vector database info: {str(e)}"

get_vector_db_info_tool = Tool.from_function(
    name="get_vector_db_info",
    description="Get information about the vector database including document count and storage location.",
    func=get_vector_db_info,
    args_schema=None
)

if __name__=="__main__":
    print(vector_db)