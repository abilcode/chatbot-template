from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters.character import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_postgres.vectorstores import PGVector
from langchain.indexes import SQLRecordManager, index


load_dotenv()

CONN = "postgresql+psycopg://postgres:postgres@localhost:6024/knowlegde_template"

# CONN = {
#     'host':'localhost',
#     'database':'knowlegde_template',
#     'user':'postgres',
#     'password':'postgres',
#     'port':6024

# }

def loading_docs(path):
    """loading documents

    Args:
        path (str): path to data that desired to be loaded

    Returns:
        _type_: loaded text document
    """
    docs = TextLoader(path).load()

    return docs

if __name__=="__main__":
    embedding = OpenAIEmbeddings(
        model = "text-embedding-3-small"
    )

    # splitter = CharacterTextSplitter(
    #     separator = '\n',
    #     chunk_size=200,
    #     chunk_overlap=50,
    # )

    splitter = RecursiveCharacterTextSplitter(
      chunk_size=1000,
      chunk_overlap=100
    )

    record_manager = SQLRecordManager(
        "vector_db",
        db_url=CONN,
    )

    record_manager.create_schema()

    api_docs = loading_docs(path = 'api_docs.txt')

    api_docs_splitted = splitter.split_documents(api_docs)

    all_data_to_vectorize = api_docs_splitted 

    # Connect to existing vector store instead of creating new one
    vector_store = PGVector(
        embeddings=embedding,
        connection=CONN,
        use_jsonb=True,
    )

    # Add file modification timestamps to metadata for better change detection
    import os
    for doc in all_data_to_vectorize:
        file_path = doc.metadata.get('source', '')
        if os.path.exists(file_path):
            doc.metadata['last_modified'] = os.path.getmtime(file_path)

    index(
        all_data_to_vectorize,
        record_manager,
        vector_store,
        cleanup="incremental",  # prevent duplicate documents
        source_id_key="source",  # use the source field as the source_id
    )

    print(index)