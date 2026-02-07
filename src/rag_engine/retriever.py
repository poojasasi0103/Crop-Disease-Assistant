import chromadb
from chromadb.utils import embedding_functions

class RAGEngine:
    """
    RAG Engine using ChromaDB for context-retrieval.
    """
    def __init__(self, db_path="./chroma_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="crop_diseases", 
            embedding_function=self.embedding_fn
        )

    def add_documents(self, documents, ids, metadatas):
        """
        Add expert guidelines or research papers to the vector store.
        """
        self.collection.add(
            documents=documents,
            ids=ids,
            metadatas=metadatas
        )

    def query(self, text, n_results=3):
        """
        Retrieve relevant context for a specific query.
        """
        results = self.collection.query(
            query_texts=[text],
            n_results=n_results
        )
        return results['documents'][0]
