import os
from typing import List, Optional, Union
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class SimpleRetriever:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initializes the retriever with a specific embedding model.
        """
        print(f"Initializing embeddings with {model_name}...")
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.vector_store: Optional[FAISS] = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

    def build_index(self, documents: List[Union[str, Document]]):
        """
        Creates a FAISS index from a list of text strings.
        """
        print(f"Indexing {len(documents)} document snippets...")
        docs = []
        for index, item in enumerate(documents, start=1):
            if isinstance(item, Document):
                metadata = dict(item.metadata or {})
                metadata.setdefault("source", metadata.get("source", f"Source {index}"))
                docs.append(Document(page_content=item.page_content, metadata=metadata))
            else:
                docs.append(Document(page_content=item, metadata={"source": f"Source {index}"}))
        split_docs = self.text_splitter.split_documents(docs)

        source_chunk_counts = {}
        for doc in split_docs:
            source_name = doc.metadata.get("source", "Source")
            source_chunk_counts[source_name] = source_chunk_counts.get(source_name, 0) + 1
            chunk_id = source_chunk_counts[source_name]
            doc.metadata["chunk_id"] = chunk_id
            doc.metadata["chunk_label"] = f"{source_name} / chunk {chunk_id}"

        self.vector_store = FAISS.from_documents(split_docs, self.embeddings)
        print("Index initialization complete.")

    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """
        Retrieves top-k documents for a given query.
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call build_index first.")
        
        return self.vector_store.similarity_search(query, k=k)

if __name__ == "__main__":
    # Quick test
    sample_docs = [
        "The Eiffel Tower is located in Paris, France.",
        "The Great Wall of China is one of the Wonders of the World.",
        "The Taj Mahal was commissioned by Shah Jahan in 1632.",
        "The Colosseum is an oval amphitheatre in the centre of the city of Rome, Italy."
    ]
    retriever = SimpleRetriever()
    retriever.build_index(sample_docs)
    results = retriever.retrieve("Where is the Eiffel Tower?")
    for i, res in enumerate(results):
        print(f"Result {i+1}: {res.page_content}")
