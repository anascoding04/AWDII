"""
ChromaDB Service for Embedding Storage and Retrieval

Manages embedding storage, retrieval, and similarity search operations
for benchmark runs. Each run gets its own collection for isolation.
"""
import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
import numpy as np
from pathlib import Path


class ChromaService:
    """
    Service for managing embeddings in ChromaDB.
    """
    
    def __init__(self, persist_directory: Optional[str] = None):
        """
        Initialize ChromaDB client.
        
        Args:
            persist_directory: Directory to persist ChromaDB data. 
                             Defaults to ./chroma_data in project root.
        """
        if persist_directory is None:
            # Default to chroma_data in backend directory
            persist_directory = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                'chroma_data'
            )
        
        # Create directory if it doesn't exist
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        print(f"ChromaDB initialized with persistence at: {persist_directory}")
    
    def create_collection_for_run(
        self,
        run_id: int,
        benchmark_id: int,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Create a new ChromaDB collection for a benchmark run.
        
        Args:
            run_id: Database ID of the run
            benchmark_id: Database ID of the benchmark
            metadata: Additional metadata to store with collection
            
        Returns:
            Collection name/ID
        """
        collection_name = f"run_{run_id}_benchmark_{benchmark_id}"
        
        # Prepare collection metadata
        collection_metadata = {
            "run_id": str(run_id),
            "benchmark_id": str(benchmark_id),
            **(metadata or {})
        }
        
        try:
            # Create collection (or get if exists)
            _ = self.client.get_or_create_collection(
                name=collection_name,
                metadata=collection_metadata
            )
            print(f"Created/Retrieved ChromaDB collection: {collection_name}")
            return collection_name
        except Exception as e:
            print(f"Error creating collection {collection_name}: {e}")
            raise
    
    def store_embeddings(
        self,
        collection_name: str,
        embeddings: np.ndarray,
        chunks: List[str],
        metadata_list: Optional[List[Dict]] = None
    ) -> bool:
        """
        Store embeddings and their corresponding text chunks in ChromaDB.
        
        Args:
            collection_name: Name of the collection to store in
            embeddings: Numpy array of embeddings (n_chunks, embedding_dim)
            chunks: List of text chunks corresponding to embeddings
            metadata_list: Optional list of metadata dicts for each chunk
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get or create collection (will create if doesn't exist)
            collection = self.client.get_or_create_collection(name=collection_name)
            
            # Prepare data
            n_chunks = len(chunks)
            ids = [f"chunk_{i}" for i in range(n_chunks)]
            
            # Convert embeddings to list of lists
            embeddings_list = embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
            
            # Prepare metadata
            if metadata_list is None:
                metadata_list = [{"chunk_index": i} for i in range(n_chunks)]
            else:
                # Ensure chunk_index is in metadata
                for i, meta in enumerate(metadata_list):
                    meta["chunk_index"] = i
            
            # Add to collection
            collection.add(
                ids=ids,
                embeddings=embeddings_list,
                documents=chunks,
                metadatas=metadata_list
            )
            
            print(f"Stored {n_chunks} embeddings in collection {collection_name}")
            return True
            
        except Exception as e:
            print(f"Error storing embeddings in {collection_name}: {e}")
            return False
    
    def get_embeddings(
        self,
        collection_name: str,
        limit: Optional[int] = None
    ) -> Optional[Dict]:
        """
        Retrieve embeddings and chunks from a collection.
        
        Args:
            collection_name: Name of the collection
            limit: Maximum number of items to retrieve
            
        Returns:
            Dictionary with ids, embeddings, documents, and metadatas
        """
        try:
            collection = self.client.get_collection(name=collection_name)
            
            # Get all items or limited number
            if limit:
                results = collection.get(limit=limit, include=['embeddings', 'documents', 'metadatas'])
            else:
                results = collection.get(include=['embeddings', 'documents', 'metadatas'])
            
            return results
            
        except Exception as e:
            print(f"Error retrieving embeddings from {collection_name}: {e}")
            return None
    
    def similarity_search(
        self,
        collection_name: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        where: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Perform similarity search in a collection.
        
        Args:
            collection_name: Name of the collection to search
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            where: Optional metadata filter
            
        Returns:
            Dictionary with ids, distances, documents, and metadatas
        """
        try:
            collection = self.client.get_collection(name=collection_name)
            
            # Convert to list if numpy array
            query_list = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
            
            # Query the collection
            results = collection.query(
                query_embeddings=[query_list],
                n_results=top_k,
                where=where,
                include=['distances', 'documents', 'metadatas']
            )
            
            return results
            
        except Exception as e:
            print(f"Error performing similarity search in {collection_name}: {e}")
            return None
    
    def search_with_text(
        self,
        collection_name: str,
        query_texts: List[str],
        embedding_model,
        top_k: int = 5,
        where: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Perform similarity search using text queries.
        Encodes the text using the provided embedding model first.
        
        Args:
            collection_name: Name of the collection to search
            query_texts: List of text queries
            embedding_model: Sentence transformer model to encode queries
            top_k: Number of top results to return per query
            where: Optional metadata filter
            
        Returns:
            Dictionary with ids, distances, documents, and metadatas
        """
        try:
            collection = self.client.get_collection(name=collection_name)
            
            # Encode the query texts using the embedding model
            query_embeddings = embedding_model.encode(query_texts, convert_to_numpy=True)
            
            # Convert to list for ChromaDB
            query_list = query_embeddings.tolist() if isinstance(query_embeddings, np.ndarray) else query_embeddings
            
            # Query the collection
            results = collection.query(
                query_embeddings=query_list,
                n_results=top_k,
                where=where,
                include=['distances', 'documents', 'metadatas']
            )
            
            return results
            
        except Exception as e:
            print(f"Error performing text search in {collection_name}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_collection_stats(self, collection_name: str) -> Optional[Dict]:
        """
        Get statistics about a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection = self.client.get_collection(name=collection_name)
            count = collection.count()
            metadata = collection.metadata
            
            return {
                "name": collection_name,
                "count": count,
                "metadata": metadata
            }
            
        except Exception as e:
            print(f"Error getting stats for {collection_name}: {e}")
            return None
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection.
        
        Args:
            collection_name: Name of the collection to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(name=collection_name)
            print(f"Deleted collection: {collection_name}")
            return True
        except Exception as e:
            print(f"Error deleting collection {collection_name}: {e}")
            return False
    
    def list_collections(self) -> List[str]:
        """
        List all collections in ChromaDB.
        
        Returns:
            List of collection names
        """
        try:
            collections = self.client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            print(f"Error listing collections: {e}")
            return []
    
    def get_or_create_collection(
        self,
        collection_name: str,
        metadata: Optional[Dict] = None
    ):
        """
        Get an existing collection or create a new one.
        
        Args:
            collection_name: Name of the collection
            metadata: Optional metadata for the collection
            
        Returns:
            ChromaDB collection object
        """
        try:
            return self.client.get_or_create_collection(
                name=collection_name,
                metadata=metadata or {}
            )
        except Exception as e:
            print(f"Error getting/creating collection {collection_name}: {e}")
            raise


# Singleton instance
_chroma_service = None


def get_chroma_service() -> ChromaService:
    """
    Get or create the ChromaDB service singleton.
    
    Returns:
        ChromaService instance
    """
    global _chroma_service
    if _chroma_service is None:
        _chroma_service = ChromaService()
    return _chroma_service
