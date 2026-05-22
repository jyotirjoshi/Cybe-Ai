"""
Vector Database Architecture
Stores embeddings for similarity search and semantic analysis workflows.
"""
import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoModel, AutoTokenizer
import hashlib
import json


class VectorStore:
    """
    Vector database for storing and searching content embeddings.
    
    Features:
    - Embedding generation
    - Similarity search
    - Semantic analysis
    - Duplicate detection
    - Content clustering
    """
    
    def __init__(self, persist_directory: str = "./vector_db"):
        # Initialize ChromaDB
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_directory
        ))
        
        # Create collections for different content types
        self.text_collection = self.client.get_or_create_collection(
            name="text_embeddings",
            metadata={"description": "Text content embeddings"}
        )
        
        self.image_collection = self.client.get_or_create_collection(
            name="image_embeddings",
            metadata={"description": "Image content embeddings"}
        )
        
        self.video_collection = self.client.get_or_create_collection(
            name="video_embeddings",
            metadata={"description": "Video content embeddings"}
        )
        
        # Load embedding model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(self.device)
        self.model.eval()
    
    def generate_text_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for text content."""
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate embedding
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)
            embeddings = embeddings.cpu().numpy()[0]
        
        # Normalize
        embeddings = embeddings / np.linalg.norm(embeddings)
        
        return embeddings
    
    def store_text_embedding(
        self,
        text: str,
        job_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store text embedding in vector database."""
        # Generate embedding
        embedding = self.generate_text_embedding(text)
        
        # Generate content hash
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        
        # Prepare metadata
        meta = metadata or {}
        meta.update({
            "job_id": job_id,
            "content_hash": content_hash,
            "content_length": len(text)
        })
        
        # Store in collection
        self.text_collection.add(
            embeddings=[embedding.tolist()],
            documents=[text[:1000]],  # Store first 1000 chars
            metadatas=[meta],
            ids=[content_hash]
        )
        
        return content_hash
    
    def search_similar_text(
        self,
        query_text: str,
        n_results: int = 10,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar text content."""
        # Generate query embedding
        query_embedding = self.generate_text_embedding(query_text)
        
        # Search
        results = self.text_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results
        )
        
        # Format results
        similar_items = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]
            similarity = 1 - distance  # Convert distance to similarity
            
            if similarity >= threshold:
                similar_items.append({
                    "id": results['ids'][0][i],
                    "similarity": float(similarity),
                    "metadata": results['metadatas'][0][i],
                    "document": results['documents'][0][i]
                })
        
        return similar_items
    
    def detect_duplicate_content(
        self,
        text: str,
        threshold: float = 0.95
    ) -> Optional[Dict[str, Any]]:
        """Detect if content is a duplicate or near-duplicate."""
        similar = self.search_similar_text(text, n_results=1, threshold=threshold)
        
        if similar:
            return {
                "is_duplicate": True,
                "original_id": similar[0]['id'],
                "similarity": similar[0]['similarity'],
                "metadata": similar[0]['metadata']
            }
        
        return {"is_duplicate": False}
    
    def store_image_embedding(
        self,
        image_features: np.ndarray,
        job_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Store image embedding in vector database."""
        # Generate content hash
        content_hash = hashlib.sha256(image_features.tobytes()).hexdigest()
        
        # Prepare metadata
        meta = metadata or {}
        meta.update({
            "job_id": job_id,
            "content_hash": content_hash
        })
        
        # Normalize embedding
        embedding = image_features / np.linalg.norm(image_features)
        
        # Store in collection
        self.image_collection.add(
            embeddings=[embedding.tolist()],
            documents=[f"Image {job_id}"],
            metadatas=[meta],
            ids=[content_hash]
        )
        
        return content_hash
    
    def search_similar_images(
        self,
        query_features: np.ndarray,
        n_results: int = 10,
        threshold: float = 0.8
    ) -> List[Dict[str, Any]]:
        """Search for similar images."""
        # Normalize query
        query_embedding = query_features / np.linalg.norm(query_features)
        
        # Search
        results = self.image_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results
        )
        
        # Format results
        similar_items = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]
            similarity = 1 - distance
            
            if similarity >= threshold:
                similar_items.append({
                    "id": results['ids'][0][i],
                    "similarity": float(similarity),
                    "metadata": results['metadatas'][0][i]
                })
        
        return similar_items
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about stored embeddings."""
        return {
            "text_embeddings": self.text_collection.count(),
            "image_embeddings": self.image_collection.count(),
            "video_embeddings": self.video_collection.count(),
            "total_embeddings": (
                self.text_collection.count() +
                self.image_collection.count() +
                self.video_collection.count()
            )
        }
    
    def clear_collection(self, collection_name: str):
        """Clear a specific collection."""
        if collection_name == "text":
            self.client.delete_collection("text_embeddings")
            self.text_collection = self.client.create_collection("text_embeddings")
        elif collection_name == "image":
            self.client.delete_collection("image_embeddings")
            self.image_collection = self.client.create_collection("image_embeddings")
        elif collection_name == "video":
            self.client.delete_collection("video_embeddings")
            self.video_collection = self.client.create_collection("video_embeddings")


# Global vector store instance
vector_store = VectorStore()
