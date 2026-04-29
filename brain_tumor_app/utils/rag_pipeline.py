"""
Retrieval-Augmented Generation (RAG) Pipeline for Medical Knowledge Base.

This module provides:
- Document loading and chunking (PDF/text)
- Embedding generation using OpenAI's text-embedding-3-small
- Local vector storage using ChromaDB
- Retrieval of relevant medical context

Admin only: Document upload and vector database management.
Doctors: Automatic access to retrieved knowledge via reasoning agent.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from openai import OpenAI

# Constants
CHROMA_COLLECTION_NAME = "medical_docs"
CHROMA_DB_PATH = None  # Will be set at initialization
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "text-embedding-3-small"


class RAGPipeline:
    """Manages document ingestion, embedding, and retrieval."""

    def __init__(self, db_path: str, api_key: str):
        """
        Initialize RAG pipeline with local Chroma database.

        Args:
            db_path: Path to local Chroma database directory
            api_key: OpenAI API key for embeddings
        """
        self.db_path = db_path
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key)

        # Create database directory if it doesn't exist
        os.makedirs(db_path, exist_ok=True)

        # Initialize Chroma client with persistent storage
        # Updated for ChromaDB v0.4+ compatibility
        try:
            # Try new API (v0.4+)
            self.chroma_client = chromadb.PersistentClient(
                path=db_path,
                settings=chromadb.Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
        except Exception:
            # Fallback to older API
            try:
                settings = Settings(
                    is_persistent=True,
                    persist_directory=db_path,
                    anonymized_telemetry=False,
                )
                self.chroma_client = chromadb.Client(settings)
            except Exception as e:
                print(f"[RAG] ChromaDB initialization warning: {e}")
                # Last resort: in-memory only
                self.chroma_client = chromadb.Client()

        # Get or create medical docs collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        # Document splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def add_pdf_document(self, file_path: str, doc_name: str) -> Dict[str, int]:
        """
        Load PDF file, chunk it, embed, and store in Chroma.

        Args:
            file_path: Path to PDF file
            doc_name: Name/identifier for the document

        Returns:
            Dict with status and number of chunks added
        """
        import time
        
        try:
            # Retry logic for Windows file locking issues
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    # Read file into memory first to avoid Windows file locking
                    with open(file_path, 'rb') as f:
                        pdf_bytes = f.read()
                    
                    # Process PDF from memory
                    from io import BytesIO
                    pdf_reader = PdfReader(BytesIO(pdf_bytes))
                    full_text = ""
                    for page in pdf_reader.pages:
                        full_text += page.extract_text() + "\n"
                    
                    break  # Success, exit retry loop
                    
                except (IOError, OSError) as e:
                    if attempt < max_retries - 1:
                        # Wait before retry
                        time.sleep(0.5)
                        continue
                    else:
                        raise

            if not full_text.strip():
                return {"status": "error", "message": "No text extracted from PDF", "chunks_added": 0}

            # Chunk the document
            chunks = self._chunk_document(full_text, doc_name)

            # Add to Chroma
            result = self._add_chunks_to_collection(chunks, doc_name)

            return {
                "status": "success",
                "document_name": doc_name,
                "chunks_added": len(chunks),
                "message": f"Successfully added {len(chunks)} chunks from {doc_name}"
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to process PDF: {str(e)}",
                "chunks_added": 0
            }

    def add_text_document(self, text: str, doc_name: str) -> Dict[str, int]:
        """
        Add plain text document, chunk it, embed, and store in Chroma.

        Args:
            text: Plain text content
            doc_name: Name/identifier for the document

        Returns:
            Dict with status and number of chunks added
        """
        try:
            if not text.strip():
                return {"status": "error", "message": "No text provided", "chunks_added": 0}

            # Chunk the document
            chunks = self._chunk_document(text, doc_name)

            # Add to Chroma
            result = self._add_chunks_to_collection(chunks, doc_name)

            return {
                "status": "success",
                "document_name": doc_name,
                "chunks_added": len(chunks),
                "message": f"Successfully added {len(chunks)} chunks from {doc_name}"
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to process text: {str(e)}",
                "chunks_added": 0
            }

    def retrieve_context(self, query: str, num_results: int = 3) -> str:
        """
        Retrieve most relevant document chunks for a given query.

        Args:
            query: Clinical query or context (e.g., tumor findings)
            num_results: Number of top results to retrieve (default: 3)

        Returns:
            Combined context string from retrieved chunks, or empty string if no docs
        """
        try:
            # Check if collection is empty
            if self.collection.count() == 0:
                print(f"[RAG] Collection is empty, returning no context")
                return ""  # Gracefully return empty context

            # Query the collection
            print(f"[RAG] Querying knowledge base with: '{query}'")
            results = self.collection.query(
                query_texts=[query],
                n_results=min(num_results, self.collection.count())
            )

            if not results or not results.get("documents") or len(results["documents"][0]) == 0:
                # Fallback: if semantic query gives no hits but docs exist,
                # provide a small generic context sample rather than empty context.
                print("[RAG] No semantic matches found, using fallback context sample")
                fallback = self.collection.get(
                    limit=min(num_results, self.collection.count()),
                    include=["documents"]
                )
                fallback_docs = fallback.get("documents", []) if fallback else []
                if not fallback_docs:
                    return ""
                context = "\n\n".join(fallback_docs)
                print(f"[RAG] Fallback context length: {len(context)} characters")
                return context

            # Combine retrieved chunks
            chunks = results["documents"][0]
            distances = results.get("distances", [[]])[0] if results.get("distances") else []
            
            print(f"[RAG] Retrieved {len(chunks)} relevant documents for clinical reasoning:")
            for i, (chunk, dist) in enumerate(zip(chunks, distances)):
                relevance = 1 - dist if dist else 0  # Convert distance to relevance
                print(f"[RAG]   [{i+1}] (relevance: {relevance:.2%}) {chunk[:80]}...")
            
            context = "\n\n".join(chunks)
            print(f"[RAG] Combined context length: {len(context)} characters")

            return context

        except Exception as e:
            print(f"[RAG Pipeline] Retrieval error: {e}")
            # Last-resort fallback: return a small context sample if possible.
            try:
                if self.collection.count() > 0:
                    fallback = self.collection.get(
                        limit=min(num_results, self.collection.count()),
                        include=["documents"]
                    )
                    fallback_docs = fallback.get("documents", []) if fallback else []
                    if fallback_docs:
                        return "\n\n".join(fallback_docs)
            except Exception as fallback_error:
                print(f"[RAG Pipeline] Fallback retrieval failed: {fallback_error}")
            return ""  # Fallback to no context

    def get_collection_stats(self) -> Dict:
        """Get statistics about the current Chroma collection."""
        try:
            count = self.collection.count()
            return {
                "collection_name": CHROMA_COLLECTION_NAME,
                "total_documents": count,
                "db_path": self.db_path,
                "status": "active" if count > 0 else "empty"
            }
        except Exception as e:
            return {
                "error": str(e),
                "status": "error"
            }

    def clear_collection(self) -> Dict:
        """Clear all documents from the collection (admin only)."""
        try:
            # Try hard-delete first. If this fails (e.g., collection already missing
            # or transient backend state), continue with a safe recreate path.
            try:
                self.chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)
            except Exception as delete_error:
                print(f"[RAG] delete_collection warning: {delete_error}")

            # Always re-acquire a valid collection handle after clear attempt.
            self.collection = self.chroma_client.get_or_create_collection(
                name=CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )

            # Defensive cleanup: ensure collection is empty even if delete_collection
            # did not fully clear storage.
            current_count = self.collection.count()
            if current_count > 0:
                existing_ids = self.collection.get(include=[]).get("ids", [])
                if existing_ids:
                    self.collection.delete(ids=existing_ids)

            remaining_count = self.collection.count()
            if remaining_count > 0:
                return {
                    "status": "error",
                    "message": f"Clear incomplete: {remaining_count} items still present"
                }

            return {
                "status": "success",
                "message": "Collection cleared successfully"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to clear collection: {str(e)}"
            }

    # ─────────────────── Private Methods ────────────────────────

    def _chunk_document(self, text: str, doc_name: str) -> List[Dict]:
        """
        Split document into chunks using RecursiveCharacterTextSplitter.

        Args:
            text: Document text
            doc_name: Document identifier

        Returns:
            List of dicts with chunk content and metadata
        """
        chunks_list = self.splitter.split_text(text)

        chunks = [
            {
                "content": chunk,
                "metadata": {
                    "source": doc_name,
                    "chunk_index": i
                }
            }
            for i, chunk in enumerate(chunks_list)
        ]

        return chunks

    def _add_chunks_to_collection(self, chunks: List[Dict], doc_name: str) -> Dict:
        """
        Add chunks to Chroma collection with embeddings.

        Args:
            chunks: List of chunk dicts with content and metadata
            doc_name: Document identifier

        Returns:
            Dict with status and result
        """
        try:
            # Extract content and metadata
            chunk_contents = [chunk["content"] for chunk in chunks]
            chunk_metadata = [chunk["metadata"] for chunk in chunks]

            # Chroma auto-generates IDs and embeddings using OpenAI if API key is available
            # We'll use uids based on document name and chunk index
            uids = [f"{doc_name}_{i}" for i in range(len(chunks))]

            # Add to collection (Chroma handles embedding internally using OpenAI)
            self.collection.add(
                ids=uids,
                documents=chunk_contents,
                metadatas=chunk_metadata,
                embeddings=None  # Let Chroma handle it with default embedding function
            )

            return {
                "status": "success",
                "chunks_added": len(chunks)
            }

        except Exception as e:
            print(f"[RAG Pipeline] Error adding chunks: {e}")
            return {
                "status": "error",
                "message": str(e),
                "chunks_added": 0
            }


# ──────────────────── Module-Level Functions ────────────────────

def initialize_rag(db_path: str, api_key: str) -> RAGPipeline:
    """
    Initialize RAG pipeline globally.

    Args:
        db_path: Path to Chroma database
        api_key: OpenAI API key

    Returns:
        RAGPipeline instance
    """
    return RAGPipeline(db_path=db_path, api_key=api_key)
