"""JSON-based document registry service for tracking uploaded documents and metadata."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from backend.services.config import REGISTRY_FILE

logger = logging.getLogger(__name__)


class RegistryService:
    """Manages persistence and retrieval of document registry metadata."""

    def __init__(self, registry_path: Path = REGISTRY_FILE) -> None:
        self.registry_path = registry_path
        self._lock = RLock()
        self._ensure_registry_exists()

    def _ensure_registry_exists(self) -> None:
        """Create an empty registry file if it does not already exist."""
        with self._lock:
            if not self.registry_path.exists():
                self.registry_path.parent.mkdir(parents=True, exist_ok=True)
                self._save_raw_data({"documents": []})

    def _load_raw_data(self) -> dict[str, Any]:
        """Read and parse the registry file safely."""
        if not self.registry_path.exists():
            return {"documents": []}
        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    return {"documents": []}
                return json.loads(content)
        except Exception as e:
            logger.error(f"Error reading registry file {self.registry_path}: {e}")
            return {"documents": []}

    def _save_raw_data(self, data: dict[str, Any]) -> None:
        """Save data dictionary to the registry file atomically."""
        temp_file = self.registry_path.with_suffix(".tmp")
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_file.replace(self.registry_path)
        except Exception as e:
            logger.error(f"Error saving registry file {self.registry_path}: {e}")
            if temp_file.exists():
                temp_file.unlink(missing_ok=True)
            raise

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all registered documents sorted by upload time (most recent first)."""
        with self._lock:
            data = self._load_raw_data()
            docs = data.get("documents", [])
            # Sort descending by upload timestamp
            return sorted(
                docs,
                key=lambda doc: doc.get("upload_timestamp", ""),
                reverse=True,
            )

    def get_document(self, document_id: str) -> Optional[dict[str, Any]]:
        """Find and return a document by its document_id."""
        with self._lock:
            data = self._load_raw_data()
            for doc in data.get("documents", []):
                if doc.get("document_id") == document_id:
                    return doc
            return None

    def find_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        """Find an existing document with the identical SHA-256 hash."""
        with self._lock:
            data = self._load_raw_data()
            for doc in data.get("documents", []):
                if doc.get("file_hash") == file_hash:
                    return doc
            return None

    def add_document(
        self,
        document_id: str,
        filename: str,
        file_hash: str,
        file_size: int,
        chunk_count: int,
        page_count: int = 0,
        suggested_questions: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Add a new document record to the registry."""
        record: dict[str, Any] = {
            "document_id": document_id,
            "filename": filename,
            "file_hash": file_hash,
            "file_size": file_size,
            "chunk_count": chunk_count,
            "page_count": page_count,
            "upload_timestamp": datetime.now(timezone.utc).isoformat(),
            "suggested_questions": suggested_questions or [],
        }

        with self._lock:
            data = self._load_raw_data()
            documents = data.setdefault("documents", [])
            # Remove any previous record with the same document_id
            documents = [d for d in documents if d.get("document_id") != document_id]
            documents.append(record)
            data["documents"] = documents
            self._save_raw_data(data)

        return record

    def delete_document(self, document_id: str) -> bool:
        """Remove a document record from the registry by its document_id."""
        with self._lock:
            data = self._load_raw_data()
            documents = data.get("documents", [])
            initial_count = len(documents)
            documents = [d for d in documents if d.get("document_id") != document_id]

            if len(documents) < initial_count:
                data["documents"] = documents
                self._save_raw_data(data)
                return True
            return False


# Singleton instance for application-wide use
registry_service = RegistryService()
