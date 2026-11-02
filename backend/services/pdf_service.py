"""PDF processing service for validation, text extraction, and text chunking."""

import hashlib
import logging
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.services.config import (
    ALLOWED_EXTENSIONS,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_SIZE_BYTES,
    PDF_MAGIC_BYTES,
)

logger = logging.getLogger(__name__)


class PDFValidationException(Exception):
    """Custom exception raised when PDF validation fails."""
    pass


class PDFService:
    """Handles PDF validation, extraction, and chunking with metadata."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            is_separator_regex=False,
        )

    @staticmethod
    def validate_file(
        filename: str,
        content: bytes,
        max_size: int = MAX_UPLOAD_SIZE_BYTES,
    ) -> None:
        """
        Validate PDF file extension, size, and magic bytes header.
        Raises PDFValidationException if validation fails.
        """
        path = Path(filename)
        # 1. Extension validation
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise PDFValidationException(
                f"Invalid file extension '{path.suffix}'. Only .pdf files are accepted."
            )

        # 2. File size validation
        size = len(content)
        if size == 0:
            raise PDFValidationException("The uploaded file is empty (0 bytes).")
        if size > max_size:
            max_mb = max_size / (1024 * 1024)
            size_mb = size / (1024 * 1024)
            raise PDFValidationException(
                f"File size ({size_mb:.2f} MB) exceeds maximum allowed size of {max_mb:.0f} MB."
            )

        # 3. PDF signature validation (%PDF-)
        if not content.startswith(PDF_MAGIC_BYTES):
            raise PDFValidationException(
                "Invalid PDF signature. The file header does not match a valid PDF document."
            )

    @staticmethod
    def compute_sha256(content: bytes) -> str:
        """Compute SHA-256 hexadecimal hash for byte content."""
        return hashlib.sha256(content).hexdigest()

    def load_and_split_pdf(
        self,
        file_path: Path,
        document_id: str,
        filename: str,
    ) -> tuple[list[Document], int]:
        """
        Load pages from a PDF file using PyPDFLoader, split into chunks,
        and attach uniform metadata.

        Returns:
            tuple: (chunks: list[Document], total_pages: int)
        """
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file does not exist at path: {file_path}")

        logger.info(f"Loading PDF from {file_path} for document_id {document_id}")
        loader = PyPDFLoader(str(file_path))
        raw_pages = loader.load()

        total_pages = len(raw_pages)
        if total_pages == 0:
            logger.warning(f"No pages extracted from {filename}")
            return [], 0

        # Split document pages into chunks while preserving and standardizing metadata
        chunks: list[Document] = []
        for raw_page in raw_pages:
            # PyPDFLoader provides 0-indexed page in metadata["page"]
            raw_page_idx = raw_page.metadata.get("page", 0)
            page_number = int(raw_page_idx) + 1  # 1-indexed for human-friendly citations

            # Split individual page text
            page_chunks = self.text_splitter.split_text(raw_page.page_content)
            for chunk_idx, chunk_text in enumerate(page_chunks):
                clean_text = chunk_text.strip()
                if not clean_text:
                    continue

                chunk_doc = Document(
                    page_content=clean_text,
                    metadata={
                        "document_id": document_id,
                        "filename": filename,
                        "source": filename,
                        "page": page_number,
                        "chunk_index": chunk_idx,
                    },
                )
                chunks.append(chunk_doc)

        logger.info(
            f"Successfully processed {filename}: {total_pages} pages split into {len(chunks)} chunks"
        )
        return chunks, total_pages

    @staticmethod
    def extract_sample_text(chunks: list[Document], max_chars: int = 4000) -> str:
        """Extract a representative text sample from chunks for question generation."""
        if not chunks:
            return ""
        sampled_parts: list[str] = []
        current_len = 0
        for doc in chunks:
            part = doc.page_content.strip()
            if part:
                sampled_parts.append(part)
                current_len += len(part)
                if current_len >= max_chars:
                    break
        return "\n\n".join(sampled_parts)[:max_chars]


# Singleton instance for application-wide use
pdf_service = PDFService()
