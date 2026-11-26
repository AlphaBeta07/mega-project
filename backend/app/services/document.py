import os
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import fitz  # PyMuPDF
import docx  # python-docx
from pptx import Presentation  # python-pptx

class BaseProcessor(ABC):
    """
    Abstract interface for document parsers.
    Processes files and returns content chunked by logical pages or locations.
    """
    @abstractmethod
    def extract_text_with_metadata(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extract text from file.
        Returns a list of dicts:
        [
           {
              "page_number": int (1-indexed page/slide/location),
              "text": str,
              "location_metadata": dict (extra locations like paragraph index)
           }
        ]
        """
        pass


class PDFProcessor(BaseProcessor):
    def extract_text_with_metadata(self, file_path: str) -> List[Dict[str, Any]]:
        results = []
        # Open PDF via PyMuPDF
        doc = fitz.open(file_path)
        
        for i in range(len(doc)):
            page = doc[i]
            page_text = page.get_text()
            results.append({
                "page_number": i + 1,
                "text": page_text,
                "location_metadata": {"fitz_page_index": i}
            })
            
        doc.close()
        return results


class DOCXProcessor(BaseProcessor):
    def extract_text_with_metadata(self, file_path: str) -> List[Dict[str, Any]]:
        results = []
        # Load Word document
        doc = docx.Document(file_path)
        
        # Iterate paragraphs
        for idx, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if text:
                # Word docs don't have hard-coded pages easily visible in raw text.
                # We map paragraph indices as logical locations (using 1 paragraph index mapping as 1-indexed pagination).
                results.append({
                    "page_number": idx + 1,
                    "text": text,
                    "location_metadata": {"paragraph_index": idx}
                })
        return results


class PPTXProcessor(BaseProcessor):
    def extract_text_with_metadata(self, file_path: str) -> List[Dict[str, Any]]:
        results = []
        # Load PowerPoint document
        prs = Presentation(file_path)
        
        # Iterate slides
        for idx, slide in enumerate(prs.slides):
            slide_texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_texts.append(shape.text.strip())
            
            combined_text = "\n".join(slide_texts)
            if combined_text:
                results.append({
                    "page_number": idx + 1,
                    "text": combined_text,
                    "location_metadata": {"slide_index": idx}
                })
        return results


class DocumentProcessorFactory:
    """
    Factory to select the appropriate parser based on file extension.
    """
    @staticmethod
    def get_processor(filename: str) -> BaseProcessor:
        _, ext = os.path.splitext(filename.lower())
        if ext == ".pdf":
            return PDFProcessor()
        elif ext == ".docx":
            return DOCXProcessor()
        elif ext in [".pptx", ".ppt"]:
            return PPTXProcessor()
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
