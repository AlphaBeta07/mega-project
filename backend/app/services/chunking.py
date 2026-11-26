from typing import List, Dict, Any
from app.core.config import settings

class ChunkingService:
    """
    Core chunking processor splitting text blocks into manageable overlapping segments
    while maintaining document coordinate indicators.
    """
    @staticmethod
    def chunk_document(
        extracted_blocks: List[Dict[str, Any]],
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP
    ) -> List[Dict[str, Any]]:
        """
        Splits page-by-page content into character-based text slices.
        Preserves reference page/paragraph/slide mappings for RAG citations.
        """
        chunks = []
        chunk_seq_idx = 0
        
        for block in extracted_blocks:
            page_num = block["page_number"]
            text = block["text"].strip()
            loc_meta = block["location_metadata"]
            
            if not text:
                continue
                
            # If block text fits in single chunk, write it directly
            if len(text) <= chunk_size:
                chunks.append({
                    "chunk_index": chunk_seq_idx,
                    "text": text,
                    "page_number": page_num,
                    "location_metadata": loc_meta
                })
                chunk_seq_idx += 1
                continue
                
            # Otherwise split the block into overlapping character segments
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                segment_text = text[start:end].strip()
                if segment_text:
                    chunks.append({
                        "chunk_index": chunk_seq_idx,
                        "text": segment_text,
                        "page_number": page_num,
                        "location_metadata": {**loc_meta, "character_slice_start": start}
                    })
                    chunk_seq_idx += 1
                start += chunk_size - chunk_overlap
                
        return chunks
