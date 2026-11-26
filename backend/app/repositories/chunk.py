from sqlalchemy.orm import Session
from typing import List, Tuple
from app.repositories.base import CRUDBase
from app.models.chunk import Chunk

class CRUDChunk(CRUDBase[Chunk]):
    """
    Chunk Repository implementing database transactions for parsed document text segments.
    """
    def create_batch(self, db: Session, *, chunks_in: List[dict]) -> List[Chunk]:
        """
        Bulk writes chunk instances into PostgreSQL database for efficiency.
        """
        db_objs = [self.model(**c) for c in chunks_in]
        db.add_all(db_objs)
        db.commit()
        return db_objs

    def get_by_source(self, db: Session, *, source_id: str) -> List[Chunk]:
        """
        Lists all persistent text segments mapped to a specific source ID.
        """
        return (
            db.query(self.model)
            .filter(self.model.source_id == source_id)
            .order_by(self.model.chunk_index.asc())
            .all()
        )

    def search_similarity(
        self, db: Session, *, notebook_id: str, query_vector: List[float], top_k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """
        Queries chunks related to the notebook and ranks them by cosine similarity.
        Restricted to the selected notebook to enforce security boundaries.
        Returns a list of (Chunk, similarity_score) tuples.
        """
        from app.models.source import Source
        
        # 1. Detect SQL engine dialect
        dialect_name = db.bind.dialect.name
        
        if dialect_name == "postgresql":
            # Real pgvector similarity search
            # Cosine distance ranges from 0 to 2 (0 = identical, 2 = opposite).
            # Similarity score = 1 - Cosine Distance.
            distance_expr = self.model.embedding.cosine_distance(query_vector)
            
            results = (
                db.query(self.model, (1.0 - distance_expr).label("similarity"))
                .join(Source, Source.id == self.model.source_id)
                .filter(Source.notebook_id == notebook_id, self.model.embedding != None)
                .order_by(distance_expr.asc())
                .limit(top_k)
                .all()
            )
            return [(item[0], float(item[1])) for item in results]
            
        else:
            # SQLite offline fallback: calculate similarity in-memory
            # Fetch all chunks that belong to the active notebook and have embeddings
            results = (
                db.query(self.model)
                .join(Source, Source.id == self.model.source_id)
                .filter(Source.notebook_id == notebook_id, self.model.embedding != None)
                .all()
            )
            
            import math
            scored_chunks = []
            
            for chunk in results:
                vec = chunk.embedding  # Deserialized float array
                if not vec:
                    continue
                # Calculate cosine similarity
                dot_product = sum(a * b for a, b in zip(vec, query_vector))
                norm_a = math.sqrt(sum(a * a for a in vec))
                norm_b = math.sqrt(sum(b * b for b in query_vector))
                if norm_a == 0.0 or norm_b == 0.0:
                    score = 0.0
                else:
                    score = dot_product / (norm_a * norm_b)
                scored_chunks.append((chunk, score))
                
            # Sort by score descending and slice top_k
            scored_chunks.sort(key=lambda x: x[1], reverse=True)
            return scored_chunks[:top_k]

chunk_repo = CRUDChunk(Chunk)
