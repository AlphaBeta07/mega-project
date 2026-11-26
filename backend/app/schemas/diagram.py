from pydantic import BaseModel, field_validator, model_validator
from typing import List, Optional, Dict, Any

class DiagramNode(BaseModel):
    id: str
    label: str
    type: str # concept, process, decision, example, category
    description: Optional[str] = None

    @field_validator("type")
    @classmethod
    def validate_node_type(cls, v: str) -> str:
        allowed = {"concept", "process", "decision", "example", "category"}
        if v.lower() not in allowed:
            raise ValueError(f"Node type '{v}' must be one of {allowed}")
        return v.lower()


class DiagramEdge(BaseModel):
    source: str
    target: str
    label: Optional[str] = None


class DiagramSchema(BaseModel):
    title: str
    diagram_type: str # FLOWCHART, CONCEPT_MAP
    nodes: List[DiagramNode]
    edges: List[DiagramEdge]

    @field_validator("diagram_type")
    @classmethod
    def validate_diagram_type(cls, v: str) -> str:
        allowed = {"FLOWCHART", "CONCEPT_MAP"}
        if v.upper() not in allowed:
            raise ValueError(f"Diagram type '{v}' must be one of {allowed}")
        return v.upper()

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> "DiagramSchema":
        nodes = self.nodes
        edges = self.edges

        # 1. Limit validations
        if len(nodes) > 40:
            raise ValueError("Diagram exceeds maximum limit of 40 nodes.")
        if len(edges) > 60:
            raise ValueError("Diagram exceeds maximum limit of 60 edges.")

        # 2. Node uniqueness
        node_ids = {n.id for n in nodes}
        if len(node_ids) != len(nodes):
            raise ValueError("Duplicate node IDs found in generated diagram.")

        # 3. Edge references validity
        for idx, edge in enumerate(edges):
            if edge.source not in node_ids:
                raise ValueError(f"Edge {idx} references undefined source node '{edge.source}'.")
            if edge.target not in node_ids:
                raise ValueError(f"Edge {idx} references undefined target node '{edge.target}'.")

        return self


class DiagramGenerateRequest(BaseModel):
    notebook_id: str
    source_id: Optional[str] = None
    diagram_type: str # FLOWCHART, CONCEPT_MAP
    topic: Optional[str] = None
    language: Optional[str] = "en"

    @model_validator(mode="after")
    def validate_request_bounds(self) -> "DiagramGenerateRequest":
        if self.topic and len(self.topic) > 100:
            raise ValueError("Diagram topic input exceeds 100 characters.")
        return self
