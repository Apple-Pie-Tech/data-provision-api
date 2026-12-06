from pydantic import BaseModel, ConfigDict, Field


class UniversePoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    audio_url: str | None = None
    is_synthetic: bool = False
    is_central: bool = False


class UniverseEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    target_id: str


class UniverseResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    points: list[UniversePoint] = Field(default_factory=list)
    edges: list[UniverseEdge] = Field(default_factory=list)
    # Counted over every stored record, including chunks labeling has not
    # clustered yet, so a user with an empty map can still see they have
    # memories. Additive: older clients ignore them.
    memory_count: int = Field(default=0, ge=0)
    topic_count: int = Field(default=0, ge=0)


__all__ = ["UniverseEdge", "UniversePoint", "UniverseResponse"]
