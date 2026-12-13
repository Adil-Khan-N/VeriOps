from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    title: str
    content: str = Field(min_length=1)
    doc_type: Literal["markdown", "code", "text"]
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)

class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    chunk_index: int = Field(ge = 0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge = 0)
    end_char: int = Field(gt = 0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_character_range(self):
        if self.end_char <= self.start_char:
            raise ValueError("end character must be greater than start_char")
        return self