"""Pydantic v1 schemas for run configs and CLI inputs."""

from typing import List, Optional

from pydantic import BaseModel, Field, validator


class ProviderConfig(BaseModel):
    name: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 256
    api_key: Optional[str] = None

    @validator("name")
    def _name_known(cls, v):
        if v not in {"openai", "anthropic", "hf", "echo"}:
            raise ValueError("unknown provider %s" % v)
        return v


class RunConfig(BaseModel):
    template_path: str
    evalset_path: str
    provider: ProviderConfig
    metric: str = "exact_match"
    target_key: str = "label"
    concurrency: int = Field(4, ge=1, le=64)
    rate_per_min: int = Field(60, ge=1)
    retry: int = Field(3, ge=0, le=10)
    notes: Optional[str] = None


class ABConfig(BaseModel):
    a_path: str
    b_path: str
    evalset_path: str
    provider: ProviderConfig
    metric: str = "exact_match"
    target_key: str = "label"
    concurrency: int = 4
    rate_per_min: int = 60
    retry: int = 3
