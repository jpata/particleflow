"""Resolve a fixed microbatch from a task's effective batch and its devices."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

GIB = 2**30


@dataclass(frozen=True)
class BatchDevice:
    name: str
    backend: str
    memory_bytes: int


class GPURequirement(BaseModel):
    """Hardware description checked against the devices assigned to a fixed layout."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["cuda", "rocm"] | None = None
    name_contains: str | None = Field(default=None, min_length=1)
    min_vram_gib: PositiveFloat | None = None

    def matches(self, device):
        return (
            (self.backend is None or self.backend == device.backend)
            and (self.name_contains is None or self.name_contains.casefold() in device.name.casefold())
            and (self.min_vram_gib is None or device.memory_bytes >= self.min_vram_gib * GIB)
        )


class DeviceMicrobatchRule(GPURequirement):
    size: PositiveInt

    @model_validator(mode="after")
    def require_selector(self):
        if self.backend is None and self.name_contains is None and self.min_vram_gib is None:
            raise ValueError("A microbatch device rule must have an explicit GPU selector")
        return self


class DeviceMicrobatchPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hard_limit: PositiveInt | None = None
    rules: list[DeviceMicrobatchRule] = Field(min_length=1)

    def match(self, device):
        for index, rule in enumerate(self.rules):
            if rule.matches(device):
                return rule.size, f"rule {index + 1}"
        return None


def microbatch_plan(effective_multiplier, largest_dataset_batch, cap):
    """Choose the largest fixed microbatch that divides every effective rank batch."""
    if cap < 1:
        raise ValueError("microbatch_size_per_gpu must be positive")
    max_multiplier = cap // largest_dataset_batch
    if max_multiplier < 1:
        raise ValueError(f"microbatch_size_per_gpu={cap} is below the largest dataset batch_size={largest_dataset_batch}")
    for rounds in range((effective_multiplier + max_multiplier - 1) // max_multiplier, effective_multiplier + 1):
        if effective_multiplier % rounds == 0:
            return effective_multiplier // rounds, rounds
