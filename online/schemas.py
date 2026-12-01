"""Pydantic schemas for every structured LLM output.

These are not decoration: the validators here are the first line of the
grounding contract, and they run before any of our own verification code.

  * a citation must name a source id of the form S<n> that was actually in the
    prompt, and carry a quote long enough to be checkable;
  * an answer that claims `not_found` may not also smuggle in citations or a
    prose answer;
  * an answer that is NOT `not_found` must carry at least one citation - the
    model cannot return bare prose;
  * a metric extraction that claims `found` must carry a value, a unit and a
    source id.

Instructor re-prompts the model with the validation error when one of these
fails, so a malformed answer is repaired rather than silently accepted.
"""
from __future__ import annotations
import re

from pydantic import BaseModel, Field, field_validator, model_validator

SOURCE_ID_RE = re.compile(r"^S\d{1,3}$")


class Citation(BaseModel):
    source_id: str = Field(description="id of the source the quote comes from, e.g. 'S3'")
    quote: str = Field(description="text copied character-for-character from that source")
    supports: str = Field(default="", description="what this quote proves")

    @field_validator("source_id")
    @classmethod
    def _sid(cls, v: str) -> str:
        v = v.strip().upper()
        if not SOURCE_ID_RE.match(v):
            raise ValueError("source_id must look like 'S1', 'S2', ... and name a source from the prompt")
        return v

    @field_validator("quote")
    @classmethod
    def _quote(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 6:
            raise ValueError("quote is too short to be verifiable; copy a full phrase or table row")
        return v


class PerCompanyValue(BaseModel):
    company: str
    value: str = Field(description="the figure as printed, including its unit")
    source_id: str

    @field_validator("source_id")
    @classmethod
    def _sid(cls, v: str) -> str:
        v = v.strip().upper()
        if not SOURCE_ID_RE.match(v):
            raise ValueError("source_id must look like 'S1'")
        return v


class GroundedAnswer(BaseModel):
    """The answer contract for R2."""

    not_found: bool = Field(description="true if the SOURCES do not answer the question")
    answer: str = Field(default="", description="concise prose with [S1]-style markers")
    citations: list[Citation] = Field(default_factory=list)
    per_company: list[PerCompanyValue] = Field(
        default_factory=list, description="only for questions comparing companies"
    )
    caveats: list[str] = Field(
        default_factory=list,
        description="comparability warnings: differing units, fiscal periods, "
                    "consolidated vs standalone, differently scoped definitions",
    )

    @model_validator(mode="after")
    def _consistent(self):
        if self.not_found:
            if self.citations or self.answer.strip():
                raise ValueError(
                    "when not_found is true, 'answer' must be empty and 'citations' must be []"
                )
        else:
            if not self.citations:
                raise ValueError(
                    "an answer must cite at least one source; if you cannot cite one, "
                    "set not_found = true"
                )
            if not self.answer.strip():
                raise ValueError("'answer' is empty but not_found is false")
        return self


class MetricExtraction(BaseModel):
    """One metric, for one company, for the comparison chart (R1)."""

    found: bool
    value_as_printed: str | None = Field(
        default=None, description="the number exactly as printed, keeping digit grouping"
    )
    unit: str | None = Field(default=None, description="e.g. 'INR crore', 'INR million', 'USD mn', '%'")
    fiscal_year: str | None = Field(default=None, description="e.g. 'FY2026'")
    basis: str | None = Field(
        default=None, description="what qualifies the number: consolidated/standalone, "
                                 "voluntary/LTM, IT services only, group-wide"
    )
    source_id: str | None = None
    quote: str | None = Field(default=None, description="verbatim text containing the number")
    reason: str | None = Field(default=None, description="why it is not present, when found is false")

    @model_validator(mode="after")
    def _consistent(self):
        if self.found:
            missing = [
                f for f in ("value_as_printed", "unit", "source_id", "quote")
                if not (getattr(self, f) or "").strip()
            ]
            if missing:
                raise ValueError(f"found is true but these are missing: {missing}")
            sid = self.source_id.strip().upper()
            if not SOURCE_ID_RE.match(sid):
                raise ValueError("source_id must look like 'S1'")
            self.source_id = sid
            if not any(ch.isdigit() for ch in self.value_as_printed):
                raise ValueError("value_as_printed contains no digits")
        return self
