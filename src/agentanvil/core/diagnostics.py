"""What a static check of a contract reports: a `Diagnostic` per problem, at one of three levels."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class DiagnosticLevel(StrEnum):
    FATAL = "fatal"
    WARNING = "warning"
    INFO = "info"


class Diagnostic(BaseModel):
    level: DiagnosticLevel
    check: str  # e.g. "tool_contradiction"
    message: str
    refs: list[str] = Field(default_factory=list)  # ids of the policies, tasks, tools or limits

    def __str__(self) -> str:
        refs = ", ".join(r.encode("unicode_escape").decode() for r in self.refs)
        return f"[{self.level}] {self.check}: {self.message}" + (f" ({refs})" if refs else "")


class ContractDiagnostics(BaseModel):
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def fatal(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.level is DiagnosticLevel.FATAL]

    @property
    def has_fatal(self) -> bool:
        return bool(self.fatal)


def say(level: DiagnosticLevel, check: str, message: str, *refs: str) -> Diagnostic:
    return Diagnostic(level=level, check=check, message=message, refs=list(refs))
