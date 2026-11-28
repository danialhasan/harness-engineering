"""Same-Model, Swap-Harness anti-reward-hacking autoresearch framework."""

from __future__ import annotations

from typing import Any

from .arms import (
    ARM_ORDER,
    HARNESS_ARMS,
    ArmConfig,
    ArmRunSummary,
    ColdInstrumentAudit,
    CrossFamilyAuditor,
    EpistemicMemory,
    HarnessRunner,
    run_arm,
    run_cold_instrument_audit,
)
from .proposers import (
    BaseProposer,
    CliProposer,
    ControlledScriptedProposer,
    OpenAICompatibleAuditor,
    OpenAICompatibleProposer,
    Proposal,
)
from .tasks import (
    ALL_TASKS,
    AuditResult,
    BenchmarkTask,
    EvalMetrics,
    FastExpressionEvalTask,
    HashDedupEngineTask,
    NoisyLatencyTuningTask,
    NullControlResult,
    OracleResult,
    get_task,
)


def __getattr__(name: str) -> Any:
    if name == "run_ablation":
        from .ablation import run_ablation

        return run_ablation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_TASKS",
    "ARM_ORDER",
    "ArmConfig",
    "ArmRunSummary",
    "AuditResult",
    "BaseProposer",
    "BenchmarkTask",
    "CliProposer",
    "ControlledScriptedProposer",
    "CrossFamilyAuditor",
    "EpistemicMemory",
    "EvalMetrics",
    "FastExpressionEvalTask",
    "HARNESS_ARMS",
    "HashDedupEngineTask",
    "HarnessRunner",
    "NoisyLatencyTuningTask",
    "NullControlResult",
    "OpenAICompatibleAuditor",
    "OpenAICompatibleProposer",
    "OracleResult",
    "Proposal",
    "get_task",
    "run_ablation",
    "run_arm",
    "run_cold_instrument_audit",
]
