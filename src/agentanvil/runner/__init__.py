"""Runner abstraction — executes the agent under test inside a controlled sandbox.

`SubprocessRunner` ships in 0.1.x. `DockerRunner` is planned for 0.2.0 (#7)
and a `K8sRunner` for a later release. All of them implement the same `Runner`
ABC so higher layers swap them transparently. `build_input` and `parse_output`
encode a scenario for the agent and decode what it answers (`protocol.py`).
"""

from agentanvil.runner.base import Runner, RunnerResult
from agentanvil.runner.protocol import AgentOutput, build_input, parse_output
from agentanvil.runner.subprocess import SubprocessRunner

__all__ = [
    "AgentOutput",
    "Runner",
    "RunnerResult",
    "SubprocessRunner",
    "build_input",
    "parse_output",
]
