"""Runner abstraction — executes the agent under test inside a controlled sandbox.

`SubprocessRunner` runs the agent as a local process, `DockerRunner` in a
container on an image pinned by its id; a `K8sRunner` is planned for a later
release. All of them implement the same `Runner`
ABC so higher layers swap them transparently. `build_input` and `parse_output`
encode a scenario for the agent and decode what it answers (`protocol.py`).
"""

from agentanvil.runner.base import Runner, RunnerResult
from agentanvil.runner.docker import DockerRunner
from agentanvil.runner.protocol import AgentOutput, build_input, parse_output
from agentanvil.runner.subprocess import SubprocessRunner

__all__ = [
    "AgentOutput",
    "DockerRunner",
    "Runner",
    "RunnerResult",
    "SubprocessRunner",
    "build_input",
    "parse_output",
]
