"""Present observations from the course-provided terminal sandbox."""

from cs329z_hw1 import sandbox
from cs329z_hw1.tokens import CHARS_PER_TOKEN
from cs329z_hw1.types import AgentConfig


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[... terminal output omitted ...]\n"
    if limit <= len(marker):
        return marker.strip()[:limit]
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]


def run_terminal(cmd: str, config: AgentConfig) -> str:
    result = sandbox.run_terminal(
        cmd, workspace=config.workspace, timeout=config.terminal_timeout
    )
    limit = min(1200, max(1, config.context_budget // 5)) * CHARS_PER_TOKEN
    stderr_limit = min(len(result.stderr), limit // 2)
    stdout = _excerpt(result.stdout, limit - stderr_limit)
    stderr = _excerpt(result.stderr, limit - len(stdout))
    observation = f"Exit code: {result.exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    if result.timed_out:
        raise RuntimeError(f"Command timed out. {result.reason}\n{observation}")
    if result.rejected:
        raise RuntimeError(f"Command rejected: {result.reason}\n{observation}")
    if result.exit_code != 0:
        raise RuntimeError(observation)
    return observation
