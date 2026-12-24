"""Reports of an evaluation: a `SuiteResult` as JSON for tools, Markdown for a pull request or HTML.

The same result always renders to the same text: no clock, no random id and
nothing read from the machine. One run is a suite of one.
"""

from agentanvil.core.report import ReportFormat
from agentanvil.pipeline.results import SuiteResult
from agentanvil.reporter import html_reporter, json_reporter, markdown_reporter
from agentanvil.reporter.json_reporter import FORMAT_VERSION
from agentanvil.reporter.markdown_reporter import MAX_CHARS

__all__ = ["FORMAT_VERSION", "MAX_CHARS", "ReportFormat", "render"]


def render(result: SuiteResult, fmt: ReportFormat) -> str:
    """``result`` as the text of a report; `NotImplementedError` for SARIF."""
    match fmt:
        case ReportFormat.JSON:
            return json_reporter.render(result)
        case ReportFormat.MARKDOWN:
            return markdown_reporter.render(result)
        case ReportFormat.HTML:
            return html_reporter.render(result)
        case _:
            raise NotImplementedError(f"{fmt.value} reports are not available yet")
