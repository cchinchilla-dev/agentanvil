"""The JSON report: a whole `SuiteResult`, for CI and other tools."""

from __future__ import annotations

import json
import re

from agentanvil.pipeline.results import SuiteResult

FORMAT_VERSION = 1  # raised when a field is removed, is renamed or changes meaning


def render(result: SuiteResult) -> str:
    """``result`` with its ``format_version``: sorted keys, indented, with a final newline.

    Nothing is left out, so `SuiteResult.model_validate_json` reads it back.
    Amounts of money are strings, which keep every decimal. A lone surrogate, which
    no UTF-8 file can hold, becomes U+FFFD.
    """
    report = {"format_version": FORMAT_VERSION, **result.model_dump(mode="json")}
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    return re.sub("[\ud800-\udfff]", "\ufffd", text) + "\n"
