# Reports — an evaluation as JSON, Markdown or HTML

`agentanvil.reporter.render` turns the `SuiteResult` that `run_scenarios`
returns into the text of a report. The same result always gives the same text:
the times in it come from the runs, never from the clock.

```python
from pathlib import Path

from agentanvil.reporter import ReportFormat, render

Path("report.json").write_text(render(suite, ReportFormat.JSON), encoding="utf-8")
Path("report.md").write_text(render(suite, ReportFormat.MARKDOWN), encoding="utf-8")
Path("report.html").write_text(render(suite, ReportFormat.HTML), encoding="utf-8")
```

| Format | For | Holds |
|---|---|---|
| `ReportFormat.JSON` | CI and other tools | The whole result |
| `ReportFormat.MARKDOWN` | A pull request or an issue | The verdict, its figures and the detail of the failed runs |
| `ReportFormat.HTML` | Reading in a browser | What the Markdown holds, plus each failed run's trace |

`agentanvil run` and `agentanvil replay` write all three, as `report.json`,
`report.md` and `report.html`. SARIF raises `NotImplementedError`.

## What the pass rate counts

The pass rate, pass^k and flaky scenarios are taken over the scored scenarios. A
scenario with no task whose runs nothing scored and none errored, such as an
edge case on a contract with no rule policy, constraint or judge, is left out of
them and listed in `unscored`; the Markdown and HTML reports count it in a note.
When a judge was asked and gave no verdict, the note, like the error below,
says in how many calls and why the first failed. A suite in which no scenario
was scored raises `ContractValidationError`, exit 2 from the command line, and
writes no report.

## JSON

The fields of `SuiteResult` with sorted keys, plus `format_version`, which goes
up when a field is removed, is renamed or changes meaning; a new field leaves it
as it is. Nothing is left out, so `SuiteResult.model_validate_json` reads the
report back. Amounts of money are strings, which keep every decimal. A lone
surrogate, which no UTF-8 file can hold, becomes `U+FFFD`.

The JSON report holds the agent's responses, its tool arguments, the end of its
stderr when it fails, and the text that each rule caught. Treat it as you would
the agent's logs before you publish it.

## Markdown

- The verdict, the contract's name, version and hash, the pass rate and each
  pass^k with their intervals, the cost, and one row per scenario.
- For each failed run, its objective, judge, human and composite scores apart,
  then its findings, errors and judge verdicts.
- Where the first run happened: time, versions, runner, container and seed.

**Untrusted text.** What an agent or a judge wrote is shown as inline code, on
one line and cut to 300 characters, so GitHub activates no mention, link or
image in it. Characters that do not print are written as escapes, and so is `|`,
which would split a table cell.

**What a rule caught.** The text matched by a `check: rule` policy or a
forbidden pattern is replaced by its length. A judge or an error could quote that
text in part or rewritten, so in a run where a rule caught something the report
leaves out every judge justification, every error message and the name of any tool
that is not allowed, and says so. The JSON report holds them.

**What the contract says.** Its descriptions, tool names and schema rules are
shown as they are, so keep real secrets out of them.

**What no rule caught.** The agent's response and its stderr are never shown, and
a schema error names the rule that a value breaks, not the value, with a `*` in
place of any key that the schema does not name. A forbidden pattern is named by
its position in the contract. In a run where no rule caught anything, a judge can
still quote parts of the response in its justification.

**Size.** At most 65,536 characters, GitHub's limit for a comment. A longer
report leaves out whole table rows and whole failed runs, and says how many.

## HTML

One file to open in a browser, with no script and nothing loaded from elsewhere.
It follows the light or dark setting of the system.

- What the Markdown report holds, with a bar for each measure and its interval.
- For each failed run, its trace in a folded table: what each step did, how long
  it took, what it cost and the tokens it used.

**Untrusted text.** Every value is escaped, so nothing an agent or a judge wrote
becomes markup. Text is not cut, and characters that do not print are written as
escapes.

**What a rule caught.** The same rules as in Markdown: the matched text is
replaced by its length, and a run where a rule caught something leaves out every
judge justification, every error message and the name of any tool that is not
allowed. In such a run the trace also leaves out what came from the agent or a
provider: tool, model and agent names, state keys and finish reasons. A tool the
contract declares is still named in its findings, as contract text. The agent's
response and stderr are never shown.

**Size.** No limit: every failed run is in it.
