"""Text and HTML reports, with the four cells printed as four columns.

The column that matters is not how many classes a schema caught, it is how many
it missed while looking like it was working. A provenance record with a high
catch rate and one silent class is not ninety percent right: it is a record that
will certify two different models as the same run, once, on the day it matters.

So the silent column is printed first and the caught column second, which is the
opposite of the order a dashboard would choose.

The HTML is hand written for the same reason as in the sibling repositories: the
README screenshots are captured from this output by a headless browser that frames
on named headings and asserts a contrast ratio on the verdict badge, so the
heading ids and the badge colours are part of the contract rather than styling.
"""

from __future__ import annotations

import html
import json

from .audit import AuditResult, Verdict
from .config import Policy
from .provenance import SCHEMAS

BADGE_COLOURS = {
    Verdict.PROVENANCE_COMPLETE: ("#0b3d2c", "#d6f3e6"),
    Verdict.SILENTLY_DIVERGENT: ("#5c1111", "#fbdcdc"),
    Verdict.NOT_DETERMINABLE: ("#4a3708", "#fdf0d3"),
}

VERDICT_SENTENCE = {
    Verdict.PROVENANCE_COMPLETE: (
        "Every class of change that moved the model also moved the record. That is a "
        "statement about the classes perturbed here and about nothing else."
    ),
    Verdict.SILENTLY_DIVERGENT: (
        "At least one class of change moved the model and left the record untouched, so "
        "two runs that produced different models carry the same provenance."
    ),
    Verdict.NOT_DETERMINABLE: (
        "The same run under an identical record produced more than one model, so nothing "
        "can be concluded about any class of change. A better record does not fix this."
    ),
}

CELL_WORD = {
    "caught": "caught",
    "silent": "SILENT",
    "spurious": "spurious",
    "quiet": "quiet",
}


def text_report(result: AuditResult, policy: Policy) -> str:
    lines: list[str] = []
    add = lines.append
    add(f"verdict: {result.verdict.value}")
    add(
        f"exit code: {result.verdict.exit_code}, comparing artefacts by "
        f"{result.claim}, {result.significant_digits} significant figures"
    )
    add("")
    add(VERDICT_SENTENCE[result.verdict])
    add("")
    # The policy source is printed with the verdict rather than left in the file,
    # because which classes were perturbed and at what precision are the two
    # things that decide the verdict, and a reader who cannot see them cannot
    # check it.
    add(f"policy: {policy.source}, {policy.audit.replications} replications")
    add("")

    add("did the same run produce the same model twice")
    add(f"  replications              : {result.replay.replications}")
    add(f"  distinct models, by bytes : {result.replay.distinct_bytes}")
    add(f"  distinct models, rounded  : {result.replay.distinct_rounded}")
    add(f"  deterministic             : {result.replay.deterministic}")
    add("")

    add("what each record schema did with each class of change")
    header = f"  {'class':<18}{'model moved':>13}"
    for schema in SCHEMAS:
        header += f"{schema:>11}"
    add(header)
    for item in result.classes:
        row = f"  {item.kind:<18}{item.moved_under(result.claim)!s:>13}"
        for schema in SCHEMAS:
            row += f"{CELL_WORD[item.cell[schema]]:>11}"
        add(row)
    add("")

    add("the columns this report exists for")
    add(f"  {'schema':<10}{'silent':>9}{'caught':>9}{'spurious':>10}{'quiet':>8}")
    for schema in SCHEMAS:
        counts = result.schema_counts[schema]
        add(
            f"  {schema:<10}{counts['silent']:>9}{counts['caught']:>9}"
            f"{counts['spurious']:>10}{counts['quiet']:>8}"
        )
    add("")
    add("  a silent class is one where the model moved and the provenance did not")
    add("  a spurious class is one where the provenance moved and the model did not")
    return "\n".join(lines) + "\n"


def html_report(result: AuditResult, policy: Policy) -> str:
    foreground, background = BADGE_COLOURS[result.verdict]

    class_rows = []
    for item in result.classes:
        moved = item.moved_under(result.claim)
        cells = "".join(
            f'<td class="{_cell_class(item.cell[schema])}">{item.cell[schema]}</td>'
            for schema in SCHEMAS
        )
        stand_in = " *" if item.is_stand_in else ""
        class_rows.append(
            f'<tr><td class="name">{html.escape(item.kind)}{stand_in}</td>'
            f'<td class="{"bad" if moved else "good"}">{"yes" if moved else "no"}</td>'
            f"{cells}"
            f'<td class="note">{html.escape(item.description)}</td></tr>'
        )

    count_rows = "".join(
        f'<tr><td class="name">{schema}</td>'
        f'<td class="{"bad" if result.schema_counts[schema]["silent"] else "good"}">'
        f"{result.schema_counts[schema]['silent']}</td>"
        f"<td class='num'>{result.schema_counts[schema]['caught']}</td>"
        f"<td class='num'>{result.schema_counts[schema]['spurious']}</td>"
        f"<td class='num'>{result.schema_counts[schema]['quiet']}</td></tr>"
        for schema in SCHEMAS
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>runprov audit, {html.escape(result.verdict.value)}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ background:#ffffff; color:#14171a; margin:0; padding:32px 40px;
         font:15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  h2 {{ font-size:15px; margin:28px 0 8px; color:#3d4348; }}
  .badge {{ display:inline-block; padding:6px 14px; border-radius:6px; font-weight:650;
            color:{foreground}; background:{background}; }}
  .lead {{ max-width:62em; color:#3d4348; margin:10px 0 0; }}
  table {{ border-collapse:collapse; margin-top:6px; }}
  th, td {{ padding:6px 16px 6px 0; text-align:left; border-bottom:1px solid #eceff1; }}
  th {{ color:#5b636b; font-weight:600; font-size:13px; }}
  td.num {{ font-variant-numeric:tabular-nums;
            font-family:ui-monospace, Menlo, Consolas, monospace; }}
  td.name {{ font-family:ui-monospace, Menlo, Consolas, monospace; }}
  td.note {{ color:#5b636b; font-size:13px; }}
  .good {{ color:#1c5c3a; font-weight:600; }}
  .bad {{ color:#8c1d1d; font-weight:650; }}
  .warn {{ color:#7a5f16; font-weight:600; }}
  .plain {{ color:#5b636b; }}
  .foot {{ max-width:62em; color:#5b636b; margin-top:10px; }}
</style></head><body>
<h1>Provenance audit of a training run</h1>
<p><span class="badge">{html.escape(result.verdict.value)}</span>
   &nbsp;exit code {result.verdict.exit_code}, artefacts compared by
   {html.escape(result.claim)}, {result.significant_digits} significant figures</p>
<p class="lead">{html.escape(VERDICT_SENTENCE[result.verdict])}</p>
<p class="foot">{result.replay.replications} replications, policy from
{html.escape(policy.source)}. Which classes were perturbed and at what precision
are the two things that decide the verdict, so both are on the page.</p>

<h2 id="replay">Did the same run produce the same model twice</h2>
<table><tbody>
<tr><td>replications</td><td class="num">{result.replay.replications}</td></tr>
<tr><td>distinct models, compared by bytes</td>
    <td class="num">{result.replay.distinct_bytes}</td></tr>
<tr><td>distinct models, compared at {result.significant_digits} figures</td>
    <td class="num">{result.replay.distinct_rounded}</td></tr>
<tr><td>deterministic</td>
    <td class="{"good" if result.replay.deterministic else "bad"}">
    {"yes" if result.replay.deterministic else "no"}</td></tr>
</tbody></table>
<p class="foot">Asked first, and the verdict respects the answer. If the same run
produces two models under an identical record, a class of change that moved the
model cannot be told apart from one that did not.</p>

<h2 id="classes">What each record schema did with each class of change</h2>
<table><thead><tr><th>class of change</th><th>model moved</th>
{"".join(f"<th>{schema}</th>" for schema in SCHEMAS)}
<th>what it stands for</th></tr></thead>
<tbody>{"".join(class_rows)}</tbody></table>
<p class="foot">A row marked with an asterisk is a mechanism reproduced rather than
the mechanism itself: a reduction order change and a kernel change move the last
bits the same way a thread count and a library bump do, and no claim is made that
the magnitudes match.</p>

<h2 id="counts">The column this report exists for</h2>
<table><thead><tr><th>schema</th><th>silent</th><th>caught</th><th>spurious</th>
<th>quiet</th></tr></thead><tbody>{count_rows}</tbody></table>
<p class="foot">Silent first, caught second, which is the opposite of the order a
dashboard would choose. A record that catches most classes and misses one is not
mostly right: it is a record that will certify two different models as the same
run, once, on the day it matters.</p>
</body></html>
"""


def _cell_class(cell: str) -> str:
    return {"silent": "bad", "caught": "good", "spurious": "warn", "quiet": "plain"}[cell]


def json_report(result: AuditResult, policy: Policy) -> str:
    payload = result.as_dict()
    payload["policy_source"] = policy.source
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
