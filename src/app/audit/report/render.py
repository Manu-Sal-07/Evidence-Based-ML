"""Markdown, HTML and JSON renderings of one `AuditResult`.

Everything here is deterministic text from the result's fields. Two things are untrusted and
therefore escaped, never concatenated: column names and any text derived from them come from
the user's data, and a hostile column called `<script>…` or `x](http://evil)` must stay
inert in both the HTML and the Markdown (the HTML via Jinja autoescape, the Markdown via
`md_escape`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined

from app.audit.judge.verdict import AuditResult, Finding, FindingStatus, Verdict
from app.audit.report.reference import generate_reference_pipeline

SCHEMA_VERSION = 1

TITLES = {
    "MOVE_TRANSFORMERS_INTO_FOLDS": "Preprocessing was fitted before the split",
    "MOVE_RESAMPLING_INTO_FOLDS": "Resampling was done before the split",
    "DROP_COLUMN": "A feature looks like it was recorded after the outcome",
    "GROUP_SPLIT": "The same entity appears in training and validation",
    "TIME_SPLIT": "Validation rows are earlier than training rows",
    "DEDUPLICATE_THEN_SPLIT": "Duplicate rows appear on both sides of the split",
    "NESTED_CV": "A search was scored on the data it was tuned on",
}
FIXES = {
    "MOVE_TRANSFORMERS_INTO_FOLDS": "Put the scaler/selector inside a Pipeline so it is fitted on training folds only.",
    "MOVE_RESAMPLING_INTO_FOLDS": "Resample inside each training fold (an imblearn Pipeline), never before splitting.",
    "DROP_COLUMN": "Remove the column, or confirm it is known at prediction time.",
    "GROUP_SPLIT": "Split by entity (GroupKFold) so no entity is in both sides.",
    "TIME_SPLIT": "Validate on later rows than you train on (TimeSeriesSplit).",
    "DEDUPLICATE_THEN_SPLIT": "Remove duplicates first, then split.",
}
EXIT_CODES = {Verdict.TRUSTWORTHY: 0, Verdict.INFLATED: 1, Verdict.UNVERIFIABLE: 2}
AUDIT_ERROR_EXIT = 3

# Enough to stop a link, image, code span, emphasis, HTML tag or table cell from forming:
# each needs one of `[`, a backtick, `<`, `*`, `_`, `|` or a backslash. Parentheses alone
# are inert without a preceding `]`, which is escaped.
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|])")


def md_escape(text: object) -> str:
    """Neutralise Markdown/HTML-significant characters in untrusted text."""
    return _MD_SPECIAL.sub(r"\\\1", str(text)).replace("\n", " ")


def _view(result: AuditResult) -> dict[str, Any]:
    def row(f: Finding) -> dict[str, Any]:
        return {
            "title": TITLES.get(f.intervention, f.intervention),
            "fix": FIXES.get(f.intervention, ""),
            "status": f.status.value,
            "columns": f.columns,
            "summary": f.summary,
            "drop": None if f.measured_drop is None else f"{f.measured_drop:+.3f}",
            "interval": None
            if f.ci_low is None or f.ci_high is None
            else f"[{f.ci_low:+.3f}, {f.ci_high:+.3f}]",
            "repeats": f.repeats,
            "caveat": (
                "Repeats varied only the model's seed (the split is fixed), so the interval "
                "does not reflect sampling noise in the data."
                if f.varies == "model_seed_only"
                else ""
            ),
            "reason": f.detail.get("reason", ""),
            "explanation": f.explanation or "",
        }

    order = {s: i for i, s in enumerate(FindingStatus)}
    findings = sorted(result.findings, key=lambda f: (order[f.status], -(f.measured_drop or 0)))
    replay = result.replay
    return {
        "verdict": result.verdict.value,
        "claimed": None if result.claimed_score is None else f"{result.claimed_score:.4f}",
        "corrected": None if result.corrected_score is None else f"{result.corrected_score:.4f}",
        "inflation": None
        if result.claimed_score is None or result.corrected_score is None
        else f"{result.claimed_score - result.corrected_score:+.4f}",
        "findings": [row(f) for f in findings],
        "notes": result.notes,
        "replay": None
        if replay is None
        else {
            "status": replay.status,
            "replayed": None if replay.replayed_score is None else f"{replay.replayed_score:.4f}",
            "diff": None if replay.abs_diff is None else f"{replay.abs_diff:.4f}",
            "tolerance": f"{replay.tolerance}",
            "split": replay.coverage.split_kind,
            "final": replay.coverage.final_estimator,
            "pre": replay.coverage.pre_split_steps,
            "post": replay.coverage.post_split_steps,
            "missing": replay.coverage.missing_items,
            "reason": replay.reason or "",
        },
    }


_MD = """\
# Audit report: {{ source | md }}

**Verdict: {{ v.verdict }}**{% if v.claimed %} · claimed {{ v.claimed }}{% endif %}\
{% if v.corrected %} · corrected {{ v.corrected }}{% endif %}\
{% if v.inflation %} · inflation {{ v.inflation }}{% endif %}

{% if v.replay %}## Reconstruction

- Replay of your unchanged pipeline: **{{ v.replay.status }}**\
{% if v.replay.replayed %} (replayed {{ v.replay.replayed }}, off by {{ v.replay.diff }}; tolerance {{ v.replay.tolerance }}){% endif %}
- Split: {{ v.replay.split }}{% if v.replay.final %}; final estimator: {{ v.replay.final | md }}{% endif %}
{% if v.replay.reason %}- Why: {{ v.replay.reason | md }}
{% endif %}{% endif %}
## Findings

{% if not v.findings %}No problems were proposed for testing.
{% endif %}{% for f in v.findings %}### {{ loop.index }}. {{ f.title }} — {{ f.status }}

- Evidence: {{ f.summary | md }}
{% if f.explanation %}- Explanation (written by a language model; the status above is computed, not written): {{ f.explanation | md }}
{% endif %}{% if f.drop %}- Measured: the score drops {{ f.drop }} when this is fixed, 95% interval {{ f.interval }} over {{ f.repeats }} paired repeats.
{% endif %}{% if f.caveat %}- Caveat: {{ f.caveat }}
{% endif %}{% if f.reason %}- Not measured because: {{ f.reason | md }}
{% endif %}{% if f.fix %}- Fix: {{ f.fix }}
{% endif %}
{% endfor %}{% if v.notes %}## Notes

{% for n in v.notes %}- {{ n | md }}
{% endfor %}{% endif %}
---
Statuses: CONFIRMED = the 95% interval on the drop excludes zero and the drop is at least 0.01.
CLEARED = tested, effect below 0.01. SUSPECTED = tested, too noisy to call.
UNVERIFIABLE = could not be tested. Verdicts are computed by fixed rules from the measurements; no model decides them.
"""

_HTML = """\
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Audit report: {{ source }}</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
.verdict{padding:.8rem 1rem;border-radius:6px;font-size:1.1rem;font-weight:600}
.INFLATED{background:#fde8e8}.TRUSTWORTHY{background:#e6f4ea}.UNVERIFIABLE{background:#fff4d6}
.f{border:1px solid #ddd;border-radius:6px;padding:.6rem 1rem;margin:.8rem 0}
.tag{font-size:.8rem;font-weight:700;padding:.1rem .5rem;border-radius:4px;background:#eee}
.CONFIRMED{background:#fbcaca}.CLEARED{background:#cdebd5}
small,.muted{color:#555}code{background:#f3f3f3;padding:0 .25rem}
</style></head><body>
<h1>Audit report: {{ source }}</h1>
<p class="verdict {{ v.verdict }}">Verdict: {{ v.verdict }}
{% if v.claimed %} · claimed {{ v.claimed }}{% endif %}
{% if v.corrected %} · corrected {{ v.corrected }}{% endif %}
{% if v.inflation %} · inflation {{ v.inflation }}{% endif %}</p>
{% if v.replay %}<h2>Reconstruction</h2><ul>
<li>Replay of your unchanged pipeline: <b>{{ v.replay.status }}</b>
{% if v.replay.replayed %}(replayed {{ v.replay.replayed }}, off by {{ v.replay.diff }}; tolerance {{ v.replay.tolerance }}){% endif %}</li>
<li>Split: {{ v.replay.split }}{% if v.replay.final %}; final estimator: <code>{{ v.replay.final }}</code>{% endif %}</li>
{% if v.replay.reason %}<li>Why: {{ v.replay.reason }}</li>{% endif %}</ul>{% endif %}
<h2>Findings</h2>
{% if not v.findings %}<p>No problems were proposed for testing.</p>{% endif %}
{% for f in v.findings %}<div class="f"><h3>{{ loop.index }}. {{ f.title }} <span class="tag {{ f.status }}">{{ f.status }}</span></h3>
<p><b>Evidence:</b> {{ f.summary }}</p>
{% if f.explanation %}<p><b>Explanation</b> <small>(written by a language model; the status is computed, not written)</small>: {{ f.explanation }}</p>{% endif %}
{% if f.drop %}<p><b>Measured:</b> the score drops {{ f.drop }} when this is fixed;
95% interval {{ f.interval }} over {{ f.repeats }} paired repeats.</p>{% endif %}
{% if f.caveat %}<p class="muted">Caveat: {{ f.caveat }}</p>{% endif %}
{% if f.reason %}<p class="muted">Not measured because: {{ f.reason }}</p>{% endif %}
{% if f.fix %}<p><b>Fix:</b> {{ f.fix }}</p>{% endif %}</div>
{% endfor %}
{% if v.notes %}<h2>Notes</h2><ul>{% for n in v.notes %}<li>{{ n }}</li>{% endfor %}</ul>{% endif %}
<hr><small>CONFIRMED = the 95% interval on the drop excludes zero and the drop is at least 0.01.
CLEARED = tested, effect below 0.01. SUSPECTED = tested, too noisy to call. UNVERIFIABLE = could not be tested.
Verdicts are computed by fixed rules from the measurements; no model decides them.</small>
</body></html>
"""

_md_env = Environment(autoescape=False, undefined=StrictUndefined, keep_trailing_newline=True)  # noqa: S701 - Markdown, escaped by md_escape
_md_env.filters["md"] = md_escape
_html_env = Environment(autoescape=True, undefined=StrictUndefined, keep_trailing_newline=True)


def render_markdown(result: AuditResult, source: str) -> str:
    return _md_env.from_string(_MD).render(v=_view(result), source=source)


def render_html(result: AuditResult, source: str) -> str:
    return _html_env.from_string(_HTML).render(v=_view(result), source=source)


def render_json(result: AuditResult, source: str) -> str:
    document = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "exit_code": EXIT_CODES[result.verdict],
        "result": json.loads(result.model_dump_json()),
    }
    return json.dumps(document, indent=2) + "\n"


def write_all(result: AuditResult, source: Path, out_dir: Path) -> list[Path]:
    """Write the three report files and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = source.name
    files = {
        "edml_report.md": render_markdown(result, name),
        "edml_report.html": render_html(result, name),
        "edml_result.json": render_json(result, name),
    }
    script = generate_reference_pipeline(result, name)
    if script is not None:
        files["edml_fixed_pipeline.py"] = script
    paths = []
    for filename, text in files.items():
        path = out_dir / filename
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths
