"""Render a self-contained comparison from the paired usability transcript."""

import argparse
import html
import json
import math
from pathlib import Path
from statistics import median


def esc(value):
    return html.escape(str(value))


def block(label, text):
    return f"<details><summary>{esc(label)}</summary><pre>{esc(text)}</pre></details>"


def prompt_blocks(messages):
    blocks = []
    for message in messages:
        blocks.append(block(message["role"].capitalize() + " prompt (exact text)", message["content"]))
        if message["role"] == "user":
            excerpts = json.loads(message["content"]).get("excerpts", [])
            readable = "\n\n".join(f"[{item['id']}] {item.get('file', item.get('symbol', ''))}\n{item['text']}"
                                   for item in excerpts)
            if readable:
                blocks.append(block("Repository text sent with this prompt", readable))
    return "".join(blocks)


def use(calls):
    fields = ("input_tokens", "output_tokens", "cached_input_tokens", "reported_cost")
    return {key: (sum(call["usage"][key] for call in calls) if calls and all(
        call.get("usage") and call["usage"].get(key) is not None for call in calls
    ) else None if calls else 0) for key in fields}


def totals(rows, key, field):
    values = [row[key][field] for row in rows]
    return sum(value for value in values if value is not None)


def total_input_output(usage):
    if usage["input_tokens"] is None or usage["output_tokens"] is None:
        return None
    return usage["input_tokens"] + usage["output_tokens"]


def show(value):
    return "Unavailable" if value is None else f"{value:,}"


def ms(value):
    return "—" if value is None else f"{value:,.2f} ms"


def cost(value):
    return "Unavailable" if value is None else f"${value:.8f}"


def usage_line(usage):
    return (
        f"{show(usage['input_tokens'])} input · {show(usage['output_tokens'])} output · "
        f"{show(usage['cached_input_tokens'])} cached input · {cost(usage['reported_cost'])} reported charge"
    )


def format_direct_answer(direct):
    if not direct.get("answer"):
        return direct.get("error", "No answer text"), ""
    try:
        claims = json.loads(direct["answer"])["claims"]
        text = "\n".join(f"{claim['text']} [{', '.join(claim['evidence_ids'])}]"
                         if isinstance(claim["evidence_ids"], list) else claim["text"] for claim in claims)
    except (ValueError, KeyError, TypeError):
        return direct["answer"], "The response did not parse as a claims list."
    excerpts = {item["id"]: item for item in json.loads(direct["messages"][1]["content"])["excerpts"]}
    quotes = []
    for claim in claims:
        refs, cited_quotes = claim["evidence_ids"], claim.get("quotes")
        if not isinstance(refs, list) or not isinstance(cited_quotes, dict):
            quotes.append("The response used an invalid citation format. See the raw direct model response.")
            continue
        for ref in dict.fromkeys(refs):
            excerpt = excerpts.get(ref, {})
            quote = cited_quotes.get(ref)
            file = excerpt.get("file", "unknown source")
            if isinstance(quote, str) and quote and quote in excerpt.get("text", ""):
                text_before_quote = excerpt["text"].split(quote, 1)[0]
                line = text_before_quote.count("\n") + 1
                quotes.append(f"{ref} {file}:{line}\n{quote}")
            else:
                quotes.append(f"{ref} {file} · Quote did not match the supplied file verbatim\n{quote or '(missing quote)'}")
    return text or "The model returned an empty claims list.", "\n\n".join(quotes)


def case_details(row, grade):
    body, direct = row["body"], row["direct"]
    route = " / ".join(filter(None, (body.get("route"), body.get("operation"), body.get("target"))))
    ask_calls = row["diagnostics"].get("provider_calls", [])
    ask_answer = body.get("answer") or body.get("error")
    direct_text, matches = format_direct_answer(direct)
    ask_sources = "\n\n".join(f"[{item['id']}] {item['file']}:{item['start']}–{item['end']}\n{item['excerpt']}"
                               for item in body.get("sources", []))
    ask_input = block("Exact user request to DocHop", json.dumps(row["ask_request"], ensure_ascii=False, indent=2))
    ask_input += "".join(prompt_blocks(call) for call in row["ask_model_messages"])
    if not row["ask_model_messages"]:
        ask_input += "<p class='small'>No language-model prompt for this question.</p>"
    ask_raw = row["diagnostics"].get("raw_answer")
    ask_extra = block("DocHop’s unfiltered model response", ask_raw) if ask_raw else ""
    if ask_sources:
        ask_extra += block("Source excerpts shown by DocHop", ask_sources)
    if rejected := row["diagnostics"].get("rejected_claims"):
        ask_extra += block("Claims DocHop rejected", json.dumps(rejected, indent=2, ensure_ascii=False))
    if timings := body.get("timings_ms"):
        ask_extra += block("DocHop stage timings in milliseconds (some stages overlap)", json.dumps(timings, indent=2))
    direct_extra = block("Raw direct model response", direct["answer"]) if direct.get("answer") else ""
    if matches:
        direct_extra += block("Direct model quotes checked against supplied files", matches)
    grading = ""
    if grade:
        grading = (f"<p class='small'><b>Manual grade</b> · DocHop {esc(grade['ask'])} · "
                   f"Direct {esc(grade['direct'])}. {esc(grade.get('note', ''))}</p>")
        if "route_correct" in grade:
            grading += (f"<p class='small'><b>Intent and target</b> · {'Matched' if grade['route_correct'] else 'Missed'}"
                        f" · Expected {esc(row.get('operation') or 'repository-wide')}"
                        f" {esc(row.get('target') or '')}</p>")
    return f"""
<section class="case" id="{esc(row['id'])}">
<h2>{esc(row['id'])} · {esc(row['question'])}</h2>
<p class="small">{esc(row['repo'])} · {esc(row['kind'])}</p>
<p class="rubric"><b>What we checked</b> · {esc((grade or {}).get('corrected_gold', row['gold']))}</p>{grading}
<div class="pair">
  <div>
    <h3>DocHop</h3>
    <p class="small">{esc(route or 'Clarification')} · {len(ask_calls)} model call(s)</p>
    <p class="numbers">{ms(row['http']['total_ms'])} total · {ms(body.get('timings_ms', {}).get('provider_request'))} model request</p>
    <p class="small">{usage_line(row['ask_usage'])}</p>
    <h4>Delivered answer</h4><pre>{esc(ask_answer)}</pre>
    {ask_input}{ask_extra}
  </div>
  <div>
    <h3>Gemma direct</h3>
    <p class="small">{esc(direct.get('reported_model', direct['model']))} · {direct['provider_call_count']} model call(s)</p>
    <p class="numbers">{ms(direct['elapsed_ms'])} total · {ms(direct.get('provider_request_ms'))} model request</p>
    <p class="small">{usage_line(row['direct_usage'])}</p>
    <h4>Returned answer</h4><pre>{esc(direct_text)}</pre>
    <p class="small">Full files · {esc(', '.join(direct['files']))}</p>
    {prompt_blocks(direct['messages'])}{direct_extra}
  </div>
</div>
</section>
"""


HTML_START = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DocHop paired question audit</title>
<style>
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #162436; background: #f2f5f8; }
body { margin: 0; } main { max-width: 1280px; margin: auto; padding: 24px; }
h1 { margin-bottom: 0; } h2 { font-size: 1.25rem; margin-bottom: 0; }
h3,h4 { margin: 0 0 8px; } p { line-height: 1.5; }
a { color: #075680; } .small { color: #3d5367; font-size: .9rem; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th,td { padding: 9px; text-align: left; border-bottom: 1px solid #dce5eb; }
.table-wrap { overflow: auto; } .case { background: white; padding: 22px; margin-top: 20px; border: 1px solid #dce5eb; border-radius: 8px; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.pair > div { min-width: 0; padding: 14px; border: 1px solid #dce5eb; border-radius: 6px; }
.numbers { margin: 4px 0; font-variant-numeric: tabular-nums; font-weight: 650; }
.rubric { background: #edf5fa; padding: 10px; } details { margin: 8px 0; }
summary { color: #075680; cursor: pointer; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; overflow: auto; max-height: 32em; padding: 10px; margin: 6px 0;
      background: #f4f7fa; font-size: .86rem; line-height: 1.45; }
@media (max-width: 760px) { main { padding: 12px; } .pair { grid-template-columns: 1fr; } }
</style></head><body><main>
<h1>DocHop paired question audit</h1>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--follow-up", type=Path, action="append", default=[])
    args = parser.parse_args()
    report = json.loads(args.transcript.read_text(encoding="utf-8"))
    grades = json.loads(args.grades.read_text(encoding="utf-8")) if args.grades else {}
    rows = report["cases"]
    for row in rows:
        row["ask_usage"] = use(row["diagnostics"].get("provider_calls", []))
        row["direct_usage"] = use([row["direct"]])
    ask_tokens = total_input_output({k: totals(rows, "ask_usage", k) for k in ("input_tokens", "output_tokens")})
    direct_tokens = total_input_output({k: totals(rows, "direct_usage", k) for k in ("input_tokens", "output_tokens")})
    unknown_ask = sum(total_input_output(row["ask_usage"]) is None for row in rows)
    unknown_direct = sum(total_input_output(row["direct_usage"]) is None for row in rows)
    grade_summary = ""
    if grades:
        counts = {key: sum(grade[key] == "complete" for grade in grades.values()) for key in ("ask", "direct")}
        grade_summary = (f"<p><b>Fully correct against the recorded criteria</b> · "
                         f"DocHop {counts['ask']}/{len(rows)} · Gemma direct {counts['direct']}/{len(rows)}.</p>")
        if all("route_correct" in grade for grade in grades.values()):
            matched = sum(grade["route_correct"] for grade in grades.values())
            grade_summary += f"<p><b>Intent and target matched</b> · {matched}/{len(rows)}.</p>"
    examples = ""
    if {"i06", "b05", "w02", "w07"} <= {row["id"] for row in rows}:
        examples = """
<h2>Examples behind the earlier findings</h2>
<ul>
 <li><a href="#i06">Answer completeness</a> · compare both file helpers and the code each answer received.</li>
 <li><a href="#b05">Verifier precision</a> · compare the raw model response with DocHop’s delivered answer and source.</li>
 <li><a href="#w02">Router coverage</a> · the caller paraphrase used the graph and made zero model calls.</li>
 <li><a href="#w07">Cold startup</a> · the first ranked question in the process includes model initialization.</li>
</ul>"""
    if probes := report.get("timing_probes"):
        items = []
        for case_id, repeats in probes.items():
            initial = next(row["http"]["total_ms"] for row in rows if row["id"] == case_id)
            times = sorted(item["http"]["total_ms"] for item in repeats)
            p95 = times[math.ceil(.95 * len(times)) - 1]
            items.append(f"<li><a href='#{esc(case_id)}'>{esc(case_id)}</a> · first observation {ms(initial)}"
                         f" · {len(times)} warm repeats · median {ms(median(times))} · p95 {ms(p95)}</li>")
        examples += ("<h2>Local timing probes</h2><p>These repeat the same questions in one server process. "
                     "The first ranked question starts with an empty application cache.</p><ul>"
                     + "".join(items) + "</ul>")
    follow_up_rows = {}
    for path in args.follow_up:
        replay = json.loads(path.read_text(encoding="utf-8"))
        follow_up_rows.update({row["id"]: row for row in replay["cases"]})
    if follow_up_rows:
        repairs = []
        for original in rows:
            if new := follow_up_rows.get(original["id"]):
                before, after = original["body"], new["body"]
                transition = (before.get("operation") or before.get("route"), after.get("operation") or after.get("route"))
                repairs.append(block(f"{new['id']} · {transition[0]} → {transition[1]}",
                                     after.get("answer") or after.get("error")))
        examples += ("<h2>Targeted regression after the held-out run</h2>"
                     "<p>These are separate DocHop-only reruns of the observed routing misses. "
                     "They are outside the original held-out totals.</p>" + "".join(repairs))
    summary = f"""
<p>{len(rows)} questions. Same user questions and <code>{esc(report['model'])}</code> for both arms.
{esc(report.get('workload_note', 'The question list comes from the usability audit and was used to diagnose earlier fixes.'))}</p>
<p><b>DocHop</b> · {show(ask_tokens)} reported input + output tokens · {cost(totals(rows, 'ask_usage', 'reported_cost'))} in reported charges
 · median {ms(median(row['http']['total_ms'] for row in rows))}<br>
<b>Gemma direct</b> · {show(direct_tokens)} reported input + output tokens · {cost(totals(rows, 'direct_usage', 'reported_cost'))} in reported charges
 · median {ms(median(row['direct']['elapsed_ms'] for row in rows))}</p>{grade_summary}
<p class="small">Usage unavailable for {unknown_ask} DocHop and {unknown_direct} direct rows. Totals sum the reported counters.</p>
<h2>How to read the measurements</h2>
<p>DocHop time covers the browser’s loopback Ask request through reading and decoding its response.
It includes routing, retrieval, validation and any model request. Repository selection was timed separately
before the questions. Browser rendering is outside the timer. Direct time includes reading the selected
files, constructing the prompt, and waiting for the model response. The two arms used the same API request
settings and one sequential pass. The model-request timings cover the provider API round trip.</p>
<p>DocHop used its normal evidence selection and verification. Direct Gemma got the full warehouse fixture
or selected full upstream files, listed for each question. That selection can supply the relevant file directly.
The direct arm returned model text without DocHop’s verifier. The model received the same system instructions
in both arms. DocHop handled graph answers and clarifications locally. On compound questions it can answer
the structural part locally and send only the follow-up to the model.</p>
<p>OpenRouter supplied the input, output, cached input, and charge figures. Cached input is already included
in input tokens. Zero on a local answer means no model request. Explicit billed-token counters were
unavailable. Each question shows its expected facts, the delivered replies, and the complete prompts where a model was called.</p>
<p>Manual grades use the expected facts. Relevant exact citations can establish a location or a fact.
Factual completeness and citation formatting are checked separately. A provider timeout counts as a miss.
The report preserves the product’s own warning and partial-answer labels alongside the manual grade.</p>
{examples}
<h2>All questions</h2>
<div class="table-wrap"><table><thead><tr><th>Question</th><th>DocHop time</th><th>DocHop tokens</th><th>Direct time</th><th>Direct tokens</th></tr></thead><tbody>
"""
    links = "".join(
        f"<tr><td><a href='#{esc(row['id'])}'>{esc(row['id'])} {esc(row['question'])}</a></td>"
        f"<td>{ms(row['http']['total_ms'])}</td><td>{show(total_input_output(row['ask_usage']))}</td>"
        f"<td>{ms(row['direct']['elapsed_ms'])}</td><td>{show(total_input_output(row['direct_usage']))}</td></tr>"
        for row in rows
    )
    details = "".join(case_details(row, grades.get(row["id"])) for row in rows)
    args.output.write_text(HTML_START + summary + links + "</tbody></table></div>" + details + "</main></body></html>",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
