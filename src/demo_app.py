"""Small Gradio demo on top of the running FastAPI service (it does not load any model itself).

  # terminal 1: start the API (Docker or uvicorn, see README)
  # terminal 2:
  pip install gradio requests
  python src/demo_app.py            # opens http://127.0.0.1:7860
  API_URL=http://127.0.0.1:8000 python src/demo_app.py   # if the API runs elsewhere
"""
from __future__ import annotations

import os

import gradio as gr
import requests

API = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
MARK = {"supported": "✅ supported", "unsupported": "❌ unsupported",
        "insufficient_evidence": "⚠️ insufficient evidence"}


def claims_md(fact: dict) -> str:
    lines = []
    for c in fact.get("claims", []):
        ev = c["evidence"][0]["text"] if c.get("evidence") else ""
        lines.append(f"- **{c['kind']}** “{c['text']}”: {MARK.get(c['status'], c['status'])}. {c['reason']}"
                     + (f"\n  > {ev[:300]}" if ev else ""))
    return "\n".join(lines) or "- No names, numbers or dates found to check."


def call(path: str, body: dict) -> dict:
    r = requests.post(f"{API}{path}", json=body, timeout=300)
    if r.status_code == 503:
        raise gr.Error("Generation is off: start the API with HEADLINE_MODEL_DIR set to the B2 model.")
    if r.status_code == 422:
        raise gr.Error(f"Input rejected: {r.json().get('detail')}")
    r.raise_for_status()
    return r.json()


def generate(article, unit, target, k):
    res = call("/generate", {"article": article, "unit": unit, "target": int(target), "k": int(k)})
    status = {"complete": "Complete", "partial": "Partial: fewer qualifying headlines than requested",
              "no_eligible_candidate": "Abstained: no headline met the length and passed the fact check"}[res["status"]]
    out = [f"### {status}"]
    if res["unmet_constraints"]:
        out.append("Unmet: " + ", ".join(res["unmet_constraints"]))
    for i, c in enumerate(res["candidates"], 1):
        src = "B3 rerank" if c["source"] == "b3" else f"B4 regeneration, round {c['regeneration_attempt']}"
        out.append(f"**{i}. {c['headline']}**  \n{c['words']} words · {c['chars']} characters · "
                   f"{MARK[c['fact_check']['status']]} · {src}\n\n{claims_md(c['fact_check'])}")
    if res["headline"] is None and res.get("best_unqualified"):
        b = res["best_unqualified"]
        out.append(f"Closest unqualified draft (not returned as a headline): *{b['headline']}*  \n"
                   f"Blocked by: {', '.join(map(str, b['blocked_by']))}\n\n{claims_md(b['fact_check'])}")
    if res["repair_attempts"]:
        out.append(f"B4 regeneration rounds used: {len(res['repair_attempts'])}")
    return "\n\n".join(out)


def check(article, headline, unit, target):
    body = {"article": article, "headline": headline}
    if target:
        body["length"] = {"unit": unit, "target": int(target)}
    res = call("/check", body)
    length = "" if res["meets_length"] is None else (" · length met" if res["meets_length"] else " · length NOT met")
    return (f"### {MARK[res['status']]}\n{res['words']} words · {res['chars']} characters{length}\n\n"
            + claims_md(res))


with gr.Blocks(title="Headline Generation & Fact-Check Assistant") as demo:
    gr.Markdown("# Headline Generation & Fact-Check Assistant\nAPAN 5560 Group 13 · fine-tuned FLAN-T5 (B2) with checking, reranking and repair")
    article = gr.Textbox(label="Article", lines=12, placeholder="Paste a news or campus article")
    with gr.Tab("Generate"):
        with gr.Row():
            unit = gr.Radio(["words", "chars"], value="words", label="Length unit")
            target = gr.Number(value=8, precision=0, label="Exact words / max characters")
            k = gr.Slider(1, 5, value=3, step=1, label="Headlines")
        gr.Button("Generate", variant="primary").click(generate, [article, unit, target, k], gr.Markdown())
    with gr.Tab("Check a headline"):
        headline = gr.Textbox(label="Headline")
        with gr.Row():
            unit2 = gr.Radio(["words", "chars"], value="words", label="Length unit (optional)")
            target2 = gr.Number(value=None, precision=0, label="Target (leave empty to skip)")
        gr.Button("Check", variant="primary").click(check, [article, headline, unit2, target2], gr.Markdown())

if __name__ == "__main__":
    demo.launch()
