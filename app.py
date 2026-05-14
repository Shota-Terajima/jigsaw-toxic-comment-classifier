"""
V10 — Multi-label Toxic Comment Classifier
Gradio interface. Run with: python app.py
"""

import gradio as gr

from model import LABELS, load_model, predict

# ---------------------------------------------------------------------------
# Load model once at import time. Gradio shares this across all requests.
# ---------------------------------------------------------------------------
print("Loading V10 (DistilBERT, fine-tuned)…")
model, tokenizer, thresholds, device = load_model("v10_distilbert.pt")
print(f"Loaded. Running on {device.type}.")


# ---------------------------------------------------------------------------
# Inference function — what Gradio calls when the user clicks Classify.
# Returns: (verdict_markdown, bars_html)
# ---------------------------------------------------------------------------
def classify(text: str):
    if not text or not text.strip():
        return "### Awaiting input", _build_empty_bars()

    results = predict(text, model, tokenizer, thresholds, device)
    fired = [r["label"] for r in results if r["predicted"]]

    if not fired:
        verdict = (
            "### ✓ No labels crossed their threshold\n"
            "*The classifier does not flag this comment.*"
        )
    elif len(fired) == 1:
        verdict = f"### ⚠ Flagged — 1 label\n**{fired[0]}**"
    else:
        verdict = (
            f"### ⚠ Flagged — {len(fired)} labels\n"
            f"**{', '.join(fired)}**"
        )

    return verdict, _build_bars(results)


def _build_empty_bars():
    """Render greyed-out bars when there's no input yet."""
    rows = []
    for label in LABELS:
        rows.append(
            f"""
            <div class="prob-row">
              <div class="prob-label-line">
                <span class="prob-label">{label}</span>
                <span class="prob-value">—</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill" style="width: 0%;"></div>
              </div>
            </div>
            """
        )
    return f'<div class="bars-container">{"".join(rows)}</div>'


def _build_bars(results):
    """Render per-label probability bars with threshold marks."""
    rows = []
    for r in results:
        fired_cls = "fired" if r["predicted"] else ""
        prob_pct = r["prob"] * 100
        thresh_pct = r["threshold"] * 100
        rows.append(
            f"""
            <div class="prob-row">
              <div class="prob-label-line">
                <span class="prob-label {fired_cls}">{r['label']}</span>
                <span class="prob-value {fired_cls}">
                  {r['prob']:.3f} · τ={r['threshold']:.2f}
                </span>
              </div>
              <div class="bar-track">
                <div class="bar-fill {fired_cls}" style="width: {prob_pct:.1f}%;"></div>
                <div class="threshold-mark" style="left: {thresh_pct:.1f}%;"></div>
              </div>
            </div>
            """
        )
    return f'<div class="bars-container">{"".join(rows)}</div>'


# ---------------------------------------------------------------------------
# Example comments — one per label family plus a clean comparison case.
# Paraphrased exemplars, not from Jigsaw.
# ---------------------------------------------------------------------------
EXAMPLES = [
    ["I disagree with your conclusion but I appreciate the time you took to write this up."],
    ["You're a complete idiot and have no idea what you're talking about."],
    ["If I ever see you in person you're going to regret what you wrote."],
    ["People like you don't belong in this country and never will."],
    ["This is the most absolute garbage take I've ever read, total trash."],
]


# ---------------------------------------------------------------------------
# Custom CSS — editorial/refined aesthetic. Off-white paper, deep ink,
# single accent red for fired labels. Avoids the default Gradio look.
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,800&family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500&display=swap');

:root, .gradio-container {
  --paper: #f6f3ec !important;
  --ink: #1a1a1a !important;
  --muted: #6b6b66 !important;
  --rule: #d8d3c5 !important;
  --accent: #b8412e !important;
  --green: #4a6b3a !important;
}

.gradio-container {
  background: var(--paper) !important;
  font-family: 'Inter', -apple-system, sans-serif !important;
  max-width: 1100px !important;
  margin: 0 auto !important;
  color: var(--ink) !important;
}

.gradio-container h1, .gradio-container h2, .gradio-container h3 {
  font-family: 'Fraunces', Georgia, serif !important;
  color: var(--ink) !important;
  letter-spacing: -0.01em !important;
}
.gradio-container h1 { font-weight: 800 !important; font-size: 2.8rem !important; line-height: 1.05 !important; }
.gradio-container h2 { font-weight: 600 !important; font-size: 1.5rem !important; margin-top: 2rem !important; }
.gradio-container h3 { font-weight: 600 !important; font-size: 1.1rem !important; }

.eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.18em;
  color: var(--muted);
  margin-bottom: 0.4rem;
}
.subhead {
  font-family: 'Fraunces', serif;
  font-style: italic;
  font-size: 1.15rem;
  color: var(--muted);
  margin-bottom: 1rem;
}

.gradio-container textarea {
  background: #fdfbf5 !important;
  border: 1px solid var(--rule) !important;
  border-radius: 2px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 1rem !important;
  color: var(--ink) !important;
}
.gradio-container textarea:focus {
  border-color: var(--ink) !important;
  box-shadow: none !important;
}

.gradio-container button.primary {
  background: var(--ink) !important;
  color: var(--paper) !important;
  border: none !important;
  border-radius: 2px !important;
  font-weight: 500 !important;
  letter-spacing: 0.02em !important;
}
.gradio-container button.primary:hover {
  background: var(--accent) !important;
}

.bars-container { margin-top: 0.5rem; }
.prob-row { margin-bottom: 0.85rem; }
.prob-label-line {
  display: flex;
  justify-content: space-between;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.85rem;
  margin-bottom: 0.25rem;
}
.prob-label { color: var(--ink); }
.prob-label.fired { color: var(--accent); font-weight: 600; }
.prob-value { color: var(--muted); }
.prob-value.fired { color: var(--accent); }

.bar-track {
  position: relative;
  height: 10px;
  background: #ece7d8;
  border-radius: 1px;
  overflow: visible;
}
.bar-fill {
  position: absolute;
  top: 0; left: 0; bottom: 0;
  background: var(--ink);
  border-radius: 1px;
  transition: width 0.3s ease;
}
.bar-fill.fired { background: var(--accent); }
.threshold-mark {
  position: absolute;
  top: -3px; bottom: -3px;
  width: 1px;
  background: var(--muted);
}
.threshold-mark::after {
  content: 'τ';
  position: absolute;
  top: -14px;
  left: -4px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.65rem;
  color: var(--muted);
}

table.compare {
  width: 100%;
  border-collapse: collapse;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.85rem;
  margin-top: 0.8rem;
}
table.compare th, table.compare td {
  padding: 0.5rem 0.7rem;
  text-align: right;
  border-bottom: 1px solid var(--rule);
}
table.compare th:first-child, table.compare td:first-child { text-align: left; }
table.compare th {
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  font-size: 0.72rem;
  letter-spacing: 0.1em;
  border-bottom: 1px solid var(--ink);
}
table.compare tr.mean-row td {
  border-top: 1px solid var(--ink);
  border-bottom: none;
  font-weight: 600;
  color: var(--ink);
}
.gain-big { color: var(--accent); font-weight: 600; }

footer { display: none !important; }
"""

HEADER_MD = """
<div class="eyebrow">V10 · DistilBERT · fine-tuned on Jigsaw</div>

# Multi-label toxic comment classifier

<div class="subhead">Paste a comment. See six independent toxicity judgments and the per-label thresholds that gate them.</div>
"""

WRITEUP_MD = """
## How this was built

**The task.** Jigsaw's *Toxic Comment Classification* dataset: ~160k Wikipedia comments, each tagged with zero or more of six labels — `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`. Multi-label, not multi-class: a comment can light up several at once.

**The progression.** Started with a logistic-regression baseline on TF-IDF, moved through a feed-forward net (V8) and a BiLSTM trained from scratch (V9), and ended on this: a DistilBERT base fine-tuned for three epochs with mixed-precision training on a single T4 (V10).

**Why the jump from V9 to V10 was so big on rare labels.** V9 was a BiLSTM with a 20k-word vocabulary. Aggressive language, slurs, and deliberate misspellings all collapsed to `<UNK>`. DistilBERT uses 30k subword pieces, so the same inputs decompose into pieces the model has actually seen — and it brings billions of words of pretrained knowledge from Wikipedia and BookCorpus. The gain concentrates exactly where V9 was weakest:

<table class="compare">
  <thead>
    <tr><th>Label</th><th>V9 ROC-AUC</th><th>V10 ROC-AUC</th><th>V9 F1</th><th>V10 F1</th><th>Δ F1</th></tr>
  </thead>
  <tbody>
    <tr><td>toxic</td>         <td>0.9725</td><td>0.9861</td><td>0.7930</td><td>0.8360</td><td>+0.043</td></tr>
    <tr><td>severe_toxic</td>  <td>0.9890</td><td>0.9918</td><td>0.4961</td><td>0.5286</td><td>+0.033</td></tr>
    <tr><td>obscene</td>       <td>0.9877</td><td>0.9924</td><td>0.8068</td><td>0.8399</td><td>+0.033</td></tr>
    <tr><td>threat</td>        <td>0.9633</td><td>0.9744</td><td>0.3034</td><td>0.5780</td><td class="gain-big">+0.275</td></tr>
    <tr><td>insult</td>        <td>0.9808</td><td>0.9889</td><td>0.7262</td><td>0.7739</td><td>+0.048</td></tr>
    <tr><td>identity_hate</td> <td>0.9646</td><td>0.9906</td><td>0.3526</td><td>0.6042</td><td class="gain-big">+0.252</td></tr>
    <tr class="mean-row"><td>MEAN</td><td>0.9763</td><td>0.9874</td><td>0.5797</td><td>0.6934</td><td>+0.114</td></tr>
  </tbody>
</table>

**Threshold tuning.** Multi-label sigmoid outputs need per-label cutoffs, and 0.5 is rarely the right one for imbalanced classes. I swept thresholds on the validation set per label and picked the value that maximized F1. Those tuned thresholds (the `τ` marks above) ship inside the checkpoint alongside the weights — the model and its decision rule travel together.

**Honest limitations.** Three things worth flagging. First, thresholds were tuned and reported on the same val split — there's a mild optimistic bias in the F1 numbers. Second, `severe_toxic` F1 sits at 0.53; that label has a fuzzy boundary with `toxic` in the dataset itself, and no amount of fine-tuning fully fixes a labeling problem. Third, the model was trained on English Wikipedia comments — performance on other domains or languages would need to be measured separately, not assumed.

**Stack.** PyTorch · Hugging Face Transformers · Gradio · Hugging Face Spaces.
"""


# ---------------------------------------------------------------------------
# Build the Gradio interface using Blocks (gives layout control vs Interface)
# ---------------------------------------------------------------------------
with gr.Blocks(css=CUSTOM_CSS, title="V10 — Toxic Comment Classifier",
               theme=gr.themes.Base()) as demo:

    gr.Markdown(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown('<div class="eyebrow">Input</div>')
            input_text = gr.Textbox(
                placeholder="Paste a comment here…",
                lines=8,
                value=EXAMPLES[0][0],
                show_label=False,
            )
            classify_btn = gr.Button("Classify →", variant="primary")

            gr.Markdown("**Try an example:**")
            gr.Examples(
                examples=EXAMPLES,
                inputs=input_text,
                label="",
            )

        with gr.Column(scale=1):
            gr.Markdown('<div class="eyebrow">V10 predictions</div>')
            verdict_out = gr.Markdown("### Click *Classify* to run V10")
            bars_out = gr.HTML(_build_empty_bars())
            gr.Markdown(
                '<div style="font-family: \'JetBrains Mono\', monospace; '
                'font-size: 0.72rem; color: var(--muted); margin-top: 0.5rem;">'
                'τ = per-label decision threshold, tuned on validation set.'
                '</div>'
            )

    gr.Markdown("---")
    gr.Markdown(WRITEUP_MD)

    # Wire up: clicking the button (or pressing Enter in the textbox)
    # calls classify() and updates the two output components.
    classify_btn.click(fn=classify, inputs=input_text, outputs=[verdict_out, bars_out])
    input_text.submit(fn=classify, inputs=input_text, outputs=[verdict_out, bars_out])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
