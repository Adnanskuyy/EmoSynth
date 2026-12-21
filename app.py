"""EmoSynth — local demo app for the guardrail-winning checkpoint (arm 3).

Serves a Gradio web UI at http://127.0.0.1:7860 — local only, no hosting.
The same app deploys to a Hugging Face Space later by changing launch()
arguments.

Usage:
  uv run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.meld import LABELS  # noqa: E402

MODEL_DIR = ROOT / "models" / "arm3"

_device = "cuda" if torch.cuda.is_available() else "cpu"
_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
_model.to(_device).eval()
print(f"[app] loaded {MODEL_DIR} on {_device}")


@torch.no_grad()
def predict(text: str) -> dict[str, float]:
    inputs = _tokenizer(
        text, return_tensors="pt", truncation=True, max_length=128
    ).to(_device)
    logits = _model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].float().cpu()
    return {label: float(p) for label, p in zip(LABELS, probs)}


EXAMPLES = [
    ["Oh my God, she actually said yes! I can't stop smiling!"],
    ["You did WHAT with my sandwich?! I literally labeled it!"],
    ["I don't know if I can keep doing this anymore..."],
    ["Wait... is that mold? In my coffee?!"],
    ["The boss wants to see me in his office. Today. Right now."],
    ["You got the job?! No way, that's incredible!"],
    ["The meeting moved to 3pm in conference room B."],
]

if __name__ == "__main__":
    import gradio as gr

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Textbox(
            lines=2,
            placeholder="Type an English utterance (casual spoken style works best)…",
            label="Utterance",
        ),
        outputs=gr.Label(num_top_classes=7, label="Emotion"),
        title="EmoSynth — Emotion Recognition in Conversation",
        description=(
            "ModernBERT-base fine-tuned on MELD + 2,444 filtered LLM-generated "
            "minority-class dialogues (the experiment's winning recipe). "
            "7 classes: anger, disgust, fear, joy, neutral, sadness, surprise. "
            "Local demo — nothing leaves this machine."
        ),
        examples=EXAMPLES,
        allow_flagging="never",
    )
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
