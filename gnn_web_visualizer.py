"""
gnn_web_visualizer.py
Web-based visualization for ERC (no Qt required)
Usage: python gnn_web_visualizer.py --model_path ./results/meld_gnn_seed42/best_model.pt
"""

import argparse
import os
from dataclasses import dataclass
from typing import List, Optional
from collections import Counter

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

try:
    import gradio as gr
except ImportError:
    print("Installing gradio...")
    import subprocess
    subprocess.check_call(["pip", "install", "gradio"])
    import gradio as gr

# Emotion configuration
EMOTIONS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
EMOTION_COLORS = {
    "neutral": "#95a5a6",
    "joy": "#f1c40f",
    "surprise": "#e67e22",
    "anger": "#e74c3c",
    "sadness": "#3498db",
    "disgust": "#9b59b6",
    "fear": "#2ecc71",
}
EMOTION_ICONS = {
    "neutral": "😐",
    "joy": "😊",
    "surprise": "😲",
    "anger": "😠",
    "sadness": "😢",
    "disgust": "🤢",
    "fear": "😨",
}


@dataclass
class Utterance:
    text: str
    speaker: str
    emotion: Optional[str] = None
    confidence: Optional[float] = None


# ======================= GNN Model Definitions =======================
class DialogAwareGATLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.W_q = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_k = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_v = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_o = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.edge_bias = torch.nn.Parameter(torch.zeros(3, num_heads))
        self.dropout = torch.nn.Dropout(dropout)
        self.layer_norm = torch.nn.LayerNorm(hidden_size)

    def forward(self, x, dialog_ids, speaker_ids=None):
        B, D = x.shape
        H, d = self.num_heads, self.head_dim
        Q = self.W_q(x).view(B, H, d)
        K = self.W_k(x).view(B, H, d)
        V = self.W_v(x).view(B, H, d)
        scores = torch.einsum("bhd,chd->bhc", Q, K) / (d ** 0.5)
        dialog_mask = dialog_ids.unsqueeze(0) != dialog_ids.unsqueeze(1)
        dialog_mask = dialog_mask.unsqueeze(1).expand(-1, H, -1)
        scores = scores.masked_fill(dialog_mask, float("-inf"))
        if speaker_ids is not None:
            same_speaker = (speaker_ids.unsqueeze(0) == speaker_ids.unsqueeze(1))
            self_loop = torch.eye(B, device=x.device, dtype=torch.bool)
            edge_type = torch.where(self_loop, 0, torch.where(same_speaker, 1, 2))
            bias = F.embedding(edge_type, self.edge_bias)
            bias = bias.permute(0, 2, 1)
            scores = scores + bias
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum("bhc,chd->bhd", attn, V)
        out = out.reshape(B, D)
        out = self.W_o(out)
        return self.layer_norm(x + self.dropout(out))


class DialogAwareEmoBERTa(torch.nn.Module):
    def __init__(self, config, num_speakers=10, gnn_heads=2, gnn_layers=1):
        super().__init__()
        from transformers import RobertaModel
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.speaker_embeddings = torch.nn.Embedding(num_speakers, config.hidden_size)
        self.gnn_layers = torch.nn.ModuleList([
            DialogAwareGATLayer(config.hidden_size, num_heads=gnn_heads, dropout=config.hidden_dropout_prob)
            for _ in range(gnn_layers)
        ])
        self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, input_ids, attention_mask, dialog_ids, speaker_ids=None):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        if speaker_ids is not None:
            cls_output = cls_output + self.speaker_embeddings(speaker_ids)
        if dialog_ids is not None:
            for gnn in self.gnn_layers:
                cls_output = gnn(cls_output, dialog_ids, speaker_ids)
        logits = self.classifier(cls_output)
        return logits


# ======================= ERC Model Wrapper =======================
class ERCModel:
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        self.emotions = EMOTIONS

        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get('state_dict', checkpoint)

        num_speakers = state_dict['speaker_embeddings.weight'].shape[0]
        gnn_layers_count = max(
            int(key.split('.')[1]) for key in state_dict if key.startswith('gnn_layers.')
        ) + 1 if any(key.startswith('gnn_layers.') for key in state_dict) else 1
        gnn_heads = state_dict['gnn_layers.0.edge_bias'].shape[1]

        print(f"Detected: num_speakers={num_speakers}, gnn_heads={gnn_heads}, gnn_layers={gnn_layers_count}")

        config = AutoConfig.from_pretrained("roberta-base", num_labels=len(self.emotions))
        self.model = DialogAwareEmoBERTa(
            config,
            num_speakers=num_speakers,
            gnn_heads=gnn_heads,
            gnn_layers=gnn_layers_count
        )

        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing keys (random init): {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys (ignored): {unexpected_keys}")

        self.model.to(self.device)
        self.model.eval()

        self.speaker_map = {}
        self.dialog_map = {}

    def predict_utterances(self, utterances: List[Utterance]) -> List[Utterance]:
        if not utterances:
            return []

        texts = [u.text for u in utterances]
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        dialog_id = 0
        dialog_ids = torch.full((len(utterances),), dialog_id, dtype=torch.long, device=self.device)

        self.speaker_map.clear()
        speaker_ids_list = []
        for u in utterances:
            if u.speaker not in self.speaker_map:
                self.speaker_map[u.speaker] = len(self.speaker_map) + 1
            speaker_ids_list.append(self.speaker_map[u.speaker])
        speaker_ids = torch.tensor(speaker_ids_list, dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask, dialog_ids, speaker_ids)
            probs = F.softmax(logits, dim=-1)

        for i, utt in enumerate(utterances):
            pred_id = torch.argmax(probs[i]).item()
            utt.emotion = self.emotions[pred_id]
            utt.confidence = probs[i][pred_id].item()

        return utterances


# ======================= Visualizer =======================
class ERCVisualizer:
    def __init__(self, model_path: str):
        self.model = ERCModel(model_path)

    def analyze_dialog(self, dialog_text: str, mode: str) -> str:
        """Generate HTML based on selected mode: 'card' or 'table'"""
        if not dialog_text.strip():
            return "<p>Please enter dialog text.</p>"

        lines = dialog_text.strip().split('\n')
        utterances = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if ':' in line:
                speaker, text = line.split(':', 1)
                utterances.append(Utterance(speaker=speaker.strip(), text=text.strip()))
            else:
                utterances.append(Utterance(speaker="Unknown", text=line))

        utterances = self.model.predict_utterances(utterances)

        if mode == "card":
            return self._generate_card_html(utterances)
        else:
            return self._generate_table_html(utterances)

    def _generate_card_html(self, utterances: List[Utterance]) -> str:
        # Grid layout: two cards per row, responsive
        html = """
        <style>
            .dialog-container { font-family: Arial, sans-serif; max-width: 1000px; margin: 0 auto; }
            .cards-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin-bottom: 30px; }
            .utterance { display: flex; align-items: flex-start; padding: 12px;
                        border-radius: 8px; background: #f8f9fa; height: 100%; box-sizing: border-box; }
            .emotion-icon { font-size: 32px; margin-right: 12px; min-width: 40px; text-align: center; }
            .content { flex: 1; }
            .speaker { font-weight: bold; color: #2c3e50; margin-bottom: 5px; }
            .text { color: #34495e; word-wrap: break-word; white-space: normal; line-height: 1.4; }
            .emotion-tag { display: inline-block; padding: 3px 10px; border-radius: 12px;
                         color: white; font-size: 12px; font-weight: bold; margin-top: 5px; }
            .confidence { color: #7f8c8d; font-size: 11px; margin-left: 5px; }
            .stats { margin-top: 20px; padding: 15px; background: #ecf0f1; border-radius: 8px; }
            .stat-bar { height: 20px; border-radius: 10px; margin: 5px 0; }
            @media (max-width: 700px) {
                .cards-grid { grid-template-columns: 1fr; }
            }
        </style>
        <div class="dialog-container">
            <h2 style="font-weight: bold; font-size: 25px;">Dialog Emotion Analysis (Card View)</h2>
            <div class="cards-grid">
        """

        for utt in utterances:
            color = EMOTION_COLORS.get(utt.emotion, "#95a5a6")
            icon = EMOTION_ICONS.get(utt.emotion, "❓")
            html += f"""
                <div class="utterance">
                    <div class="emotion-icon">{icon}</div>
                    <div class="content">
                        <div class="speaker">{utt.speaker}</div>
                        <div class="text">{utt.text}</div>
                        <span class="emotion-tag" style="background: {color};">
                            {utt.emotion.upper()}
                        </span>
                        <span class="confidence">{utt.confidence:.1%}</span>
                    </div>
                </div>
            """
        html += """
            </div>
        """

        counts = Counter([u.emotion for u in utterances])
        total = len(utterances)
        html += '<div class="stats"><h3>📊 Emotion Distribution</h3>'
        for emotion, count in sorted(counts.items(), key=lambda x: -x[1]):
            pct = count / total * 100
            color = EMOTION_COLORS.get(emotion, "#95a5a6")
            html += f"""
            <div style="display: flex; align-items: center; margin: 8px 0;">
                <span style="width: 80px;">{EMOTION_ICONS.get(emotion, '')} {emotion}</span>
                <div style="flex: 1; background: #ddd; border-radius: 10px; margin: 0 10px;">
                    <div class="stat-bar" style="width: {pct}%; background: {color};"></div>
                </div>
                <span>{count} ({pct:.1f}%)</span>
            </div>
            """
        html += '</div></div>'
        return html

    def _generate_table_html(self, utterances: List[Utterance]) -> str:
        html = '<div style="font-family: Arial; max-width: 800px; margin: 20px auto;">'
        html += '<h2 style="font-weight: bold; font-size: 25px;">Dialog Emotion Analysis (Table View)</h2>'
        html += '<table style="width: 100%; border-collapse: collapse; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">'
        html += '<tr style="background: #a8d0e6;">'
        html += '<th style="padding: 10px; text-align: center;">Speaker</th>'
        html += '<th style="padding: 10px; text-align: center;">Utterance</th>'
        html += '<th style="padding: 10px; text-align: center;">Predicted</th>'
        html += '<th style="padding: 10px; text-align: center;">Confidence</th>'
        html += '</tr>'
        for utt in utterances:
            icon = EMOTION_ICONS.get(utt.emotion, '')
            html += f"""
            <tr style="border-bottom: 1px solid #ddd;">
                <td style="padding: 10px; text-align: center; font-weight: bold;">{utt.speaker}</td>
                <td style="padding: 10px; text-align: center;">{utt.text[:100]}{'...' if len(utt.text) > 100 else ''}</td>
                <td style="padding: 10px; text-align: center;">{icon} {utt.emotion}</td>
                <td style="padding: 10px; text-align: center;">{utt.confidence:.1%}</td>
            </tr>
            """
        html += '</table></div>'
        return html


# ======================= Gradio Interface =======================
def create_interface(visualizer: ERCVisualizer):
    # Example dialog with strong, easily recognizable emotions (not loaded by default)
    example_dialog = """Alice: I won the lottery! I'm absolutely thrilled and can't stop smiling!
Bob: That's fantastic! I'm so happy for you!
Carol: I hate you! You ruined my life!
Eve: Everything is falling apart. I've been crying for hours, I feel so hopeless.
Frank: Get that disgusting thing away from me! It's making me sick!
Grace: The weather forecast says cloudy with a chance of rain.
Harry: Oh my god, a spider just crawled on my arm! Help me!"""

    # Add CSS to hide the footer
    with gr.Blocks(title="ERC Visualization", css="footer {display: none !important;}") as demo:
        # Centered title and description with negative top margin to move it upward
        gr.HTML("""
        <div style="text-align: center; margin-top: -15px;">
            <h1 style="font-size: 42px; font-weight: bold;">🎭 Emotion Recognition in Conversation (ERC)</h1>
            <p style="font-size: 24px;">
                <strong>Model</strong>: Dialog-Aware GNN &nbsp;|&nbsp; 
                <strong>2026.06.11</strong>
            </p>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="Dialog Input",
                    placeholder="Speaker: Utterance\nAnother: Response...",
                    value="",
                    lines=12
                )
                mode_radio = gr.Radio(
                    choices=["card", "table"],
                    label="Display Mode",
                    value="card",
                    info="Choose card view (with emotion distribution chart) or table view"
                )
                analyze_btn = gr.Button("🔍 Analyze Emotions", variant="primary")
                example_btn = gr.Button("📋 Load Example")
            with gr.Column(scale=2):
                output_html = gr.HTML(label="Analysis Result")

        analyze_btn.click(
            fn=visualizer.analyze_dialog,
            inputs=[input_text, mode_radio],
            outputs=output_html
        )

        example_btn.click(
            fn=lambda: example_dialog,
            outputs=input_text
        ).then(
            fn=visualizer.analyze_dialog,
            inputs=[input_text, mode_radio],
            outputs=output_html
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="ERC Web Visualizer")
    parser.add_argument("--model_path", type=str, default="./best_model.pt")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    visualizer = ERCVisualizer(args.model_path)
    demo = create_interface(visualizer)

    print(f"🚀 Starting server at http://localhost:{args.port}")
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()