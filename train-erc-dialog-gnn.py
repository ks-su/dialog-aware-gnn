"""train_erc_dialog_gnn.py
Full training script with Dialog-Aware GNN (single file, zero utils.py changes).
GNN fully replaces text concatenation for context modeling.
"""

import argparse
import glob
import json
import logging
import os
from collections import Counter
from typing import List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    RobertaPreTrainedModel,
    RobertaModel,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

# ========================== 1. Replace ErcTextDataset via inheritance ==========================
import utils as _utils_module
from utils import compute_metrics, get_num_classes

_OriginalErcTextDataset = _utils_module.ErcTextDataset


class DialogErcTextDataset(_OriginalErcTextDataset):
    def __init__(self, *args, **kwargs):
        self._init_args = args
        self._init_kwargs = kwargs.copy()

        super().__init__(*args, **kwargs)

        self._speaker_map: Dict[Any, int] = {}
        self._dialog_map: Dict[Any, int] = {}
        self._speaker_counter = 0
        self._dialog_counter = 0
        self._utterance_positions: Dict[int, int] = {}
        self._raw_data = None

        raw_data = self._probe_internal_data()

        if raw_data is None:
            raw_data = self._load_from_disk_fallback()

        self._raw_data = raw_data

        if raw_data is not None:
            self._build_mappings(raw_data)
        else:
            logging.warning(
                "[PATCH] No data found via any method. "
                "dialog_ids/speaker_ids will fallback to idx-based defaults. "
                "GNN will degrade to self-loops."
            )

    def _probe_internal_data(self):
        for attr in ("data", "features", "_data", "dataset", "samples", "utterances", "dialogs", "_utterances"):
            if hasattr(self, attr):
                candidate = getattr(self, attr)
                if isinstance(candidate, (list, tuple)) and len(candidate) > 0:
                    logging.info(f"[PATCH] Found internal data via '{attr}', len={len(candidate)}")
                    return candidate

        for attr in ("df", "_df", "dataframe"):
            if hasattr(self, attr):
                candidate = getattr(self, attr)
                if hasattr(candidate, "to_dict") and callable(getattr(candidate, "to_dict")):
                    try:
                        records = candidate.to_dict("records")
                        if len(records) > 0:
                            logging.info(f"[PATCH] Found internal data via pandas '{attr}', len={len(records)}")
                            return records
                    except Exception:
                        pass

        for attr, val in self.__dict__.items():
            if isinstance(val, (list, tuple)) and len(val) > 0:
                first = val[0]
                if isinstance(first, dict) and any(
                    k in first for k in ["Dialogue_ID", "dialogue_id", "Speaker", "speaker", "Utterance", "utterance"]
                ):
                    logging.info(f"[PATCH] Found internal data via deep scan '{attr}', len={len(val)}")
                    return val
            elif hasattr(val, "to_dict") and callable(getattr(val, "to_dict")):
                try:
                    records = val.to_dict("records")
                    if len(records) > 0 and isinstance(records[0], dict):
                        if any(k in records[0] for k in ["Dialogue_ID", "dialogue_id", "Speaker", "speaker"]):
                            logging.info(f"[PATCH] Found internal data via deep scan DataFrame '{attr}', len={len(records)}")
                            return records
                except Exception:
                    pass

        return None

    def _load_from_disk_fallback(self):
        DATASET = self._init_kwargs.get('DATASET')
        SPLIT = self._init_kwargs.get('SPLIT')
        ROOT_DIR = self._init_kwargs.get('ROOT_DIR', './multimodal-datasets/')

        if DATASET is None and len(self._init_args) > 0:
            DATASET = self._init_args[0]
        if SPLIT is None and len(self._init_args) > 1:
            SPLIT = self._init_args[1]
        if ROOT_DIR is None and len(self._init_args) > 5:
            ROOT_DIR = self._init_args[5]

        if DATASET is None or SPLIT is None:
            logging.warning("[PATCH] Cannot determine DATASET/SPLIT from init params for disk fallback")
            return None

        path_patterns = [
            os.path.join(ROOT_DIR, DATASET, "raw-texts", SPLIT, "*.json"),
            os.path.join(ROOT_DIR, DATASET, "raw_texts", SPLIT, "*.json"),
            os.path.join(ROOT_DIR, DATASET, SPLIT, "*.json"),
            os.path.join(ROOT_DIR, DATASET.lower(), "raw-texts", SPLIT, "*.json"),
            os.path.join(ROOT_DIR, DATASET.lower(), SPLIT, "*.json"),
        ]

        json_files = []
        for pattern in path_patterns:
            files = sorted(glob.glob(pattern))
            if files:
                json_files = files
                logging.info(f"[PATCH] Disk fallback: found {len(files)} JSON files via pattern: {pattern}")
                break

        if not json_files:
            logging.warning(f"[PATCH] No JSON files found for {DATASET}/{SPLIT} in {ROOT_DIR}")
            return None

        raw_data = []
        for jf in json_files:
            try:
                with open(jf, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        raw_data.extend(data)
                    elif isinstance(data, dict):
                        raw_data.append(data)
            except Exception as e:
                logging.warning(f"[PATCH] Failed to read {jf}: {e}")

        if raw_data:
            logging.info(f"[PATCH] Disk fallback: loaded {len(raw_data)} utterances from {len(json_files)} files")
        return raw_data if raw_data else None

    def _build_mappings(self, raw_data):
        speaker_counts = Counter()
        dialog_counts = Counter()

        for idx, raw in enumerate(raw_data):
            dlg = self._extract_field(raw, ["dialog_id", "Dialogue_ID", "episode_id", "conversation_id", "dialogue_id"])
            spk = self._extract_field(raw, ["speaker", "Speaker", "speaker_id", "speaker_name", "utterance_speaker"])

            if dlg is not None:
                dialog_counts[dlg] += 1
            if spk is not None:
                speaker_counts[spk] += 1

        # Build dialog map (keep all dialogs)
        for dlg in dialog_counts:
            if isinstance(dlg, str) and dlg not in self._dialog_map:
                self._dialog_map[dlg] = self._dialog_counter
                self._dialog_counter += 1
            elif isinstance(dlg, int) and dlg not in self._dialog_map:
                self._dialog_map[dlg] = dlg

        # Speaker frequency filtering: threshold >= 3, index 0 = UNK
        self._speaker_map = {}
        self._speaker_counter = 1  # 0 reserved for UNK
        for spk, count in speaker_counts.items():
            if count >= 3:
                if isinstance(spk, str):
                    self._speaker_map[spk] = self._speaker_counter
                    self._speaker_counter += 1
                elif isinstance(spk, int):
                    self._speaker_map[spk] = self._speaker_counter
                    self._speaker_counter += 1

        logging.info(
            f"[PATCH] Speaker filtering: {len(speaker_counts)} total -> "
            f"{self._speaker_counter - 1} kept (threshold=3), 1 UNK"
        )

        # Pass 2: utterance positions within each dialog
        dialog_pos_counter: Dict[int, int] = {}
        for idx, raw in enumerate(raw_data):
            dlg = self._extract_field(raw, ["dialog_id", "Dialogue_ID", "episode_id", "conversation_id", "dialogue_id"])
            dlg_int = self._dialog_map.get(dlg, idx) if dlg is not None else idx
            if dlg_int not in dialog_pos_counter:
                dialog_pos_counter[dlg_int] = 0
            self._utterance_positions[idx] = dialog_pos_counter[dlg_int]
            dialog_pos_counter[dlg_int] += 1

        logging.info(
            f"[PATCH] Built mappings: {len(self._dialog_map)} dialogs, "
            f"{self._speaker_counter} speakers (including UNK), "
            f"{len(self._utterance_positions)} positions"
        )

    def _extract_field(self, raw, field_names):
        if isinstance(raw, dict):
            for fn in field_names:
                if fn in raw:
                    return raw[fn]
            raw_lower = {k.lower(): v for k, v in raw.items()}
            for fn in field_names:
                if fn.lower() in raw_lower:
                    return raw_lower[fn.lower()]
        else:
            for fn in field_names:
                if hasattr(raw, fn):
                    return getattr(raw, fn)
                if hasattr(raw, fn.lower()):
                    return getattr(raw, fn.lower())
                capitalized = ''.join([w.capitalize() for w in fn.split('_')])
                if hasattr(raw, capitalized):
                    return getattr(raw, capitalized)
        return None

    def _get_dialog_id(self, raw, fallback_idx):
        dlg = self._extract_field(raw, ["dialog_id", "Dialogue_ID", "episode_id", "conversation_id", "dialogue_id"])
        if dlg is None:
            return fallback_idx
        if isinstance(dlg, str):
            return self._dialog_map.get(dlg, fallback_idx)
        return int(dlg)

    def _get_speaker_id(self, raw, fallback=0):
        spk = self._extract_field(raw, ["speaker", "Speaker", "speaker_id", "speaker_name", "utterance_speaker"])
        if spk is None:
            return fallback
        if isinstance(spk, str):
            return self._speaker_map.get(spk, 0)  # 0 = UNK for rare speakers
        return self._speaker_map.get(spk, 0)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)

        dialog_id = idx
        speaker_id = 0
        position = 0

        if self._raw_data is not None and idx < len(self._raw_data):
            raw = self._raw_data[idx]
            dialog_id = self._get_dialog_id(raw, idx)
            speaker_id = self._get_speaker_id(raw, 0)
            position = self._utterance_positions.get(idx, 0)

        item["dialog_ids"] = torch.tensor(dialog_id, dtype=torch.long)
        item["speaker_ids"] = torch.tensor(speaker_id, dtype=torch.long)
        item["utterance_positions"] = torch.tensor(position, dtype=torch.long)

        return item

    def get_num_speakers(self):
        return max(self._speaker_counter, 1)


_utils_module.ErcTextDataset = DialogErcTextDataset
# ============================================================================================


# ========================== 2. GNN Model ==========================

class DialogAwareGATLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)
        self.W_o = nn.Linear(hidden_size, hidden_size)

        self.edge_bias = nn.Parameter(torch.zeros(3, num_heads))
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x, dialog_ids, speaker_ids=None, utterance_positions=None):
        B, D = x.shape
        H, d = self.num_heads, self.head_dim

        Q = self.W_q(x).view(B, H, d)
        K = self.W_k(x).view(B, H, d)
        V = self.W_v(x).view(B, H, d)

        scores = torch.einsum("bhd,chd->bhc", Q, K) / (d ** 0.5)

        # Mask 1: different dialogs
        dialog_mask = dialog_ids.unsqueeze(0) != dialog_ids.unsqueeze(1)
        dialog_mask = dialog_mask.unsqueeze(1).expand(-1, H, -1)
        scores = scores.masked_fill(dialog_mask, float("-inf"))

        # NOTE: future_mask REMOVED - GNN is bidirectional to match original text concatenation

        # Mask 2: speaker-aware edge bias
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


class DialogAwareEmoBERTa(RobertaPreTrainedModel):
    def __init__(self, config, num_speakers=10, gnn_heads=4, gnn_layers=2):  # default 2 layers
        super().__init__(config)
        self.num_labels = config.num_labels

        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.speaker_embeddings = nn.Embedding(num_speakers, config.hidden_size)

        self.gnn_layers = nn.ModuleList([
            DialogAwareGATLayer(config.hidden_size, num_heads=gnn_heads, dropout=config.hidden_dropout_prob)
            for _ in range(gnn_layers)
        ])

        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, inputs_embeds=None, labels=None,
                output_attentions=None, output_hidden_states=None, return_dict=None,
                dialog_ids=None, speaker_ids=None, utterance_positions=None):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.roberta(
            input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        cls_output = outputs.last_hidden_state[:, 0, :]

        if speaker_ids is not None:
            cls_output = cls_output + self.speaker_embeddings(speaker_ids)

        if dialog_ids is not None:
            for gnn in self.gnn_layers:
                cls_output = gnn(cls_output, dialog_ids, speaker_ids, utterance_positions)

        logits = self.classifier(cls_output)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss, logits=logits,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )


# ========================== 3. Data Collator ==========================

class DialogDataCollator(DataCollatorWithPadding):
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = super().__call__(features)
        if "dialog_ids" in features[0]:
            batch["dialog_ids"] = torch.stack([f["dialog_ids"] for f in features])
        if "speaker_ids" in features[0]:
            batch["speaker_ids"] = torch.stack([f["speaker_ids"] for f in features])
        if "utterance_positions" in features[0]:
            batch["utterance_positions"] = torch.stack([f["utterance_positions"] for f in features])
        return batch


# ========================== 4. Training Script ==========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def main(
    OUTPUT_DIR: str,
    SEED: int,
    DATASET: str,
    BATCH_SIZE: int,
    model_checkpoint: str,
    roberta: str,
    speaker_mode: str,
    num_past_utterances: int,
    num_future_utterances: int,
    NUM_TRAIN_EPOCHS: int,
    WEIGHT_DECAY: float,
    WARMUP_RATIO: float,
    **kwargs,
):
    NUM_CLASSES = get_num_classes(DATASET)

    with open(os.path.join(OUTPUT_DIR, "hp.json"), "r") as stream:
        hp_best = json.load(stream)

    LEARNING_RATE = hp_best["learning_rate"]
    logging.info(f"(LOADED) best hyper parameters: {hp_best}")

    OUTPUT_DIR = OUTPUT_DIR.replace("-seed-42", f"-seed-{SEED}")

    if model_checkpoint is None:
        model_checkpoint = f"roberta-{roberta}"

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        load_best_model_at_end=True,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        metric_for_best_model="eval_f1_weighted",
        greater_is_better=True,
    )

    ROOT_DIR = "./multimodal-datasets/"

    ds_train = _utils_module.ErcTextDataset(
        DATASET=DATASET, SPLIT="train", speaker_mode=speaker_mode,
        num_past_utterances=num_past_utterances, num_future_utterances=num_future_utterances,
        model_checkpoint=model_checkpoint, ROOT_DIR=ROOT_DIR, SEED=SEED,
    )
    ds_val = _utils_module.ErcTextDataset(
        DATASET=DATASET, SPLIT="val", speaker_mode=speaker_mode,
        num_past_utterances=num_past_utterances, num_future_utterances=num_future_utterances,
        model_checkpoint=model_checkpoint, ROOT_DIR=ROOT_DIR, SEED=SEED,
    )
    ds_test = _utils_module.ErcTextDataset(
        DATASET=DATASET, SPLIT="test", speaker_mode=speaker_mode,
        num_past_utterances=num_past_utterances, num_future_utterances=num_future_utterances,
        model_checkpoint=model_checkpoint, ROOT_DIR=ROOT_DIR, SEED=SEED,
    )

    num_speakers = ds_train.get_num_speakers()
    logging.info(f"[INIT] Detected speakers: {num_speakers}")

    sample = ds_train[0]
    logging.info(f"[DIAG] keys={sample.keys()}")
    logging.info(f"[DIAG] dialog_ids={sample['dialog_ids'].item()}, speaker_ids={sample['speaker_ids'].item()}, pos={sample['utterance_positions'].item()}")

    if len(ds_train) >= 8:
        dids = [ds_train[i]['dialog_ids'].item() for i in range(8)]
        sids = [ds_train[i]['speaker_ids'].item() for i in range(8)]
        logging.info(f"[DIAG] first 8 dialog_ids={dids}")
        logging.info(f"[DIAG] first 8 speaker_ids={sids}")
        logging.info(f"[DIAG] unique dialogs in first 8={len(set(dids))} (want << 8)")

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)

    gnn_heads = kwargs.get("gnn_heads", 4)
    gnn_layers = kwargs.get("gnn_layers", 2)  # default 2 layers

    config = AutoConfig.from_pretrained(model_checkpoint, num_labels=NUM_CLASSES)
    model = DialogAwareEmoBERTa.from_pretrained(
        model_checkpoint, config=config,
        num_speakers=max(num_speakers, 10),
        gnn_heads=gnn_heads, gnn_layers=gnn_layers,
    )

    logging.info(f"Training Dialog-Aware EmoBERTa (speakers={num_speakers}, heads={gnn_heads}, layers={gnn_layers})")

    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds_train, eval_dataset=ds_val,
        tokenizer=tokenizer, compute_metrics=compute_metrics,
        data_collator=DialogDataCollator(tokenizer),
    )

    trainer.train()

    logging.info("eval ...")
    val_results = trainer.evaluate()
    with open(os.path.join(OUTPUT_DIR, "val-results.json"), "w") as stream:
        json.dump(val_results, stream, indent=4)
    logging.info(f"eval results: {val_results}")

    if len(ds_test) != 0:
        logging.info("test ...")
        test_results = trainer.predict(ds_test)
        with open(os.path.join(OUTPUT_DIR, "test-results.json"), "w") as stream:
            json.dump(test_results.metrics, stream, indent=4)
        logging.info(f"test results: {test_results.metrics}")

    torch.save(trainer.model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="erc with Dialog-Aware GNN")
    parser.add_argument("--OUTPUT-DIR", type=str)
    parser.add_argument("--SEED", type=int)
    args = parser.parse_args()
    args = vars(args)

    with open("./train-erc-text.yaml", "r") as stream:
        args_ = yaml.safe_load(stream)
    for key, val in args_.items():
        args[key] = val

    logging.info(f"arguments: {args}")
    main(**args)