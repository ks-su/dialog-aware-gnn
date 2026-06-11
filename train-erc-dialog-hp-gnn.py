"""Hyperparameter tuning script with Dialog-Aware GNN (minimal memory)"""
import argparse
import gc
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
from utils import get_num_classes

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

    def _probe_internal_data(self):
        for attr in ("data", "features", "_data", "dataset", "samples", "utterances", "dialogs", "_utterances"):
            if hasattr(self, attr):
                candidate = getattr(self, attr)
                if isinstance(candidate, (list, tuple)) and len(candidate) > 0:
                    return candidate
        for attr in ("df", "_df", "dataframe"):
            if hasattr(self, attr):
                candidate = getattr(self, attr)
                if hasattr(candidate, "to_dict"):
                    try:
                        records = candidate.to_dict("records")
                        if len(records) > 0:
                            return records
                    except Exception:
                        pass
        for attr, val in self.__dict__.items():
            if isinstance(val, (list, tuple)) and len(val) > 0:
                first = val[0]
                if isinstance(first, dict) and any(k in first for k in ["Dialogue_ID", "Speaker", "Utterance"]):
                    return val
            elif hasattr(val, "to_dict"):
                try:
                    records = val.to_dict("records")
                    if len(records) > 0 and isinstance(records[0], dict):
                        if any(k in records[0] for k in ["Dialogue_ID", "Speaker"]):
                            return records
                except Exception:
                    pass
        return None

    def _load_from_disk_fallback(self):
        DATASET = self._init_kwargs.get('DATASET') or (self._init_args[0] if len(self._init_args) > 0 else None)
        SPLIT = self._init_kwargs.get('SPLIT') or (self._init_args[1] if len(self._init_args) > 1 else None)
        ROOT_DIR = self._init_kwargs.get('ROOT_DIR', './multimodal-datasets/')

        if DATASET is None or SPLIT is None:
            return None

        for pattern in [
            os.path.join(ROOT_DIR, DATASET, "raw-texts", SPLIT, "*.json"),
            os.path.join(ROOT_DIR, DATASET, SPLIT, "*.json"),
            os.path.join(ROOT_DIR, DATASET.lower(), "raw-texts", SPLIT, "*.json"),
        ]:
            files = sorted(glob.glob(pattern))
            if files:
                raw_data = []
                for jf in files:
                    try:
                        with open(jf, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                raw_data.extend(data)
                            else:
                                raw_data.append(data)
                    except Exception:
                        pass
                return raw_data if raw_data else None
        return None

    def _build_mappings(self, raw_data):
        speaker_counts = Counter()
        for raw in raw_data:
            spk = self._extract_field(raw, ["speaker", "Speaker", "speaker_id"])
            if spk is not None:
                speaker_counts[spk] += 1

        for spk, count in speaker_counts.items():
            if count >= 3:
                if isinstance(spk, str):
                    self._speaker_map[spk] = self._speaker_counter
                    self._speaker_counter += 1
                elif isinstance(spk, int):
                    self._speaker_map[spk] = self._speaker_counter
                    self._speaker_counter += 1

        dialog_pos_counter: Dict[int, int] = {}
        for idx, raw in enumerate(raw_data):
            dlg = self._extract_field(raw, ["dialog_id", "Dialogue_ID", "episode_id"])
            dlg_int = self._dialog_map.get(dlg, idx) if dlg is not None else idx
            if dlg_int not in dialog_pos_counter:
                dialog_pos_counter[dlg_int] = 0
            self._utterance_positions[idx] = dialog_pos_counter[dlg_int]
            dialog_pos_counter[dlg_int] += 1

    def _extract_field(self, raw, field_names):
        if isinstance(raw, dict):
            for fn in field_names:
                if fn in raw:
                    return raw[fn]
            raw_lower = {k.lower(): v for k, v in raw.items()}
            for fn in field_names:
                if fn.lower() in raw_lower:
                    return raw_lower[fn.lower()]
        return None

    def _get_dialog_id(self, raw, fallback_idx):
        dlg = self._extract_field(raw, ["dialog_id", "Dialogue_ID", "episode_id"])
        if dlg is None:
            return fallback_idx
        return self._dialog_map.get(dlg, fallback_idx) if isinstance(dlg, str) else int(dlg)

    def _get_speaker_id(self, raw, fallback=0):
        spk = self._extract_field(raw, ["speaker", "Speaker", "speaker_id"])
        if spk is None:
            return fallback
        return self._speaker_map.get(spk, 0) if isinstance(spk, str) else self._speaker_map.get(spk, 0)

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


# ========================== 2. GNN Model (frozen RoBERTa, tiny GNN) ==========================

class TinyGNN(nn.Module):
    """Minimal GNN: single linear projection + mean pooling over dialog neighbors."""
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x, dialog_ids):
        B, D = x.shape
        # Build adjacency: same dialog = 1, else 0
        adj = (dialog_ids.unsqueeze(0) == dialog_ids.unsqueeze(1)).float()  # [B, B]
        # Normalize by degree
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj = adj / degree
        # Mean pool neighbors
        neighbor = torch.matmul(adj, x)  # [B, D]
        out = self.proj(neighbor)
        return self.layer_norm(x + self.dropout(out))


class DialogAwareEmoBERTa(RobertaPreTrainedModel):
    def __init__(self, config, num_speakers=10):
        super().__init__(config)
        self.num_labels = config.num_labels

        self.roberta = RobertaModel(config, add_pooling_layer=False)
        # Freeze RoBERTa to save memory
        for param in self.roberta.parameters():
            param.requires_grad = False

        self.speaker_embeddings = nn.Embedding(num_speakers, config.hidden_size)
        self.gnn = TinyGNN(config.hidden_size, dropout=config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, inputs_embeds=None, labels=None,
                output_attentions=None, output_hidden_states=None, return_dict=None,
                dialog_ids=None, speaker_ids=None, utterance_positions=None):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        with torch.no_grad():
            outputs = self.roberta(
                input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        cls_output = outputs.last_hidden_state[:, 0, :].detach()
        cls_output.requires_grad = True  # Enable grad for downstream

        if speaker_ids is not None:
            cls_output = cls_output + self.speaker_embeddings(speaker_ids)

        if dialog_ids is not None:
            cls_output = self.gnn(cls_output, dialog_ids)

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


# ========================== 4. Hyperparameter Tuning Script ==========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def main(
    WEIGHT_DECAY: float,
    WARMUP_RATIO: float,
    NUM_TRAIN_EPOCHS: int,
    HP_ONLY_UPTO: int,
    OUTPUT_DIR: str,
    DATASET,
    BATCH_SIZE: int,
    model_checkpoint: str,
    roberta: str,
    speaker_mode: str,
    num_past_utterances: int,
    num_future_utterances: int,
    HP_N_TRIALS: int,
    SEED: int,
    **kwargs,
):
    logging.info(
        f"HP tuning with speaker_mode: {speaker_mode}, "
        f"past: {num_past_utterances}, future: {num_future_utterances}"
    )

    ROOT_DIR = "./multimodal-datasets/"
    if model_checkpoint is None:
        model_checkpoint = f"roberta-{roberta}"

    NUM_CLASSES = get_num_classes(DATASET)

    # Force small batch
    PER_DEVICE_TRAIN_BATCH_SIZE = 4
    PER_DEVICE_EVAL_BATCH_SIZE = 4

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        load_best_model_at_end=False,
        logging_strategy="epoch",
        save_strategy="no",
        seed=SEED,
        fp16=torch.cuda.is_available(),
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        num_train_epochs=NUM_TRAIN_EPOCHS,
    )

    ds_train = _utils_module.ErcTextDataset(
        DATASET=DATASET, SPLIT="train", speaker_mode=speaker_mode,
        num_past_utterances=num_past_utterances, num_future_utterances=num_future_utterances,
        model_checkpoint=model_checkpoint, ONLY_UPTO=HP_ONLY_UPTO,
        ROOT_DIR=ROOT_DIR, SEED=SEED,
    )
    ds_val = _utils_module.ErcTextDataset(
        DATASET=DATASET, SPLIT="val", speaker_mode=speaker_mode,
        num_past_utterances=num_past_utterances, num_future_utterances=num_future_utterances,
        model_checkpoint=model_checkpoint, ONLY_UPTO=HP_ONLY_UPTO,
        ROOT_DIR=ROOT_DIR, SEED=SEED,
    )

    num_speakers = ds_train.get_num_speakers()
    logging.info(f"[INIT] Speakers: {num_speakers}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    def model_init():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        config = AutoConfig.from_pretrained(model_checkpoint, num_labels=NUM_CLASSES)
        return DialogAwareEmoBERTa.from_pretrained(
            model_checkpoint, config=config, num_speakers=max(num_speakers, 10),
        )

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)

    trainer = Trainer(
        model_init=model_init, args=args,
        train_dataset=ds_train, eval_dataset=ds_val,
        tokenizer=tokenizer, data_collator=DialogDataCollator(tokenizer),
    )

    def my_hp_space(trial):
        return {"learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True)}

    best_run = trainer.hyperparameter_search(
        direction="minimize", hp_space=my_hp_space, n_trials=HP_N_TRIALS
    )

    logging.info(f"best hyper parameters found at {best_run}")
    with open(os.path.join(OUTPUT_DIR, "hp.json"), "w") as stream:
        json.dump(best_run.hyperparameters, stream, indent=4)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="erc with Dialog-Aware GNN (frozen RoBERTa)")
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