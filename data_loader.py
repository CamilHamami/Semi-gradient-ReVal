"""
data_loader.py
---------------
Charge un dataset de prompts et fournit un DataLoader prêt pour la boucle RLHF.

Le dataset doit contenir une colonne texte (par défaut "prompt").
Si ton dataset a une colonne différente (ex: "query", "instruction"), change
PROMPT_COLUMN plus bas ou passe `prompt_column=...` à get_dataloader.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset


@dataclass
class PromptBatch:
    """Batch simple: textes bruts + tenseurs tokenizés (padding à gauche pour la génération)."""
    prompts: List[str]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    answers: Optional[List[str]] = None


def get_dataloader(
    tokenizer,
    dataset_name: str,
    split: str = "train",
    prompt_column: str = "prompt",
    answer_column: str = "answer",
    batch_size: int = 4,
    max_prompt_len: int = 512,
    shuffle: bool = True,
    math : bool = False
):
    """
    Construit un DataLoader de prompts.

    dataset_name : nom HF hub (ex: "HuggingFaceH4/no_robots") ou chemin local
                   (ex: "json", data_files="mes_prompts.jsonl" -> voir load_dataset).
    """
    dataset = load_dataset(dataset_name, "default", split=split)

    if prompt_column not in dataset.column_names:
        raise ValueError(
            f"Colonne '{prompt_column}' absente du dataset. "
            f"Colonnes disponibles: {dataset.column_names}"
        )
    if math and answer_column not in dataset.column_names:
        raise ValueError(f"Colonne '{answer_column}' absente (requise car math=True). Colonnes: {dataset.column_names}")

    # Le padding à gauche est nécessaire pour generate() en batch (causal LM).
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def collate_fn(examples):
        prompts = [ex[prompt_column] for ex in examples]
        answers = [ex[answer_column] for ex in examples] if math else None

        # Si le tokenizer a un chat template, on l'utilise (recommandé pour un
        # modèle "-Chat-"), sinon on tokenize le texte brut.
        if getattr(tokenizer, "chat_template", None):
            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in prompts
            ]
        else:
            texts = prompts

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
            return_tensors="pt",
        )
        return PromptBatch(
            prompts=prompts,
            answers=answers,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"]
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )