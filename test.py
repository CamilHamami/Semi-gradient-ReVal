"""
test.py
-------
Evalue TOUS les checkpoints LoRA d'un dossier d'entraînement (checkpoint_50,
checkpoint_100, ..., final) sur le split "test" de GSM8K, et produit :
  - un fichier texte listant l'accuracy de chaque checkpoint
  - un graphe accuracy = f(step)

On réutilise le modèle de base (chargé UNE SEULE FOIS en 4-bit) pour tous les
checkpoints : seul l'adapter LoRA est rechargé/swappé à chaque itération, ce qui
évite de recharger un modèle 4-bit à chaque fois (lent).

Usage:
    python test.py
(configurer config_test.py -> CHECKPOINTS_DIR, TEST_EVERY_N)
"""

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"###watch out

import re
import time
import contextlib

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm

import config_test as config
from data_loader import get_dataloader
from utils import extract_boxed_answer, extract_answer_gsm8k, math_equivalent


# ============================== DECOUVERTE DES CHECKPOINTS ==============================

def discover_checkpoints(checkpoints_dir: str, include_final: bool, test_every_n: int = 1):
    """
    Retourne une liste de tuples (step, path, name), triée par step croissant.
    - "checkpoint_123" -> step=123
    - "final"          -> step = max(steps) + 1 (tracé après le dernier, si include_final)

    test_every_n : ne garde qu'un checkpoint numéroté sur `test_every_n` parmi les
    checkpoints numériques triés par step (checkpoint_50, checkpoint_100, ...), en
    conservant toujours le tout premier. Le checkpoint "final" (s'il existe et
    include_final=True) est TOUJOURS conservé, indépendamment de test_every_n, car
    c'est le résultat final du run.
    """
    entries = []
    pattern = re.compile(r"^checkpoint_(\d+)$")

    for name in os.listdir(checkpoints_dir):
        full_path = os.path.join(checkpoints_dir, name)
        if not os.path.isdir(full_path):
            continue
        match = pattern.match(name)
        if match:
            step = int(match.group(1))
            entries.append((step, full_path, name))

    entries.sort(key=lambda x: x[0])

    if not entries and not (include_final and os.path.isdir(os.path.join(checkpoints_dir, "final"))):
        raise ValueError(f"Aucun checkpoint trouvé dans {checkpoints_dir}")

    # ---- Sous-échantillonnage : un checkpoint numérique sur test_every_n ----
    if test_every_n is None or test_every_n < 1:
        test_every_n = 1

    if test_every_n > 1 and entries:
        entries = [e for i, e in enumerate(entries) if i % test_every_n == 0]

    if include_final:
        final_path = os.path.join(checkpoints_dir, "final")
        if os.path.isdir(final_path):
            last_step = entries[-1][0] if entries else 0
            entries.append((last_step + max(1, last_step // 10 or 1), final_path, "final"))

    if not entries:
        raise ValueError(f"Aucun checkpoint trouvé dans {checkpoints_dir}")

    return entries


# ============================== CHARGEMENT DU MODELE ==============================

def load_base_model_and_tokenizer(first_adapter_path: str):
    """Charge le modèle de base UNE SEULE FOIS (4-bit) + le tokenizer (depuis le
    premier checkpoint, ils sont tous identiques puisque sauvegardés avec le même
    tokenizer.save_pretrained pendant l'entraînement)."""
    print("  [Base] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(first_adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"  [Base] Loading base model ({config.BASE_MODEL_NAME})...")
    if config.LOAD_IN_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_NAME,
            quantization_config=bnb_config,
            token=config.HF_TOKEN,
            device_map=None,
        ).to(config.DEVICE)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_NAME,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            token=config.HF_TOKEN,
        ).to(config.DEVICE)

    print("  [Base] Base model loaded (sera réutilisé pour tous les checkpoints)")
    return base_model, tokenizer


ADAPTER_NAME = "eval_b"


def load_or_swap_adapter(base_model, model, adapter_path: str):
    """
    Premier appel (model=None)      -> crée le PeftModel avec cet adapter.
    Appels suivants (model existant) -> supprime l'ancien adapter et charge le nouveau,
    SANS recharger le modèle de base (rapide).
    """
    if model is None:
        model = PeftModel.from_pretrained(base_model, adapter_path, adapter_name=ADAPTER_NAME)
    else:
        model.delete_adapter(ADAPTER_NAME)
        model.load_adapter(adapter_path, adapter_name=ADAPTER_NAME)

    model.set_adapter(ADAPTER_NAME)
    model = model.to(config.DEVICE)
    model.eval()
    return model


# ============================== BOUCLE D'EVALUATION (pour un checkpoint donné) ==============================

@torch.no_grad()
def evaluate_model(model, tokenizer, dataloader) -> float:
    total = 0
    score_sum = 0.0
    N = config.NUM_SAMPLES_PER_PROMPT

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        input_ids = batch.input_ids.to(config.DEVICE)
        attention_mask = batch.attention_mask.to(config.DEVICE)
        B = input_ids.shape[0]

        expanded_input_ids = input_ids.repeat_interleave(N, dim=0)
        expanded_attention_mask = attention_mask.repeat_interleave(N, dim=0)

        gen_kwargs = dict(
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=config.DO_SAMPLE,
            pad_token_id=tokenizer.pad_token_id,
        )
        if config.DO_SAMPLE:
            gen_kwargs["temperature"] = config.TEMPERATURE
            gen_kwargs["top_p"] = config.TOP_P

        output_ids = model.generate(
            input_ids=expanded_input_ids,
            attention_mask=expanded_attention_mask,
            **gen_kwargs,
        )

        prompt_len = expanded_input_ids.shape[1]
        response_ids = output_ids[:, prompt_len:]
        responses_text = tokenizer.batch_decode(response_ids, skip_special_tokens=True)

        gold_answers = [a for a in batch.answers]

        for i in range(B):
            gold = gold_answers[i]
            attempts_text = responses_text[i * N:(i + 1) * N]

            n_correct = 0
            for response_text in attempts_text:
                pred = extract_boxed_answer(response_text)
                if math_equivalent(pred, gold):
                    n_correct += 1

            score_sum += n_correct / N
            total += 1

            if config.MAX_EXAMPLES is not None and total >= config.MAX_EXAMPLES:
                break

        if config.MAX_EXAMPLES is not None and total >= config.MAX_EXAMPLES:
            break

    return score_sum / total if total > 0 else 0.0


# ============================== SORTIES : GRAPHE + FICHIER TEXTE ==============================

def save_results(results, output_dir):
    """results : liste de tuples (step, name, accuracy), déjà triée par step."""
    os.makedirs(output_dir, exist_ok=True)

    # ---- Fichier texte ----
    txt_path = os.path.join(output_dir, config.RESULTS_TXT_FILENAME)
    with open(txt_path, "w") as f:
        for step, name, acc in results:
            f.write(f"{name}\t{acc:.4f}\n")
    print(f"\n📄 Résultats texte sauvegardés dans {txt_path}")

    # ---- Graphe ----
    steps = [r[0] for r in results]
    accs = [r[2] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, accs, marker="o", color="tab:blue")
    ax.set_xlabel("Checkpoint (step)")
    ax.set_ylabel("Accuracy GSM8K test (%)")
    ax.set_title("Accuracy vs checkpoint")
    ax.grid(True, alpha=0.3)

    for step, name, acc in results:
        if name == "final":
            ax.annotate("final", (step, acc * 100), textcoords="offset points", xytext=(0, 8))
        elif name.startswith("baseline"):
            ax.annotate("baseline", (step, acc * 100), textcoords="offset points", xytext=(0, 8))

    plot_path = os.path.join(output_dir, config.PLOT_FILENAME)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"📈 Graphe sauvegardé dans {plot_path}")


# ============================== MAIN ==============================

def main():
    print("=" * 60)
    print("Evaluation GSM8K (test split) -- TOUS les checkpoints")
    print("=" * 60)
    print(f"Base model      : {config.BASE_MODEL_NAME}")
    print(f"Checkpoints dir : {config.CHECKPOINTS_DIR}")
    print(f"Device          : {config.DEVICE}")

    test_every_n = getattr(config, "TEST_EVERY_N", 1)
    print(f"Test every N    : {test_every_n} (1 = tous les checkpoints)")
    print("-" * 60)

    checkpoints = discover_checkpoints(config.CHECKPOINTS_DIR, config.INCLUDE_FINAL, test_every_n)
    print(f"[0/3] {len(checkpoints)} checkpoint(s) sélectionné(s) : {[name for _, _, name in checkpoints]}")

    # 1. Charger le modèle de base UNE SEULE FOIS
    print("\n[1/3] Loading base model & tokenizer...")
    base_model, tokenizer = load_base_model_and_tokenizer(checkpoints[0][1])
    print("[1/3] Base model loaded!")

    # 2. Charger le dataloader GSM8K UNE SEULE FOIS (réutilisé pour chaque checkpoint)
    print("\n[2/3] Loading GSM8K test dataloader...")
    dataloader = get_dataloader(
        tokenizer=tokenizer,
        dataset_name=config.DATASET_NAME,
        split=config.SPLIT,
        prompt_column=config.PROMPT_COLUMN,
        answer_column=config.ANSWER_COLUMN,
        batch_size=config.BATCH_SIZE,
        max_prompt_len=config.MAX_PROMPT_LEN,
        shuffle=False,
        math=True,
    )
    print(f"[2/3] Dataloader ready. Total batches: {len(dataloader)}")

    results = []
    global_start = time.time()

    # 2bis. Baseline : modèle de base SANS adapter, avant tout fine-tuning
    print("\n➡️  Baseline (modèle de base, sans adapter)")
    baseline_start = time.time()

    base_model.eval()
    baseline_accuracy = evaluate_model(base_model, tokenizer, dataloader)

    elapsed = time.time() - baseline_start
    print(f"   accuracy = {baseline_accuracy * 100:.2f}%   ({elapsed:.1f}s)")

    results.append((0, "baseline (no adapter)", baseline_accuracy))
    save_results(results, config.OUTPUT_DIR)

    # 3. Boucle sur les checkpoints sélectionnés (un sur test_every_n)
    print("\n[3/3] Evaluating selected checkpoints...")
    print("-" * 60)

    model = None

    for step, path, name in checkpoints:
        print(f"\n➡️  Checkpoint: {name} (step={step})")
        ckpt_start = time.time()

        model = load_or_swap_adapter(base_model, model, path)
        accuracy = evaluate_model(model, tokenizer, dataloader)

        elapsed = time.time() - ckpt_start
        print(f"   accuracy = {accuracy * 100:.2f}%   ({elapsed:.1f}s)")

        results.append((step, name, accuracy))
        save_results(results, config.OUTPUT_DIR)

    total_elapsed = time.time() - global_start
    print("-" * 60)
    print(f"Terminé. {len(results)} évaluations (baseline incluse) en {total_elapsed:.1f}s")
    print("=" * 60)

if __name__ == "__main__":
    main()