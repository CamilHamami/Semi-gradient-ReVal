#config_test.py
import torch

# ============================== CONFIG TEST ==============================

BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Dossier PARENT contenant tous les checkpoints (checkpoint_50, checkpoint_100, ..., final)
# (c'est le dossier config.SAVE_DIR_REVAL de l'entraînement, pas un checkpoint individuel)
CHECKPOINTS_DIR = "/home2/chenqiaozhi/RLHF_copy/reval_results_allmath_basebuffer_stablelong-kl-H+1policy_kl200"

# Inclure le dossier "final" (s'il existe) dans l'évaluation, tracé après le dernier
# checkpoint numéroté
INCLUDE_FINAL = False

# Où sauvegarder les résultats (graphe + fichier texte)
OUTPUT_DIR = "./eval_results_basebuffer_stablelong-kl-H+1policy_kl200_MATH500"
PLOT_FILENAME = "accuracy_vs_checkpoint.png"
RESULTS_TXT_FILENAME = "accuracy_per_checkpoint.txt"

LOAD_IN_4BIT = True

# Dataset GSM8K
DATASET_NAME = "HuggingFaceH4/MATH-500"
SPLIT = "test"
PROMPT_COLUMN = "problem"
ANSWER_COLUMN = "answer"

BATCH_SIZE = 1319
MAX_PROMPT_LEN = 512
MAX_NEW_TOKENS = 512

DO_SAMPLE = False
TEMPERATURE = 1.0
TOP_P = 0.9

NUM_SAMPLES_PER_PROMPT = 1
TEST_EVERY_N = 5
MAX_EXAMPLES = None

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"