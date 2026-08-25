#config.py
import torch

# ============================== CONFIG ==============================

MATH = True

#"Nabbers1999/Mini-Llama-3B-Chat-SFT-0129"
POLICY_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" #3B
REWARD_MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"#reward ne prend pas en compte la justesse math
DATASET_NAME = "nvidia/HelpSteer2" if not MATH else "openai/gsm8k" #"rasbt/math_full_minus_math500"
PROMPT_COLUMN = "prompt" if not MATH else "question" #problem
ANSWER_COLUMN = "answer" if MATH else "None"

BATCH_SIZE = 100 #20
NUM_ROLLOUTS = 4
MAX_PROMPT_LEN = 512
MAX_NEW_TOKENS = 512

LEARNING_RATE = 1e-6
KL_COEF = 0.05
NUM_EPOCHS = 10

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

SAVE_DIR = "./rlhf_rloo"
SAVE_EVERY_N_STEPS = 1 #10

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# ============================== ReVal (RL value-based off-policy) ==============================
# Cf. "Off-Policy Value-Based Reinforcement Learning for Large Language Models" (arXiv:2603.23355)
 
REVAL_BETA = 0.02              # beta : coefficient d'échelle de la récompense (Section 5.5.3).
                                # Plus les réponses sont longues, plus beta doit être petit
                                # (le papier utilise 0.002 pour des réponses ~5K tokens type
                                # DPSK-R1-Distill, et 0.02 pour des réponses ~600 tokens type
                                # Qwen2.5-Math). Ajuste en fonction de MAX_NEW_TOKENS.
 
REPLAY_BUFFER_SIZE = 1000000       # M : taille du replay buffer FIFO (en nombre de trajectoires).
                                # Le papier utilise B=1024, M=5120 (soit M/B=5). Ici on garde
                                # un ratio comparable par rapport à BATCH_SIZE*NUM_ROLLOUTS.
 
NUM_OFFPOLICY_UPDATES = 2       # K : nombre de mises à jour off-policy (tirées du buffer) par
                                # itération, en plus de la mise à jour on-policy (Annexe A :
                                # "we perform two updates. First, an on-policy update, followed
                                # by an off-policy update using a sample from the replay buffer.")
 
USE_TARGET_NETWORK = False

# Choisis UNE des deux stratégies de sync (si TARGET_TAU est défini, il prend le pas) :
TARGET_TAU = None                   # soft update si float dans (0, 1], ex: 0.05
TARGET_SYNC_EVERY_N_STEPS = 1#25       # hard update tous les N steps si TARGET_TAU=None

USE_KL_MODEL = False                         # Activer/désactiver l'adaptateur "kl_model"
KL_MODEL_SYNC_EVERY_N_STEPS = 200           # Fréquence de synchronisation (hard ou soft)
KL_MODEL_TAU = None

SAVE_DIR_REVAL = "./reval_results_allmath_basebuffer_stablelong-kl-H+1policy_nokl"
MONITORING_LOGS_DIR="./monitoring_logs_allmath_basebuffer_stablelong-kl-H+1policy_nokl"
OFFPOLICY_SUCCESS_PROB = 0.3 #0.7
BUFFER_TYPE = "base"
SEED=42