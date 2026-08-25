#utils.py
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)
import config
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import re
from sympy import sympify, simplify
from sympy.parsing.sympy_parser import parse_expr

# ============================== REWARD ==============================

@torch.no_grad()
def compute_rewards(reward_model, reward_tokenizer, prompts, responses) -> torch.Tensor:
    texts = [p + r for p, r in zip(prompts, responses)]
    enc = reward_tokenizer(
        texts, padding=True, truncation=True, max_length=1024, return_tensors="pt"
    ).to(config.DEVICE)
    scores = reward_model(**enc).logits.squeeze(-1)
    return scores.float().cpu()

# ============================== GENERATION ==============================

@torch.no_grad()
def generate_rollouts(model, tokenizer, input_ids, attention_mask, num_rollouts):
    B = input_ids.shape[0]

    expanded_input_ids = input_ids.repeat_interleave(num_rollouts, dim=0)
    expanded_attention_mask = attention_mask.repeat_interleave(num_rollouts, dim=0)
    was_gc_enabled = model.is_gradient_checkpointing

    print("Generating rollouts...")
    model.eval()

    # IMPORTANT : on génère toujours avec l'adapter "default" (policy courante),
    # jamais avec "target". S'assurer qu'il est actif avant de générer (au cas où
    # un forward précédent aurait laissé "target" actif).
    model.set_adapter("default")

    generated = model.generate(
        input_ids=expanded_input_ids,
        attention_mask=expanded_attention_mask,
        max_new_tokens=config.MAX_NEW_TOKENS,
        do_sample=True,
        top_p=0.9,
        temperature=1.0,
        pad_token_id=tokenizer.pad_token_id,
    )
    print("Rollouts generated")

    prompt_len = expanded_input_ids.shape[1]
    response_ids = generated[:, prompt_len:]
    response_mask = (response_ids != tokenizer.pad_token_id).float()

    return generated, response_ids, response_mask, prompt_len

# ============================== LOGPROBS (ancienne API, conservée si utilisée ailleurs) ==============================

def get_sequence_logprobs(model, full_ids, attention_mask, response_mask, prompt_len, use_ref=False):

    def _forward():
        outputs = model(input_ids=full_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        labels = full_ids[:, 1:]
        resp_logits = logits[:, prompt_len - 1 :, :]
        resp_labels = labels[:, prompt_len - 1 :]
        return compute_token_logprobs(resp_logits, resp_labels, response_mask)

    if use_ref:
        with model.disable_adapter():
            with torch.no_grad():
                result = _forward()
        return result
    else:
        result = _forward()
        return result

def compute_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Calcule la log-probabilité totale (somme sur les tokens de la réponse)
    pour chaque séquence du batch.
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    token_logprobs = torch.gather(
        log_probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)  # [B*K, T]

    token_logprobs = token_logprobs * response_mask
    return token_logprobs.sum(dim=-1)  # [B*K]

# ======================= TARGET NETWORK (DQN-style, sur adapter LoRA séparé) =======================

def freeze_adapter(model, adapter_name: str):
    """Gèle tous les paramètres d'un adaptateur LoRA donné."""
    n_frozen = 0
    for name, param in model.named_parameters():
        if f".{adapter_name}." in name:
            param.requires_grad_(False)
            n_frozen += 1
    print(f"  [{adapter_name.capitalize()}] {n_frozen} paramètres gelés (requires_grad=False)")

def sync_kl_model(model, tau: float | None = None):
    """
    Synchronise l'adaptateur 'kl_model' avec l'adaptateur 'default' (politique courante).
    - tau=None  -> hard update (copie exacte)
    - tau in (0,1] -> soft update (Polyak)
    """
    n_synced = 0
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_A") and "default" in module.lora_A and "kl_model" in module.lora_A:
                default_A = module.lora_A["default"].weight
                kl_A = module.lora_A["kl_model"].weight
                default_B = module.lora_B["default"].weight
                kl_B = module.lora_B["kl_model"].weight

                if tau is None:
                    kl_A.copy_(default_A)
                    kl_B.copy_(default_B)
                else:
                    kl_A.mul_(1.0 - tau).add_(default_A, alpha=tau)
                    kl_B.mul_(1.0 - tau).add_(default_B, alpha=tau)
                n_synced += 1
    mode = "hard" if tau is None else f"soft (tau={tau})"
    print(f"  [KL Model] Synchronisation {mode} -- {n_synced} couches LoRA mises à jour")

def sync_target_network(model, tau: float | None = None):
    """
    Synchronise l'adapter 'target' avec l'adapter 'default' (policy courante).

      - tau=None      -> hard update : copie exacte (comme DQN "vanilla", sync périodique).
      - tau in (0, 1]  -> soft update façon Polyak/DDPG :
                          target <- tau * default + (1 - tau) * target
                          (tau proche de 0 = sync très progressive et douce)

    Ne touche qu'aux matrices LoRA A/B de chaque module adapté (q_proj, k_proj, v_proj,
    o_proj ici), retrouvées via les ModuleDict `lora_A`/`lora_B` que peft attache à
    chaque couche adaptée, indexés par nom d'adapter ("default", "target").
    """
    n_synced = 0
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_A") and "default" in module.lora_A and "target" in module.lora_A:
                default_A = module.lora_A["default"].weight
                target_A = module.lora_A["target"].weight
                default_B = module.lora_B["default"].weight
                target_B = module.lora_B["target"].weight

                if tau is None:
                    target_A.copy_(default_A)
                    target_B.copy_(default_B)
                else:
                    target_A.mul_(1.0 - tau).add_(default_A, alpha=tau)
                    target_B.mul_(1.0 - tau).add_(default_B, alpha=tau)
                n_synced += 1

    mode = "hard (copie exacte)" if tau is None else f"soft (tau={tau})"
    print(f"  [Target] Synchronisation {mode} -- {n_synced} couches LoRA mises à jour")

# ======================= CHARGEMENT DU MODELE (QLoRA) =======================

def load_policy_model_and_tokenizer():
    print("  [Policy] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.POLICY_MODEL_NAME, token=config.HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("  [Policy] Tokenizer loaded")

    print("  [Policy] Configuring BitsAndBytes...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print("  [Policy] Loading model (this may take a few minutes)...")

    model = AutoModelForCausalLM.from_pretrained(
        config.POLICY_MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": config.DEVICE},
    )
    print("  [Policy] Model loaded, preparing for kbit training...")

    model = prepare_model_for_kbit_training(model)
    print("  [Policy] Kbit training prepared")

    print("  [Policy] Configuring LoRA (adapter 'default' = policy)...")
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    # get_peft_model crée l'adapter par défaut sous le nom "default"
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if getattr(config, "USE_TARGET_NETWORK", False):
        print("  [Policy] Adding second LoRA adapter 'target'...")
        model.add_adapter("target", lora_config)
        freeze_adapter(model, "target")
        sync_target_network(model, tau=None)

    if getattr(config, "USE_KL_MODEL", False):
        print("  [Policy] Adding third LoRA adapter 'kl_model'...")
        model.add_adapter("kl_model", lora_config)
        freeze_adapter(model, "kl_model")   # <-- utilisation de la même fonction
        sync_kl_model(model, tau=None)

    model.set_adapter("default")

    return model, tokenizer


def load_reward_model():
    print("  [Reward] Loading tokenizer...")
    reward_tokenizer = AutoTokenizer.from_pretrained(config.REWARD_MODEL_NAME)
    print("  [Reward] Tokenizer loaded")

    print("  [Reward] Loading model in 4-bit (this may take a few minutes)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    reward_model = AutoModelForSequenceClassification.from_pretrained(
        config.REWARD_MODEL_NAME,
        num_labels=1,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
    ).to(config.DEVICE)

    print("  [Reward] Model loaded")

    print("  [Reward] Setting to eval mode...")
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)
    print("  [Reward] Ready")
    return reward_model, reward_tokenizer

def extract_last_number(text: str) -> str | None:
    matches = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not matches:
        return None
    last = matches[-1].replace(",", "")
    return last.strip(".") or None

def extract_boxed_answer(text: str) -> str | None:
    results = []
    idx = 0
    while True:
        start = text.find("\\boxed{", idx)
        if start == -1:
            break
        open_brace = start + len("\\boxed")
        try:
            end_brace = _find_matching_brace(text, open_brace)
        except ValueError:
            break
        results.append(text[open_brace + 1:end_brace])
        idx = end_brace + 1
    return results[-1].strip() if results else extract_last_number(text)

def _find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Accolades non équilibrées dans: {s!r}")


def _process_frac_sqrt(s: str) -> str:
    i, n = 0, len(s)
    out = []
    while i < n:
        matched = False
        for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
            if s.startswith(cmd, i):
                j = i + len(cmd)
                while j < n and s[j].isspace():
                    j += 1
                if j < n and s[j] == "{":
                    end1 = _find_matching_brace(s, j)
                    arg1 = s[j + 1:end1]
                    k = end1 + 1
                    while k < n and s[k].isspace():
                        k += 1
                    if k < n and s[k] == "{":
                        end2 = _find_matching_brace(s, k)
                        arg2 = s[k + 1:end2]
                        arg1p = _process_frac_sqrt(arg1)
                        arg2p = _process_frac_sqrt(arg2)
                        out.append(f"(({arg1p})/({arg2p}))")
                        i = end2 + 1
                        matched = True
                        break
        if matched:
            continue

        if s.startswith("\\sqrt", i):
            j = i + len("\\sqrt")
            root = None
            if j < n and s[j] == "[":
                close = s.index("]", j)
                root = s[j + 1:close]
                j = close + 1
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                end = _find_matching_brace(s, j)
                arg = s[j + 1:end]
                argp = _process_frac_sqrt(arg)
                out.append(f"(({argp})**(1/({root})))" if root else f"(sqrt({argp}))")
                i = end + 1
                continue

        out.append(s[i])
        i += 1
    return "".join(out)


def _clean_latex(expr: str) -> str:
    s = expr.strip()

    s = s.replace("$", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)

    s = _process_frac_sqrt(s)

    s = s.replace("\\pi", "pi")
    s = s.replace("\\cdot", "*")
    s = s.replace("\\times", "*")
    s = s.replace("\\div", "/")
    s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s)
    s = s.replace("^", "**")

    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*\\?%", r"(\1/100)", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)

    s = s.replace("{", "(").replace("}", ")")
    return s.strip()

def _try_parse(expr: str):
    if expr == "":
        return None
    try:
        return sympify(expr, evaluate=True)
    except Exception:
        pass
    try:
        return parse_expr(expr, evaluate=True)
    except Exception:
        return None


def math_equivalent(pred: str, ref: str, tol: float = 1e-4) -> bool:
    if pred is None or ref is None:
        return False

    pred_raw, ref_raw = str(pred).strip(), str(ref).strip()
    if pred_raw == "" or ref_raw == "":
        return False

    def normalize_text(x: str) -> str:
        x = x.strip().strip("$").strip().replace(" ", "")
        if re.fullmatch(r"-?\d+", x):
            x = str(int(x))
        return x

    if normalize_text(pred_raw) == normalize_text(ref_raw):
        return True

    pred_expr = _try_parse(_clean_latex(pred_raw))
    ref_expr = _try_parse(_clean_latex(ref_raw))
    if pred_expr is None or ref_expr is None:
        return False

    try:
        pred_val = complex(pred_expr.evalf())
        ref_val = complex(ref_expr.evalf())
        if abs(pred_val - ref_val) < tol * max(1.0, abs(ref_val)):
            return True
    except (TypeError, ValueError, AttributeError, OverflowError):
        pass

    try:
        if simplify(pred_expr - ref_expr) == 0:
            return True
    except Exception:
        pass

    return False


def compute_rewards_rule_based(responses, reference_answers) -> torch.Tensor:
    rewards = []
    for resp, ref in zip(responses, reference_answers):
        pred = extract_boxed_answer(resp)
        rewards.append(1.0 if math_equivalent(pred, ref) else 0.0)
    return torch.tensor(rewards, dtype=torch.float)

def extract_answer_gsm8k(answer: str) -> str | None:
    if not answer:
        return None

    if "#### " in answer:
        parts = answer.split("#### ")
        if len(parts) > 1:
            extracted = parts[-1].strip()

            if '\n' in extracted:
                extracted = extracted.split('\n')[0].strip()

            extracted = extracted.replace(",", "")

            return extracted