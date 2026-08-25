import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

os.environ["HF_HUB_DISABLE_XET"] = "1"  # Désactive Xet
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"  # Désactive HF transfer

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from data_loader import get_dataloader

import time
import torch
from monitoring import TrainingMonitor

import config

from utils import (
    load_policy_model_and_tokenizer,
    load_reward_model,
    generate_rollouts,
    compute_rewards,
    compute_rewards_rule_based,
    extract_answer_gsm8k,
    sync_kl_model,
    sync_target_network,
)

if config.BUFFER_TYPE == "base":
    from buffer import ReplayBuffer, ReplayBatch
elif config.BUFFER_TYPE == "plus":
    from bufferplus import ReplayBuffer, ReplayBatch

from reval import compute_qvalues_and_targets, reval_loss, normalize_rewards_grpo

# ============================== UTILITAIRES ==============================


def format_time(seconds):
    """Formate le temps en heures, minutes, secondes"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def build_current_batch(full_ids, full_attention_mask, response_mask, prompt_len, rewards, device):
    """
    Construit un ReplayBatch directement à partir du batch fraîchement généré (avant
    tout passage par le replay buffer), pour effectuer la mise à jour on-policy
    décrite en Annexe A ("First, an on-policy update, [...]").
    """
    n, resp_len = response_mask.shape
    full_len = full_ids.shape[1]

    full_response_mask = torch.zeros((n, full_len), dtype=torch.float, device=device)
    full_response_mask[:, prompt_len:prompt_len + resp_len] = response_mask

    prompt_start_idx = torch.full((n,), prompt_len, dtype=torch.long, device=device)

    return ReplayBatch(
        full_ids=full_ids,
        attention_mask=full_attention_mask,
        response_mask=full_response_mask,
        prompt_start_idx=prompt_start_idx,
        rewards=rewards.to(device),
    )


def reval_update_step(policy_model, optimizer, batch: ReplayBatch, beta: float):
    """
    Effectue une mise à jour de gradient ReVal (Eq. 2) sur un ReplayBatch donné
    (qu'il vienne du batch fraîchement généré ou du replay buffer).

    Si config.USE_TARGET_NETWORK est True : Vtheta_target(sH+1) DOIT venir de l'adapter
    "target" gelé (DQN-style, no_grad, resynchronisé périodiquement). C'est ce qui évite
    que le résidu de Bellman "poursuive sa propre cible" à chaque step -- il faut donc un
    forward séparé pour ce cas, on ne peut pas le fusionner avec le forward "policy" (qui,
    lui, a le gradient actif).

    Si config.USE_TARGET_NETWORK est False : il n'y a pas d'adapter gelé à interroger, et
    Vtheta(sH+1) peut alors partager le MÊME forward "policy" (gradient actif) que
    Vtheta(s1) -- ce n'est plus un semi-gradient DQN-style, c'est juste un Bellman
    résidu classique où les deux valeurs viennent de theta courant. On économise un
    forward dans ce cas.

    Optimisation (dans tous les cas) : le résidu a besoin de log pi_ref(tau), Vref(s1) ET
    Vref(sH+1), qui dépendent tous les trois du MÊME modèle de référence (mode="ref"/"kl").
    On les calcule donc en un seul forward (value_position=["s1", "sHplus1"]) plutôt qu'en
    deux forwards séparés.

    Nombre de forwards du backbone au total :
      - USE_TARGET_NETWORK=True  -> 3 (policy / ref-combiné / target)  [4 dans la version d'origine]
      - USE_TARGET_NETWORK=False -> 2 (policy-combiné / ref-combiné)   [4 dans la version d'origine]
    """
    policy_model.train()

    use_target_network = getattr(config, "USE_TARGET_NETWORK", False)
    ref_mode = "kl" if getattr(config, "USE_KL_MODEL", False) else "ref"

    if use_target_network:
        # 1) log pi_theta(tau), Vtheta(s1) -- adapter "default", GRADIENT ACTIF.
        policy_logprob, v_theta_s1 = compute_qvalues_and_targets(
            policy_model,
            batch.full_ids,
            batch.attention_mask,
            batch.response_mask,
            batch.prompt_start_idx,
            mode="policy",
            need_logprob=True,
            need_value=True,
            value_position="s1",
        )

        # 2) Vtheta_target(sH+1) -- adapter "target" GELÉ (DQN-style), no_grad.
        #    Doit rester un forward séparé : ce n'est PAS le même adapter que "policy".
        _, v_theta_target_sHplus1 = compute_qvalues_and_targets(
            policy_model,
            batch.full_ids,
            batch.attention_mask,
            batch.response_mask,
            batch.prompt_start_idx,
            mode="target",
            need_logprob=False,
            need_value=True,
            value_position="sHplus1",
        )
    else:
        # Pas de target network : Vtheta(s1) et Vtheta(sH+1) viennent tous les deux de
        # l'adapter "default", donc on peut les obtenir en UN SEUL forward "policy".
        policy_logprob, v_theta = compute_qvalues_and_targets(
            policy_model,
            batch.full_ids,
            batch.attention_mask,
            batch.response_mask,
            batch.prompt_start_idx,
            mode="policy",
            need_logprob=True,
            need_value=True,
            value_position=["s1", "sHplus1"],
        )
        v_theta_s1 = v_theta["s1"]
        v_theta_target_sHplus1 = v_theta["sHplus1"]

    # log pi_ref(tau), Vref(s1) ET Vref(sH+1) -- un seul forward pour les trois,
    # adapters désactivés (ou "kl_model" figé), no_grad.
    ref_logprob, v_ref = compute_qvalues_and_targets(
        policy_model,
        batch.full_ids,
        batch.attention_mask,
        batch.response_mask,
        batch.prompt_start_idx,
        mode=ref_mode,
        need_logprob=True,
        need_value=True,
        value_position=["s1", "sHplus1"],
    )
    v_ref_s1 = v_ref["s1"]
    v_ref_sHplus1 = v_ref["sHplus1"]
    loss, stats = reval_loss(
        policy_logprob, ref_logprob, v_theta_s1, v_ref_s1, v_theta_target_sHplus1,
        v_ref_sHplus1, batch.rewards, beta
    )

    optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
    optimizer.step()
    stats["grad_norm"] = grad_norm.item()

    return stats

import torch
import numpy as np
import random
import os

def set_seed(seed):
    """Configure TOUTES les seeds pour une reproductibilité maximale"""
    
    # Python
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch CPU
    torch.manual_seed(seed)
    
    # PyTorch GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # Multi-GPU
    
    # CuDNN (crucial !)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Environnement (hash des dictionnaires)
    os.environ['PYTHONHASHSEED'] = str(seed)

def set_dataloader_seed(loader, seed):
    """Configure la seed d'un DataLoader"""
    loader.generator = torch.Generator()
    loader.generator.manual_seed(seed)


# ============================== BOUCLE PRINCIPALE ==============================


def main():

    set_seed(config.SEED)

    print("=" * 60)
    print("Starting RLHF Training with ReVal (Off-Policy Value-Based RL)")
    print("=" * 60)
    print(f"Device: {config.DEVICE}")
    print(f"Batch size: {config.BATCH_SIZE}, Num rollouts: {config.NUM_ROLLOUTS}")
    print(f"Replay buffer size (M): {config.REPLAY_BUFFER_SIZE}")
    print(f"Off-policy updates per iteration (K): {config.NUM_OFFPOLICY_UPDATES}")
    print(f"Beta: {config.REVAL_BETA}")
    print(f"Total epochs: {config.NUM_EPOCHS}")
    use_target = getattr(config, "USE_TARGET_NETWORK", False)
    print(f"Target network (DQN-style): {'ACTIVE' if use_target else 'désactivé'}")
    if use_target:
        tau = getattr(config, "TARGET_TAU", None)
        sync_every = getattr(config, "TARGET_SYNC_EVERY_N_STEPS", None)
        if tau is not None:
            print(f"  -> soft update, tau={tau}, à chaque step")
        else:
            print(f"  -> hard update, tous les {sync_every} steps")
    print("-" * 60)

    # 1. Load policy model
    print("\n[1/7] Loading policy model...")
    policy_model, tokenizer = load_policy_model_and_tokenizer()
    print("[1/7] Policy model loaded successfully!")

    #2. Reward model
    if not config.MATH:
        print("\n[2/7] Loading reward model...")
        reward_model, reward_tokenizer = load_reward_model()
        print("[2/7] Reward model loaded successfully!")
    else:
        reward_model, reward_tokenizer = None, None
        print("\n[2/7] Mode MATH=True: pas de reward model, vérification rule-based.")

    # 3. Load dataloader
    print("\n[3/7] Loading dataloader...")
    dataloader = get_dataloader(
        tokenizer=tokenizer,
        dataset_name=config.DATASET_NAME,
        prompt_column=config.PROMPT_COLUMN,
        answer_column=config.ANSWER_COLUMN,
        batch_size=config.BATCH_SIZE,
        max_prompt_len=config.MAX_PROMPT_LEN,
        math=config.MATH,
    )

    total_batches_per_epoch = len(dataloader)
    total_batches_overall = total_batches_per_epoch * config.NUM_EPOCHS
    print(f"[3/7] Dataloader created successfully!")
    print(f"  Batches per epoch: {total_batches_per_epoch}")
    print(f"  Total batches overall: {total_batches_overall}")

    # 4. Setup replay buffer
    print("\n[4/7] Setting up replay buffer...")
    replay_buffer = ReplayBuffer(
        capacity=config.REPLAY_BUFFER_SIZE,
        pad_token_id=tokenizer.pad_token_id,
    )
    print(f"[4/7] Replay buffer ready (capacity={config.REPLAY_BUFFER_SIZE})")

    # 5. Setup optimizer
    print("\n[5/7] Setting up optimizer...")
    optimizer = torch.optim.AdamW(
        [p for p in policy_model.parameters() if p.requires_grad],
        lr=config.LEARNING_RATE
    )
    trainable_params = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
    monitor = TrainingMonitor(
        log_dir=config.MONITORING_LOGS_DIR,
        run_name="reval_dpsk1.5b",
        plot_every=50,       # sauvegarde les courbes tous les 50 steps (0 = jamais auto)
        rolling_window=20,   # pour les moyennes glissantes affichées en console
    )
    print(f"[5/7] Optimizer ready. Trainable params: {trainable_params:,}")

    # 6. Start training
    print("\n[6/7] Starting training loop...")
    print("-" * 60)

    step = 0
    start_time = time.time()
    batch_times = []

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config.NUM_EPOCHS}")
        print(f"{'='*60}")
        if config.BUFFER_TYPE == "plus":
            replay_buffer.reset_epoch()

        for batch_idx, batch in enumerate(dataloader):
            batch_start = time.time()

            print(f"\n{'='*50}")
            print(f"📊 Batch {batch_idx + 1}/{total_batches_per_epoch} (Epoch {epoch + 1}/{config.NUM_EPOCHS})")
            print(f"  Global Step: {step + 1}/{total_batches_overall}")
            print(f"{'='*50}")
            print(f"  Prompts in batch: {len(batch.prompts)}")
            print(f"  Input shape: {batch.input_ids.shape}")
            print(f"  Replay buffer size: {len(replay_buffer)}")

            input_ids = batch.input_ids.to(config.DEVICE)
            attention_mask = batch.attention_mask.to(config.DEVICE)

            # ---- 1) Générer K rollouts avec la politique courante ----
            full_ids, response_ids, response_mask, prompt_len = generate_rollouts(
                policy_model, tokenizer, input_ids, attention_mask, config.NUM_ROLLOUTS
            )
            full_attention_mask = (full_ids != tokenizer.pad_token_id).long()

            # ---- 2) Calculer les récompenses et les normaliser (façon GRPO) ----
            responses_text = tokenizer.batch_decode(response_ids, skip_special_tokens=True)

            if config.MATH:
                expanded_answers = [extract_answer_gsm8k(a) for a in batch.answers for _ in range(config.NUM_ROLLOUTS)]
                rewards_flat = compute_rewards_rule_based(responses_text, expanded_answers)
            else:
                expanded_prompts = [p for p in batch.prompts for _ in range(config.NUM_ROLLOUTS)]
                rewards_flat = compute_rewards(
                    reward_model, reward_tokenizer, expanded_prompts, responses_text
                )

            #rewards_norm = normalize_rewards_grpo(rewards_flat.view(-1, config.NUM_ROLLOUTS)).view(-1).to(config.DEVICE)
            rewards_norm = rewards_flat.to(config.DEVICE)

            # ---- 3) Augmenter le replay buffer avec le batch courant (Dreplay <- Dreplay U Dt) ----
            expanded_prompt_attention_mask = attention_mask.repeat_interleave(
                config.NUM_ROLLOUTS, dim=0
            )
            replay_buffer.add_batch(
                full_ids=full_ids,
                prompt_attention_mask=expanded_prompt_attention_mask,
                response_mask=response_mask,
                prompt_len=prompt_len,
                rewards=rewards_norm,
            )

            # ---- 4) Mise à jour on-policy sur le batch fraîchement généré (Annexe A) ----
            current_batch = build_current_batch(
                full_ids, full_attention_mask, response_mask, prompt_len, rewards_norm, config.DEVICE
            )
            onpolicy_stats = reval_update_step(
                policy_model, optimizer, current_batch, config.REVAL_BETA
            )

            # ---- 5) K mises à jour off-policy tirées du replay buffer ----
            offpolicy_stats_list = []
            grad_norms_off = []
            for _ in range(config.NUM_OFFPOLICY_UPDATES):
                if len(replay_buffer) == 0:
                    break
                off_batch = replay_buffer.sample(
                    batch_size=config.BATCH_SIZE * config.NUM_ROLLOUTS, device=config.DEVICE, p = config.OFFPOLICY_SUCCESS_PROB
                )
                off_stats = reval_update_step(
                    policy_model, optimizer, off_batch, config.REVAL_BETA
                )
                offpolicy_stats_list.append(off_stats)
                grad_norms_off.append(off_stats["grad_norm"])

            step += 1

            # ---- 6) Synchronisation périodique du target network (si activé) ----
            if getattr(config, "USE_TARGET_NETWORK", False):
                tau = getattr(config, "TARGET_TAU", None)
                if tau is not None:
                    # soft update : à chaque step
                    sync_target_network(policy_model, tau=tau)
                else:
                    # hard update : tous les N steps
                    sync_every = getattr(config, "TARGET_SYNC_EVERY_N_STEPS", 50)
                    if step % sync_every == 0:
                        sync_target_network(policy_model, tau=None)

            if getattr(config, "USE_KL_MODEL", False):
                tau = getattr(config, "KL_MODEL_TAU", None)
                if tau is not None:
                    # Soft update : à chaque step (comme pour target)
                    sync_kl_model(policy_model, tau=tau)
                else:
                    # Hard update : tous les N steps
                    sync_every = getattr(config, "KL_MODEL_SYNC_EVERY_N_STEPS", 100)
                    if step % sync_every == 0:
                        sync_kl_model(policy_model, tau=None)

            # ---- Suivi du temps / progression ----
            batch_time = time.time() - batch_start

            monitor.log(
                step=step,
                rewards_norm=rewards_norm,
                onpolicy_stats=onpolicy_stats,
                offpolicy_stats_list=offpolicy_stats_list,
                grad_norm_onpolicy=onpolicy_stats["grad_norm"],
                grad_norm_offpolicy=grad_norms_off,
                buffer_size=len(replay_buffer),
                batch_time=batch_time,
            )
            monitor.print_summary(step)

            batch_times.append(batch_time)
            avg_batch_time = sum(batch_times) / len(batch_times)

            remaining_in_epoch = total_batches_per_epoch - (batch_idx + 1)
            remaining_in_future_epochs = total_batches_per_epoch * (config.NUM_EPOCHS - epoch - 1)
            remaining_batches_total = remaining_in_epoch + remaining_in_future_epochs

            eta_seconds = avg_batch_time * remaining_batches_total
            eta_str = format_time(eta_seconds)
            eta_epoch_str = format_time(avg_batch_time * remaining_in_epoch)
            elapsed_str = format_time(time.time() - start_time)
            global_progress = (step / total_batches_overall) * 100

            print(f"\n✅ Step {step} complete!")
            print(
                f"  [on-policy]  loss={onpolicy_stats['loss']:.4f} "
                f"residual={onpolicy_stats['residual_mean']:.4f}"
            )
            if offpolicy_stats_list:
                avg_off_loss = sum(s["loss"] for s in offpolicy_stats_list) / len(offpolicy_stats_list)
                print(f"  [off-policy] avg_loss={avg_off_loss:.4f} (n_updates={len(offpolicy_stats_list)})")
            print(f"  reward_mean (normalized) = {rewards_norm.mean().item():.4f}")
            print(f"  Progress: Batch {batch_idx + 1}/{total_batches_per_epoch} | Epoch {epoch + 1}/{config.NUM_EPOCHS}")
            print(f"  Global progress: {global_progress:.1f}% ({step}/{total_batches_overall} steps)")
            print(f"  ⏱️  Batch time: {batch_time:.2f}s | Avg: {avg_batch_time:.2f}s/batch")
            print(f"  ⏱️  Elapsed: {elapsed_str}")
            print(f"  ⏱️  ETA (Epoch): {eta_epoch_str}")
            print(f"  ⏱️  ETA (Overall): {eta_str}")

            if step % config.SAVE_EVERY_N_STEPS == 0:
                print(f"\n💾 Saving checkpoint at step {step}...")

                checkpoint_dir = f"{config.SAVE_DIR_REVAL}/checkpoint_{step}"
                os.makedirs(checkpoint_dir, exist_ok=True)

                policy_model.save_pretrained(checkpoint_dir)
                tokenizer.save_pretrained(checkpoint_dir)

                print(f"  Checkpoint saved in {checkpoint_dir}")

    # Final save
    monitor.plot()
    monitor.close()

    print("\n" + "=" * 60)
    print("Training complete! Saving final model...")
    checkpoint_dir = f"{config.SAVE_DIR_REVAL}/final"
    os.makedirs(checkpoint_dir, exist_ok=True)
    policy_model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    print(f"Final model saved in {checkpoint_dir}")
    print("=" * 60)
    print(f"Total training time: {format_time(time.time() - start_time)}")


if __name__ == "__main__":
    main()