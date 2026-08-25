"""
reval.py
--------
Implémentation de ReVal (Off-Policy Value-Based Reinforcement Learning), d'après :
"Off-Policy Value-Based Reinforcement Learning for Large Language Models"
(Wang, Li, Xu, et al., arXiv:2603.23355).

Idée centrale (Section 4) :
- Les logits du LLM sont interprétés comme des Q-values : Qtheta(sh, ah) := logit_theta(sh, ah).
- La V-function induite est Vtheta(sh) = log sum_a exp Qtheta(sh, a) (log-sum-exp des logits).
- ReVal introduit un reward shaping (guidé par la politique de référence) qui, combiné
  au résidu de Bellman trajectoire-niveau, donne la perte suivante (Eq. 2) :

    L(theta) = E_tau [ ( Vtheta(s1) - Vref(s1) + log pi_theta(tau) - r(tau)/beta - log pi_ref(tau) )^2 ]

MODIFICATION "target network" (façon DQN) :
----------------------------------------
Dans la formulation d'origine, Vtheta(s1) est calculé avec les MÊMES poids que ceux
qu'on optimise (theta), dans le même forward que log pi_theta(tau). Le résidu de
Bellman "poursuit donc sa propre cible" à chaque step de gradient (comme le Q(s',a')
non-target de DQN), ce qui peut déstabiliser l'entraînement.

Ici, Vtheta(s1) peut optionnellement être calculé avec un adapter LoRA séparé et gelé
("target"), synchronisé périodiquement (hard ou soft update) depuis l'adapter "default"
(la policy qu'on optimise réellement). log pi_theta(tau), lui, reste toujours calculé
avec l'adapter "default" (avec gradient), car c'est le terme qu'on veut réellement faire
apprendre.

compute_qvalues_and_targets() distingue donc 3 modes :
  - "policy" : adapter "default" actif, GRADIENT ACTIF -> utilisé pour log pi_theta(tau)
  - "target" : adapter "target" actif (gelé), no_grad     -> utilisé pour Vtheta_target(s1)
  - "ref"    : tous les adapters désactivés (modèle de base), no_grad
               -> utilisé pour log pi_ref(tau) et Vref(s1)

Chaque appel peut aussi choisir de ne calculer QUE log_prob ou QUE value (need_logprob /
need_value), pour éviter de payer le coût de la boucle chunkée sur toute la séquence
quand on n'a besoin que de V(s1) (une seule position).
"""

# reval.py
import torch
from torch.utils.checkpoint import checkpoint


def _get_backbone_and_head(model):
    """
    model est un PeftModel (LoRA) enveloppant un Qwen2ForCausalLM.
    On isole le backbone (sans lm_head) et le lm_head, pour pouvoir
    appliquer lm_head nous-mêmes, chunk par chunk.
    """
    causal_lm = model.base_model.model   # Qwen2ForCausalLM (LoRA injecté dans les sous-modules)
    backbone = causal_lm.model           # Qwen2Model : embeddings + layers + norm final
    lm_head = causal_lm.lm_head
    return backbone, lm_head


def _chunk_logprob_step(hidden_chunk, labels_chunk, mask_chunk, lm_head):
    """Fonction 'pure' (pas de state externe) -> nécessaire pour torch.utils.checkpoint."""
    logits_chunk = lm_head(hidden_chunk)                      # [N, c, V], transitoire
    log_probs = torch.log_softmax(logits_chunk, dim=-1)
    token_logprobs = torch.gather(
        log_probs, dim=-1, index=labels_chunk.unsqueeze(-1)
    ).squeeze(-1)
    return (token_logprobs * mask_chunk).sum(dim=-1)


def _value_index(value_position: str, prompt_start_idx: torch.Tensor, response_mask: torch.Tensor, T: int) -> torch.Tensor:
    """Calcule les indices de position (par séquence) pour une clé de value_position donnée."""
    if value_position == "s1":
        # Comportement original
        return (prompt_start_idx - 1).clamp(min=0)
    elif value_position == "sHplus1":
        # Position du dernier token de la réponse
        # response_mask est aligné sur full_ids : 1.0 pour les tokens de réponse
        # On prend la position du dernier 1.0 dans response_mask
        resp_len = response_mask.sum(dim=1).long()  # [N]
        idx = prompt_start_idx + resp_len - 1  # [N]
        return idx.clamp(min=0, max=T - 1)
    else:
        raise ValueError(f"value_position inconnue: {value_position!r} (attendu: 's1' ou 'sHplus1')")


def compute_qvalues_and_targets(
    model,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    prompt_start_idx: torch.Tensor,
    mode: str = "policy",
    chunk_size: int = 64,
    need_logprob: bool = True,
    need_value: bool = True,
    value_position="s1",

):
    """
    mode :
      - "policy" : adapter "default" actif, gradient ACTIF (utilisé pour log pi_theta(tau))
      - "target" : adapter "target" actif (gelé), no_grad (utilisé pour Vtheta_target(s1))
      - "ref"    : adapters désactivés (modèle de base), no_grad (log pi_ref(tau), Vref(s1))

    need_logprob / need_value : permet de ne calculer qu'un des deux termes (économise
    la boucle chunkée -- coûteuse -- quand on n'a besoin que de V(s1)).

    value_position : soit une chaîne unique ("s1" ou "sHplus1"), soit une liste/tuple de
    chaînes (ex. ["s1", "sHplus1"]). Toutes les positions demandées sont extraites du MÊME
    forward du backbone (un seul passage, un seul appel groupé à lm_head sur les positions
    empilées) au lieu de refaire un forward complet par position -- c'est le principal
    poste de coût pour "ref"/"kl" quand on a besoin à la fois de V(s1) et V(sH+1).

    Retourne (total_logprob_ou_None, v_pos), où v_pos est :
      - un tenseur [N] si value_position est une chaîne unique (comportement original),
      - un dict {position: tenseur [N]} si value_position est une liste/tuple.
    """
    if mode not in ("policy", "target", "ref", "kl"):
        raise ValueError(f"mode inconnu: {mode!r} (attendu: 'policy', 'target', 'ref', 'kl')")

    is_multi = isinstance(value_position, (list, tuple))
    positions = list(value_position) if is_multi else [value_position]

    backbone, lm_head = _get_backbone_and_head(model)

    def _forward():
        backbone_out = backbone(input_ids=full_ids, attention_mask=attention_mask)
        hidden_states = backbone_out.last_hidden_state  # [N, T, H]

        T = hidden_states.shape[1]

        total = None
        if need_logprob:
            shifted_hidden = hidden_states[:, :-1, :]
            labels = full_ids[:, 1:]
            shifted_mask = response_mask[:, 1:]

            total = torch.zeros(hidden_states.shape[0], device=hidden_states.device, dtype=hidden_states.dtype)
            for start in range(0, T - 1, chunk_size):
                end = min(start + chunk_size, T - 1)
                h_chunk = shifted_hidden[:, start:end, :]
                l_chunk = labels[:, start:end]
                m_chunk = shifted_mask[:, start:end]

                if mode == "policy":
                    # seul mode où on a besoin du gradient -> checkpoint pour la mémoire
                    chunk_sum = checkpoint(
                        _chunk_logprob_step, h_chunk, l_chunk, m_chunk, lm_head,
                        use_reentrant=False,
                    )
                else:
                    # "target"/"ref" : no_grad déjà englobant, calcul direct
                    chunk_sum = _chunk_logprob_step(h_chunk, l_chunk, m_chunk, lm_head)
                total = total + chunk_sum

        v_pos = None
        if need_value:
            # Une seule extraction + un seul appel à lm_head pour TOUTES les positions
            # demandées (au lieu d'un forward par position) : gather [N, P, H] puis
            # lm_head appliqué en un batch [N, P, H] -> [N, P, V].
            idx_per_pos = [
                _value_index(vp, prompt_start_idx, response_mask, T) for vp in positions
            ]
            idx_stack = torch.stack(idx_per_pos, dim=1)  # [N, P]
            idx_exp = idx_stack.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1])  # [N, P, H]
            pos_hidden = torch.gather(hidden_states, dim=1, index=idx_exp)  # [N, P, H]
            pos_logits = lm_head(pos_hidden)  # [N, P, V]
            v_all = torch.logsumexp(pos_logits.float(), dim=-1)  # [N, P]

            if is_multi:
                v_pos = {vp: v_all[:, i] for i, vp in enumerate(positions)}
            else:
                v_pos = v_all[:, 0]

        return total, v_pos

    if mode == "policy":
        # adapter "default" doit être actif (garanti par l'appelant / generate_rollouts),
        # gradient actif : pas de no_grad, pas de contexte adapter particulier.
        return _forward()

    elif mode == "target":
        # adapter "target" : gelé, no_grad. On désactive aussi le dropout LoRA le temps
        # du forward (un target network doit être déterministe, pas stochastique).
        was_training = model.training
        model.set_adapter("target")
        model.eval()
        try:
            with torch.no_grad():
                return _forward()
        finally:
            model.set_adapter("default")
            if was_training:
                model.train()

    elif mode == "kl":
        # adapter 'kl_model' : gelé, no_grad, pas de dropout
        was_training = model.training
        model.set_adapter("kl_model")
        model.eval()
        try:
            with torch.no_grad():
                return _forward()
        finally:
            model.set_adapter("default")
            if was_training:
                model.train()

    else:  # mode == "ref"
        with model.disable_adapter():
            with torch.no_grad():
                return _forward()


def reval_loss(
    policy_logprob: torch.Tensor,
    ref_logprob: torch.Tensor,
    v_theta_s1: torch.Tensor,
    v_ref_s1: torch.Tensor,
    v_theta_target_sHplus1: torch.Tensor,
    v_ref_sHplus1: torch.Tensor,
    rewards: torch.Tensor,
    beta: float,
):
    """
    Perte ReVal (résidu de Bellman trajectoire-niveau, Eq. 2 du papier) :

        residual = Vtheta(s1) - Vref(s1) + log pi_theta(tau) - r(tau)/beta - log pi_ref(tau)
        loss     = mean(residual^2)

    Si `v_theta_s1` provient de l'adapter "target" (gelé), il ne porte pas de gradient :
    le résidu ne fait alors apprendre theta QUE via `policy_logprob` (semi-gradient,
    comme le Q-learning avec target network -- la "cible" du résidu ne bouge plus à
    chaque step, seulement lors des synchronisations périodiques).
    """
    residual = (
        v_theta_s1 - v_ref_s1
        + policy_logprob
        - rewards / beta
        - ref_logprob
        - (v_theta_target_sHplus1 - v_ref_sHplus1)
    )
    loss = (residual ** 2).mean()

    stats = {
        "loss": loss.item(),
        "residual_mean": residual.mean().item(),
        "residual_abs_mean": residual.detach().abs().mean().item(),
        "v_theta_s1_mean": v_theta_s1.mean().item(),
        "v_ref_s1_mean": v_ref_s1.mean().item(),
        "v_theta_target_sHplus1_mean": v_theta_target_sHplus1.mean().item(),  # NOUVEAU
        "v_ref_sHplus1_mean": v_ref_sHplus1.mean().item(),
        "logprob_policy_mean": policy_logprob.mean().item(),
        "logprob_ref_mean": ref_logprob.mean().item(),
        "reward_mean": rewards.mean().item(),
    }
    return loss, stats


def normalize_rewards_grpo(rewards: torch.Tensor) -> torch.Tensor:
    """
    Normalisation façon GRPO : r_norm = r - mean(r) par groupe de rollouts issus du
    même prompt.

    rewards : [B, K] (B prompts, K rollouts par prompt)
    Retourne un tenseur [B, K].
    """
    return rewards - rewards.mean(dim=1, keepdim=True)