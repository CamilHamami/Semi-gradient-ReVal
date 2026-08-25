"""
bufferplus.py
---------
Replay buffer "curriculum" : le sampling off-policy ne tire plus uniformément parmi
toutes les trajectoires collectées, mais suit la logique suivante (par epoch) :

  1. Chaque prompt est associé à une "facilité" = (nb de rollouts corrects) / NUM_ROLLOUTS,
     calculée à partir des N rollouts on-policy collectés pour ce prompt durant l'epoch
     courante.
  2. facilité == 0 (aucun rollout correct)  -> le prompt est totalement EXCLU du sampling
     off-policy de l'epoch (trop difficile : aucun signal positif à renforcer).
  3. facilité > 0 -> le prompt reste éligible, et il est priorisé selon sa difficulté :
     plus il a peu de succès (parmi les prompts éligibles), plus il est tiré souvent.
  4. Pour chaque trajectoire tirée du buffer, on choisit d'abord, avec probabilité `p`,
     de tirer parmi les rollouts CORRECTS (r=1) d'un prompt éligible, sinon parmi les
     rollouts INCORRECTS (r=0) d'un prompt éligible. Le prompt lui-même est choisi selon
     la pondération de difficulté du point 3 (parmi les prompts qui possèdent bien une
     trajectoire du type demandé).

Important : cette logique n'a de sens qu'au sein d'une même epoch (la facilité d'un
prompt est recalculée à chaque epoch, à partir des rollouts on-policy de cette epoch).
Il faut donc appeler `reset_epoch()` au début de chaque epoch dans la boucle
d'entraînement (voir note en bas de fichier).

Capacité : le buffer respecte `capacity` (exprimée en nombre de trajectoires) via une
VRAIE éviction FIFO au niveau des BATCHS (chaque appel à `add_batch` = un batch) : quand
l'ajout d'un nouveau batch dépasserait la capacité, on éjecte les batchs les plus anciens
(et tous leurs prompts/trajectoires associés) jusqu'à ce que ça rentre.
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List

import config

import torch


@dataclass
class Trajectory:
    """Une trajectoire individuelle, sans padding, prête à être re-paddée au sampling."""
    prompt_ids: torch.Tensor    # [Lp] tokens du prompt (padding gauche déjà retiré)
    response_ids: torch.Tensor  # [Lr] tokens de la réponse générée (padding droit déjà retiré)
    reward: float                # récompense scalaire associée (déjà normalisée si besoin)


@dataclass
class ReplayBatch:
    """Batch collationné et re-paddé (à droite), prêt à être passé au modèle."""
    full_ids: torch.Tensor          # [N, T]
    attention_mask: torch.Tensor    # [N, T]
    response_mask: torch.Tensor     # [N, T]  aligné sur full_ids (1.0 = token de réponse)
    prompt_start_idx: torch.Tensor  # [N] (long) longueur du prompt de chaque trajectoire
    rewards: torch.Tensor           # [N]


class ReplayBuffer:
    """
    Buffer scopé à l'epoch courante, avec sampling curriculum (facilité/difficulté)
    ET respect réel de `capacity` via éviction FIFO au niveau des batchs.
    """

    def __init__(self, capacity: int, pad_token_id: int):
        self.capacity = capacity
        self.pad_token_id = pad_token_id
        self.reset_epoch()

    def reset_epoch(self):
        """
        A appeler au DEBUT de chaque epoch, avant la première génération de rollouts.
        Réinitialise toutes les structures liées à la facilité/difficulté des prompts,
        qui ne sont valables que pour les rollouts collectés au sein de l'epoch courante.
        """
        # prompt_id -> nombre de rollouts corrects (sur NUM_ROLLOUTS) pour ce prompt cette epoch
        self.prompt_success_count: Dict[int, int] = {}

        # prompt_id -> {"success": [Trajectory, ...], "failure": [Trajectory, ...]}
        self.prompt_trajectories: Dict[int, Dict[str, List[Trajectory]]] = {}

        self.id_to_prompt: Dict[int, torch.Tensor] = {}
        self.prompt_to_id: Dict[tuple, int] = {}
        self.current_id = 0

        # Compteur maintenu à jour à chaque ajout/éviction (remplace l'ancien len(self.buffer))
        self.current_length = 0

        # File FIFO des batchs ajoutés : chaque entrée = liste des prompt_id ajoutés
        # ensemble lors d'un même appel à add_batch. Sert uniquement à l'éviction.
        self.batch_queue: deque = deque()

    def __len__(self):
        return self.current_length

    def _get_or_create_prompt_id(self, prompt_ids: torch.Tensor) -> int:
        key = tuple(prompt_ids.tolist())
        if key in self.prompt_to_id:
            return self.prompt_to_id[key]
        pid = self.current_id
        self.current_id += 1
        self.prompt_to_id[key] = pid
        self.id_to_prompt[pid] = prompt_ids
        self.prompt_trajectories[pid] = {"success": [], "failure": []}
        self.prompt_success_count[pid] = 0
        return pid

    def _evict_oldest_batch(self):
        """Ejecte le batch le plus anciennement ajouté (et tous ses prompts/trajectoires)."""
        if not self.batch_queue:
            return
        pids_to_remove = self.batch_queue.popleft()
        for pid in pids_to_remove:
            group = self.prompt_trajectories.pop(pid, None)
            if group is None:
                continue  # déjà retiré (ne devrait pas arriver, sécurité)
            n_removed = len(group["success"]) + len(group["failure"])
            self.current_length -= n_removed

            self.prompt_success_count.pop(pid, None)
            prompt_tensor = self.id_to_prompt.pop(pid, None)
            if prompt_tensor is not None:
                key = tuple(prompt_tensor.tolist())
                self.prompt_to_id.pop(key, None)

    def add_batch(
        self,
        full_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
        prompt_len: int,
        rewards: torch.Tensor,
    ):
        """
        Découpe un batch fraîchement généré (cf. utils.generate_rollouts) en trajectoires
        "propres", calcule la facilité de chaque prompt (succès/NUM_ROLLOUTS) et les range
        dans les bons buckets (success/failure) pour le sampling curriculum.

        Avant d'ajouter, éjecte les batchs les plus anciens si besoin pour respecter `capacity`
        (en nombre de trajectoires).

        Les lignes sont supposées ordonnées par blocs de NUM_ROLLOUTS consécutifs partageant
        le même prompt (c'est le cas dans train_reval.py, via repeat_interleave / la
        construction de `expanded_prompts`).
        """
        full_ids = full_ids.detach().cpu()
        prompt_attention_mask = prompt_attention_mask.detach().cpu()
        response_mask = response_mask.detach().cpu()
        rewards = rewards.detach().cpu()

        n = full_ids.shape[0]
        assert n % config.NUM_ROLLOUTS == 0, (
            "add_batch attend des blocs complets de NUM_ROLLOUTS trajectoires par prompt "
            f"(n={n}, NUM_ROLLOUTS={config.NUM_ROLLOUTS})"
        )

        # ---- Eviction FIFO préalable pour respecter la capacité ----
        n_evicted_batches = 0
        while self.current_length + n > self.capacity and self.batch_queue:
            self._evict_oldest_batch()
            n_evicted_batches += 1
        if n_evicted_batches > 0:
            print(
                f"[ReplayBuffer] {n_evicted_batches} batch(s) le/les plus ancien(s) éjecté(s) "
                f"pour respecter capacity={self.capacity} (current_length={self.current_length})"
            )

        pids_this_call = []
        current_pid = None

        for i in range(n):
            n_pad_left = int(prompt_len - prompt_attention_mask[i].sum().item())
            prompt_ids = full_ids[i, n_pad_left:prompt_len].clone()

            resp_len = int(response_mask[i].sum().item())
            response_ids = full_ids[i, prompt_len:prompt_len + resp_len].clone()

            reward_i = float(rewards[i].item())

            # Nouveau prompt rencontré cette epoch -> on lui attribue un id (ou réutilise
            # le même id si ce prompt a déjà été vu cette epoch, par sécurité).
            if i % config.NUM_ROLLOUTS == 0:
                current_pid = self._get_or_create_prompt_id(prompt_ids)
                pids_this_call.append(current_pid)

            traj = Trajectory(prompt_ids=prompt_ids, response_ids=response_ids, reward=reward_i)

            bucket = "success" if reward_i > 0.5 else "failure"
            self.prompt_trajectories[current_pid][bucket].append(traj)
            if bucket == "success":
                self.prompt_success_count[current_pid] += 1

        self.current_length += n
        self.batch_queue.append(pids_this_call)

    def _difficulty_weight(self, pid: int) -> float:
        """
        Poids de priorité = nombre d'échecs du prompt (NUM_ROLLOUTS - succès).
        Plus un prompt éligible (facilité > 0) a d'échecs, plus il est difficile
        (tout en restant résoluble), et plus on le tire souvent.
        +eps pour ne jamais avoir un poids nul (cas facilité == 1, prompt "parfait").
        """
        c = self.prompt_success_count[pid]
        return (config.NUM_ROLLOUTS - c) + 1e-6

    def sample(self, batch_size: int, device, p: float) -> ReplayBatch:
        """
        Echantillonne `batch_size` trajectoires selon la logique curriculum décrite en
        haut de fichier.

        p : probabilité, pour CHAQUE élément du batch, de tirer côté "succès" (r=1)
            plutôt que côté "échec" (r=0), parmi les prompts éligibles (facilité > 0).
        """
        eligible_pids = [pid for pid, c in self.prompt_success_count.items() if c > 0]

        if not eligible_pids:
            # Cas dégénéré (fréquent en tout début d'entraînement) : AUCUN prompt n'a
            # encore de facilité > 0 cette epoch (tout raté jusqu'ici). Plutôt que de
            # planter, on abandonne temporairement le curriculum et on tire uniformément
            # parmi TOUTES les trajectoires actuellement dans le buffer (dict), sans
            # matérialiser de liste à plat.
            assert self.current_length > 0, "Replay buffer totalement vide, impossible d'échantillonner."
            print(
                "[ReplayBuffer] ⚠️ Aucun prompt avec facilité > 0 cette epoch -- "
                "fallback sur un tirage uniforme (curriculum désactivé pour ce sample())."
            )
            trajs = self._sample_uniform_fallback(batch_size)
            return self._collate(trajs, device)

        success_pool = [pid for pid in eligible_pids if self.prompt_trajectories[pid]["success"]]
        failure_pool = [pid for pid in eligible_pids if self.prompt_trajectories[pid]["failure"]]

        success_weights = [self._difficulty_weight(pid) for pid in success_pool]
        failure_weights = [self._difficulty_weight(pid) for pid in failure_pool]

        trajs: List[Trajectory] = []
        for _ in range(batch_size):
            want_success = random.random() < p

            if want_success and success_pool:
                pool, weights, bucket = success_pool, success_weights, "success"
            elif (not want_success) and failure_pool:
                pool, weights, bucket = failure_pool, failure_weights, "failure"
            elif success_pool:
                # fallback : le côté désiré est vide cette epoch, on retombe sur l'autre
                pool, weights, bucket = success_pool, success_weights, "success"
            else:
                pool, weights, bucket = failure_pool, failure_weights, "failure"

            assert pool, "Replay buffer vide : aucune trajectoire disponible cette epoch."

            pid = random.choices(pool, weights=weights, k=1)[0]
            traj = random.choice(self.prompt_trajectories[pid][bucket])
            trajs.append(traj)

        return self._collate(trajs, device)

    def _sample_uniform_fallback(self, batch_size: int) -> List[Trajectory]:
        """
        Tire `batch_size` trajectoires uniformément parmi TOUTES celles actuellement
        stockées (tous prompts confondus, success+failure), sans dupliquer le stockage
        dans une liste à plat : on pondère le choix du prompt par son nombre de
        trajectoires, puis on tire uniformément dans son groupe combiné (équivalent
        statistiquement à un tirage uniforme sur la multiset complète des trajectoires).
        """
        pids = list(self.prompt_trajectories.keys())
        combined_by_pid = {
            pid: self.prompt_trajectories[pid]["success"] + self.prompt_trajectories[pid]["failure"]
            for pid in pids
        }
        sizes = [len(combined_by_pid[pid]) for pid in pids]

        chosen_pids = random.choices(pids, weights=sizes, k=batch_size)
        return [random.choice(combined_by_pid[pid]) for pid in chosen_pids]

    def _collate(self, trajs: List[Trajectory], device) -> ReplayBatch:
        """Re-padding à droite d'une liste de trajectoires en un ReplayBatch."""
        lengths = [t.prompt_ids.shape[0] + t.response_ids.shape[0] for t in trajs]
        max_len = max(lengths)
        n = len(trajs)

        full_ids = torch.full((n, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((n, max_len), dtype=torch.long)
        response_mask = torch.zeros((n, max_len), dtype=torch.float)
        prompt_start_idx = torch.zeros(n, dtype=torch.long)
        rewards = torch.zeros(n, dtype=torch.float)

        for i, t in enumerate(trajs):
            Lp = t.prompt_ids.shape[0]
            Lr = t.response_ids.shape[0]
            full_ids[i, :Lp] = t.prompt_ids
            full_ids[i, Lp:Lp + Lr] = t.response_ids
            attention_mask[i, :Lp + Lr] = 1
            response_mask[i, Lp:Lp + Lr] = 1.0
            prompt_start_idx[i] = Lp
            rewards[i] = t.reward

        return ReplayBatch(
            full_ids=full_ids.to(device),
            attention_mask=attention_mask.to(device),
            response_mask=response_mask.to(device),
            prompt_start_idx=prompt_start_idx.to(device),
            rewards=rewards.to(device),
        )