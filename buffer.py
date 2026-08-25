"""
buffer.py
---------
Replay buffer FIFO pour ReVal (cf. Section 4.3 du papier).

Principe (papier) : buffer FIFO de taille M. À chaque itération, B nouvelles
trajectoires sont ajoutées et les plus anciennes sont évincées si la capacité est
dépassée. On effectue ensuite K mises à jour, chacune tirant un batch de taille B
uniformément dans le buffer. Une trajectoire reste en moyenne floor(M/B) itérations
dans le buffer et contribue à ~K mises à jour de gradient (Eq. 3 du papier).

Détail d'implémentation : chaque trajectoire est stockée "propre", c'est-à-dire sans
le padding gauche du prompt (introduit par le tokenizer pour la génération en batch)
ni le padding droit de la réponse (tokens après l'EOS). Cela permet de re-paddér
librement chaque batch échantillonné, même si les trajectoires proviennent
d'itérations différentes avec des tailles de prompt / réponse différentes (ce qui
arrive naturellement puisque le prompt est paddé dynamiquement par batch dans
data_loader.py, et que generate() peut s'arrêter plus ou moins tôt selon les
itérations).
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import List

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
    """Buffer FIFO de capacité `capacity` (exprimée en nombre de trajectoires)."""

    def __init__(self, capacity: int, pad_token_id: int):
        self.capacity = capacity
        self.pad_token_id = pad_token_id
        self.buffer: deque = deque()

    def __len__(self):
        return len(self.buffer)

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
        "propres" et les ajoute au buffer, en évinçant les plus anciennes si besoin (FIFO).

        full_ids               : [N, T] = `full_ids`/`generated` retourné par generate_rollouts
                                  (prompt paddé à gauche, réponse potentiellement paddée à
                                  droite après l'EOS).
        prompt_attention_mask   : [N, prompt_len] masque d'attention du prompt AVANT génération
                                  (1 = token réel, 0 = padding gauche). Permet de retrouver,
                                  pour chaque ligne, où commence le vrai prompt.
        response_mask           : [N, T - prompt_len] masque de réponse retourné par
                                  generate_rollouts (1.0 = token de réponse réel, 0 = padding).
        prompt_len              : longueur (commune, pour ce batch) du prompt paddé.
        rewards                 : [N] récompense scalaire par trajectoire (déjà normalisée
                                  si l'on utilise la normalisation façon GRPO).
        """
        full_ids = full_ids.detach().cpu()
        prompt_attention_mask = prompt_attention_mask.detach().cpu()
        response_mask = response_mask.detach().cpu()
        rewards = rewards.detach().cpu()

        n = full_ids.shape[0]
        for i in range(n):
            n_pad_left = int(prompt_len - prompt_attention_mask[i].sum().item())
            prompt_ids = full_ids[i, n_pad_left:prompt_len].clone()

            resp_len = int(response_mask[i].sum().item())
            response_ids = full_ids[i, prompt_len:prompt_len + resp_len].clone()

            self.buffer.append(
                Trajectory(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    reward=float(rewards[i].item()),
                )
            )

        while len(self.buffer) > self.capacity:
            self.buffer.popleft()

    def sample(self, batch_size: int, device, p=None) -> ReplayBatch:
        """
        Échantillonne `batch_size` trajectoires uniformément (avec remise, comme dans le
        papier : chaque trajectoire a probabilité B/M d'être tirée à chaque update) et les
        recollationne en un batch paddé à droite.
        """
        assert len(self.buffer) > 0, "Le replay buffer est vide, impossible d'échantillonner."

        trajs: List[Trajectory] = [random.choice(self.buffer) for _ in range(batch_size)]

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