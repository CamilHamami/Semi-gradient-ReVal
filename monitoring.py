"""
monitoring.py
-------------
Monitoring de l'entraînement ReVal (cf. Section 5 du papier, Figures 3/7/8/9).

Métriques suivies par step :
  - reward_mean / reward_std          : récompense normalisée (GRPO-style) du batch
  - onpolicy_loss                     : perte ReVal de la mise à jour on-policy (Annexe A)
  - offpolicy_loss_mean               : perte ReVal moyenne des K mises à jour off-policy
  - residual_mean / residual_abs_mean : résidu de Bellman trajectoire-niveau (Eq. 2)
  - v_theta_s1 / v_ref_s1             : valeurs V(s1) de la politique courante et de référence
  - kl_approx                         : approximation de KL(pi_theta || pi_ref), via
                                        mean(log pi_theta(tau) - log pi_ref(tau)) -- c'est le
                                        terme qui, d'après la Section 5.5.1 (Eq. 4-5), fait
                                        diminuer le résidu delta au fil de l'entraînement et
                                        justifie le reset périodique du modèle de référence
                                        (Section 5.5.2, Figure 7).
  - grad_norm                         : norme du gradient après clipping (utile pour repérer
                                        les instabilités décrites en Annexe E, Figure 11b).
  - buffer_size                       : taille courante du replay buffer.
  - batch_time                        : temps de traitement du step (s).

Le monitor écrit un CSV en continu (résistant aux crashs) et peut produire, à la demande,
des figures récapitulatives proches de celles du papier.
"""

import csv
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingMonitor:
    log_dir: str = "./monitoring_logs"
    run_name: str = "reval_run"
    csv_flush_every: int = 1          # écrit sur disque à chaque step par défaut
    rolling_window: int = 20          # fenêtre pour les moyennes glissantes affichées en console
    plot_every: int = 0               # si > 0, sauvegarde des courbes tous les N steps

    _rows: list = field(default_factory=list, init=False)
    _csv_path: str = field(default="", init=False)
    _csv_file: Optional[object] = field(default=None, init=False)
    _csv_writer: Optional[object] = field(default=None, init=False)
    _fieldnames: list = field(default_factory=lambda: [
        "step", "wall_time",
        "reward_mean", "reward_std",
        "onpolicy_loss", "offpolicy_loss_mean",
        "residual_mean", "residual_abs_mean",
        "v_theta_s1", "v_ref_s1",
        "v_theta_target_sHplus1", "v_ref_sHplus1",
        "kl_approx", "grad_norm",
        "buffer_size", "batch_time",
    ], init=False)
    _rolling: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        os.makedirs(self.log_dir, exist_ok=True)
        self._csv_path = os.path.join(self.log_dir, f"{self.run_name}.csv")
        write_header = not os.path.exists(self._csv_path)
        self._csv_file = open(self._csv_path, "a", newline="")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._fieldnames)
        if write_header:
            self._csv_writer.writeheader()
            self._csv_file.flush()
        self._start_time = time.time()
        self._rolling = {k: deque(maxlen=self.rolling_window) for k in self._fieldnames if k not in ("step", "wall_time")}

    # ------------------------------------------------------------------
    def log(
        self,
        step: int,
        rewards_norm,                      # tenseur [N] de récompenses normalisées du batch
        onpolicy_stats: dict,               # stats retournées par reval_update_step (on-policy)
        offpolicy_stats_list: list,         # liste de stats des K updates off-policy
        grad_norm_onpolicy: Optional[float] = None,
        grad_norm_offpolicy: Optional[list] = None,
        buffer_size: int = 0,
        batch_time: Optional[float] = None,
    ):
        """Enregistre une ligne de métriques pour le step courant."""
        reward_mean = float(rewards_norm.mean().item())
        reward_std = float(rewards_norm.std().item()) if rewards_norm.numel() > 1 else 0.0

        offpolicy_loss_mean = (
            sum(s["loss"] for s in offpolicy_stats_list) / len(offpolicy_stats_list)
            if offpolicy_stats_list else float("nan")
        )

        # kl_approx : on utilise la moyenne des logprob_policy_mean - logprob_ref_mean sur
        # on-policy + off-policy comme proxy de KL(pi_theta || pi_ref) (cf. Section 5.5.1).
        all_stats = [onpolicy_stats] + offpolicy_stats_list
        kl_terms = [s["logprob_policy_mean"] - s["logprob_ref_mean"] for s in all_stats]
        kl_approx = sum(kl_terms) / len(kl_terms)

        grad_norms = []
        if grad_norm_onpolicy is not None:
            grad_norms.append(grad_norm_onpolicy)
        if grad_norm_offpolicy:
            grad_norms.extend(grad_norm_offpolicy)
        grad_norm = sum(grad_norms) / len(grad_norms) if grad_norms else float("nan")

        row = {
            "step": step,
            "wall_time": round(time.time() - self._start_time, 2),
            "reward_mean": reward_mean,
            "reward_std": reward_std,
            "onpolicy_loss": onpolicy_stats["loss"],
            "offpolicy_loss_mean": offpolicy_loss_mean,
            "residual_mean": onpolicy_stats["residual_mean"],
            "residual_abs_mean": onpolicy_stats["residual_abs_mean"],
            "v_theta_s1": onpolicy_stats["v_theta_s1_mean"],
            "v_ref_s1": onpolicy_stats["v_ref_s1_mean"],
            "v_theta_target_sHplus1": onpolicy_stats["v_theta_target_sHplus1_mean"],  # NOUVEAU
            "v_ref_sHplus1": onpolicy_stats["v_ref_sHplus1_mean"],
            "kl_approx": kl_approx,
            "grad_norm": grad_norm,
            "buffer_size": buffer_size,
            "batch_time": batch_time if batch_time is not None else float("nan"),
        }

        self._rows.append(row)
        self._csv_writer.writerow(row)
        if step % self.csv_flush_every == 0:
            self._csv_file.flush()

        for k, v in row.items():
            if k in self._rolling:
                self._rolling[k].append(v)

        if self.plot_every and step % self.plot_every == 0:
            self.plot()

        return row

    # ------------------------------------------------------------------
    def rolling_summary(self) -> dict:
        """Moyennes glissantes sur les `rolling_window` derniers steps, pour l'affichage console."""
        return {
            k: (sum(v) / len(v) if len(v) > 0 else float("nan"))
            for k, v in self._rolling.items()
        }

    def print_summary(self, step: int):
        s = self.rolling_summary()
        print(
            f"  [monitor] step={step} "
            f"reward={s['reward_mean']:.4f} "
            f"onpolicy_loss={s['onpolicy_loss']:.4f} "
            f"offpolicy_loss={s['offpolicy_loss_mean']:.4f} "
            f"residual_abs={s['residual_abs_mean']:.4f} "
            f"kl~{s['kl_approx']:.4f} "
            f"grad_norm={s['grad_norm']:.4f}"
        )

    # ------------------------------------------------------------------
    def plot(self, save_path: Optional[str] = None):
        """Génère des courbes récapitulatives."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not self._rows:
            return

        steps = [r["step"] for r in self._rows]

        # On passe de 2x3 à 2x4 pour ajouter une colonne
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))

        # Récompense
        axes[0, 0].plot(steps, [r["reward_mean"] for r in self._rows], color="tab:red")
        axes[0, 0].set_title("Reward (normalized, GRPO-style)")
        axes[0, 0].set_xlabel("Step")

        # Loss
        axes[0, 1].plot(steps, [r["onpolicy_loss"] for r in self._rows], label="on-policy")
        axes[0, 1].plot(steps, [r["offpolicy_loss_mean"] for r in self._rows], label="off-policy (avg)")
        axes[0, 1].set_title("ReVal loss")
        axes[0, 1].set_xlabel("Step")
        axes[0, 1].legend()

        # Résidu
        axes[0, 2].plot(steps, [r["residual_abs_mean"] for r in self._rows], color="tab:purple")
        axes[0, 2].set_title("|Bellman residual| (mean)")
        axes[0, 2].set_xlabel("Step")

        # NOUVEAU : V(s_{H+1})
        axes[0, 3].plot(steps, [r.get("v_theta_target_sHplus1", float("nan")) for r in self._rows], 
                        label="V_theta_target(sH+1)", color="tab:cyan")
        axes[0, 3].plot(steps, [r.get("v_ref_sHplus1", float("nan")) for r in self._rows], 
                        label="V_ref(sH+1)", color="tab:olive")
        axes[0, 3].set_title("V(s_{H+1}) terminal")
        axes[0, 3].set_xlabel("Step")
        axes[0, 3].legend()

        # V(s1)
        axes[1, 0].plot(steps, [r["v_theta_s1"] for r in self._rows], label="V_theta(s1)")
        axes[1, 0].plot(steps, [r["v_ref_s1"] for r in self._rows], label="V_ref(s1)")
        axes[1, 0].set_title("Value of initial state")
        axes[1, 0].set_xlabel("Step")
        axes[1, 0].legend()

        # KL
        axes[1, 1].plot(steps, [r["kl_approx"] for r in self._rows], color="tab:green")
        axes[1, 1].set_title("KL(pi_theta || pi_ref) [approx]")
        axes[1, 1].set_xlabel("Step")
        axes[1, 1].set_yscale("symlog")

        # Gradient norm
        axes[1, 2].plot(steps, [r["grad_norm"] for r in self._rows], color="tab:orange")
        axes[1, 2].set_title("Gradient norm (pre-clip)")
        axes[1, 2].set_xlabel("Step")
        axes[1, 2].set_yscale("log")

        # Dernier graphique vide ou on peut mettre autre chose (buffer size par exemple)
        axes[1, 3].plot(steps, [r["buffer_size"] for r in self._rows], color="tab:brown")
        axes[1, 3].set_title("Buffer size")
        axes[1, 3].set_xlabel("Step")

        fig.suptitle(f"ReVal training monitor -- {self.run_name}")
        fig.tight_layout()

        out = save_path or os.path.join(self.log_dir, f"{self.run_name}_curves.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        return out

    # ------------------------------------------------------------------
    def close(self):
        self._csv_file.flush()
        self._csv_file.close()