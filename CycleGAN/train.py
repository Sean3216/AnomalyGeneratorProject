# train.py (with LR scheduler + EarlyStopping)
import os
import torch
from torch import nn
import torch.nn.functional as F
import torch.nn.utils as nn_utils
from tqdm import tqdm
import itertools
import random
import math
from datetime import datetime

from backbone.generator import UNet
from backbone.discriminator import Discriminator
from losses import (
    discriminator_loss,
    generator_loss_from_logits,
    cycle_consistency_loss,
    identity_loss,
)
from utils import grad_norm
from data import * 
import pandas as pd

# -------------------------
# EarlyStopping helper
# -------------------------
class EarlyStopping:
    """
    Simple early stopping that monitors a metric and stops when it doesn't improve.
    mode: 'min' (lower is better) or 'max' (higher is better)
    """
    def __init__(self, patience=10, delta=1e-4, mode='min', verbose=False, save_best=False, save_dir='best_models'):
        self.patience = int(patience)
        self.delta = float(delta)
        self.mode = mode
        self.verbose = verbose
        self.save_best = save_best
        self.save_dir = save_dir
        self.best_score = None
        self.num_bad_epochs = 0
        self.best_epoch = None
        if self.save_best:
            os.makedirs(self.save_dir, exist_ok=True)

    def is_improvement(self, current):
        if self.best_score is None:
            return True
        if self.mode == 'min':
            return current < (self.best_score - self.delta)
        else:
            return current > (self.best_score + self.delta)

    def step(self, current, epoch=None, trainer_obj: object = None):
        """
        current: scalar metric value (float)
        trainer_obj: CycleGANTrainer instance (optional) to save models when improved
        returns: (should_stop: bool, improved: bool)
        """
        improved = False
        if self.is_improvement(current):
            improved = True
            self.best_score = float(current)
            self.num_bad_epochs = 0
            self.best_epoch = int(epoch) if epoch is not None else None
            if self.save_best and trainer_obj is not None:
                # Save generator and discriminator state dicts with epoch and metric in filename
                prefix = f"epoch{epoch:03d}_{self.mode}_{current:.6f}"
                torch.save(trainer_obj.G_norm_abnorm.state_dict(), os.path.join(self.save_dir, f"G_norm_abnorm_{prefix}.pth"))
                torch.save(trainer_obj.G_abnorm_norm.state_dict(), os.path.join(self.save_dir, f"G_abnorm_norm_{prefix}.pth"))
                torch.save(trainer_obj.D_norm_abnorm.state_dict(), os.path.join(self.save_dir, f"D_norm_abnorm_{prefix}.pth"))
                torch.save(trainer_obj.D_abnorm_norm.state_dict(), os.path.join(self.save_dir, f"D_abnorm_norm_{prefix}.pth"))
                if self.verbose:
                    print(f"[EarlyStopping] Improved metric -> saved models to {self.save_dir} (epoch {epoch})")
        else:
            self.num_bad_epochs += 1

        should_stop = self.num_bad_epochs >= self.patience
        return should_stop, improved

# -------------------------
# ImagePool (unchanged)
# -------------------------
class ImagePool:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.images = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        result = []
        for img in images:
            img = img.unsqueeze(0)
            if len(self.images) < self.max_size:
                self.images.append(img.clone())
                result.append(img)
            else:
                if random.random() > 0.5:
                    idx = random.randint(0, self.max_size - 1)
                    old = self.images[idx].clone()
                    self.images[idx] = img.clone()
                    result.append(old)
                else:
                    result.append(img)
        return torch.cat(result, dim=0).to(images.device)

# -------------------------
# CycleGAN trainer with scheduler + early stopping
# -------------------------
class CycleGANTrainer:
    def __init__(
        self,
        device: torch.device = None,
        lr: float = 0.00001,                    # base lr used in your original code arguments
        lambda_cyc: float = 10.0,
        lambda_id: float = 0.0,
        use_lsgan: bool = False,
        pool_size: int = 50,
        # scheduler / early stopping arguments (defaults can be tuned)
        lr_decay_start: int = 50,               # epoch after which linear decay starts
        early_stopping_patience: int = 20,
        early_stopping_delta: float = 1e-4,
        early_stopping_monitor: str = "loss_G_gan",
        early_stopping_mode: str = "min",
        early_stopping_save_best: bool = False,
        scheduler_enabled: bool = True,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Generators
        self.G_norm_abnorm = UNet(in_channels=3, out_channels=3).to(self.device)
        self.G_abnorm_norm = UNet(in_channels=3, out_channels=3).to(self.device)

        # Discriminators (single-input Discriminators expected)
        self.D_norm_abnorm = Discriminator(in_channels=3).to(self.device)
        self.D_abnorm_norm = Discriminator(in_channels=3).to(self.device)

        # Opts (keep betas as before)
        betas = (0.5, 0.999)
        # Note: original code used lr*100 for some optimizers; keep that mapping but user can pass lr accordingly
        self.G_norm_abnorm_opt = torch.optim.Adam(self.G_norm_abnorm.parameters(), lr=lr, betas=betas)
        self.G_abnorm_norm_opt = torch.optim.Adam(self.G_abnorm_norm.parameters(), lr=lr, betas=betas)
        self.D_norm_abnorm_opt = torch.optim.Adam(self.D_norm_abnorm.parameters(), lr=lr, betas=betas)
        self.D_abnorm_norm_opt = torch.optim.Adam(self.D_abnorm_norm.parameters(), lr=lr, betas=betas)

        # Loss config
        self.lambda_cyc = lambda_cyc
        self.lambda_id = lambda_id
        self.use_lsgan = use_lsgan

        # Pools
        self.pool_abnorm = ImagePool(max_size=pool_size)
        self.pool_norm = ImagePool(max_size=pool_size)

        # Summaries
        self.record = []

        # Scheduler & early stopping config
        self.scheduler_enabled = bool(scheduler_enabled)
        self.lr_decay_start = int(lr_decay_start)
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            delta=early_stopping_delta,
            mode=early_stopping_mode,
            verbose=True,
            save_best=early_stopping_save_best,
            save_dir="exported_models/best_models",
        )
        self.early_stopping_monitor = early_stopping_monitor
        self.early_stopping_mode = early_stopping_mode

        # track schedulers (created at train start)
        self._schedulers = None

    def _make_linear_lr_scheduler(self, opt, total_epochs, decay_start):
        """
        returns a LambdaLR that keeps lr constant for decay_start epochs and
        linearly decays it to zero over (total_epochs - decay_start) epochs.
        """
        def lambda_rule(epoch):
            if epoch < decay_start:
                return 1.0
            else:
                # linear decay
                return max(0.0, 1.0 - float(epoch - decay_start) / float(max(1, total_epochs - decay_start)))
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda_rule)

    def train(self, abnormal_loader, normal_loader, epochs=100, print_every=10):
        # set train mode
        for m in (self.G_norm_abnorm, self.G_abnorm_norm, self.D_norm_abnorm, self.D_abnorm_norm):
            m.train()

        # create schedulers now that we know epochs
        if self.scheduler_enabled:
            self._schedulers = {
                "G1": self._make_linear_lr_scheduler(self.G_norm_abnorm_opt, total_epochs=epochs, decay_start=self.lr_decay_start),
                "G2": self._make_linear_lr_scheduler(self.G_abnorm_norm_opt, total_epochs=epochs, decay_start=self.lr_decay_start),
                "D1": self._make_linear_lr_scheduler(self.D_norm_abnorm_opt, total_epochs=epochs, decay_start=self.lr_decay_start),
                "D2": self._make_linear_lr_scheduler(self.D_abnorm_norm_opt, total_epochs=epochs, decay_start=self.lr_decay_start),
            }
        else:
            self._schedulers = {}

        abnormal_iter = iter(itertools.cycle(abnormal_loader))

        for epoch in range(epochs):
            running_metrics = {}
            loop = tqdm(enumerate(normal_loader), total=len(normal_loader), desc=f"Epoch {epoch}", unit="batch")
            for b, normal_batch in loop:
                # get inputs (dataloader may yield tuples)
                if isinstance(normal_batch, (list, tuple)):
                    normal_images = normal_batch[0].to(self.device)
                else:
                    normal_images = normal_batch.to(self.device)

                abnormal_item = next(abnormal_iter)
                if isinstance(abnormal_item, (list, tuple)):
                    abnormal_images = abnormal_item[0].to(self.device)
                else:
                    abnormal_images = abnormal_item.to(self.device)

                # -------------------------
                # 1) Forward pass (generators) - produce fakes and reconstructions
                # -------------------------
                fake_abnorm = self.G_norm_abnorm(normal_images)
                recon_normal = self.G_abnorm_norm(fake_abnorm)

                fake_norm = self.G_abnorm_norm(abnormal_images)
                recon_abnormal = self.G_norm_abnorm(fake_norm)

                # Cycle-consistency loss (L1)
                L_cyc_raw = cycle_consistency_loss(recon_normal, normal_images, recon_abnormal, abnormal_images)
                L_cyc = self.lambda_cyc * L_cyc_raw

                # -------------------------
                # 2) Discriminator updates (use detached fakes; optionally from pool)
                # Note: Divide discriminator loss by 2 before backward (paper).
                # -------------------------
                # D_norm_abnorm: judges abnormal images (real=abnormal_images, fake=fake_abnorm)
                self.D_norm_abnorm_opt.zero_grad()
                fake_abnorm_for_D = self.pool_abnorm.query(fake_abnorm.detach())
                logits_real_norm = self.D_norm_abnorm(abnormal_images)
                logits_fake_norm = self.D_norm_abnorm(fake_abnorm_for_D)
                loss_D_norm = discriminator_loss(logits_real_norm, logits_fake_norm, use_lsgan=self.use_lsgan)
                loss_D_norm_used = 0.5 * loss_D_norm  # paper divides D objective by 2
                loss_D_norm_used.backward()
                nn_utils.clip_grad_norm_(self.D_norm_abnorm.parameters(), max_norm = 5.0)
                self.D_norm_abnorm_opt.step()

                # D_abnorm_norm: judges normal images (real=normal_images, fake=fake_norm)
                self.D_abnorm_norm_opt.zero_grad()
                fake_norm_for_D = self.pool_norm.query(fake_norm.detach())
                logits_real_ab = self.D_abnorm_norm(normal_images)
                logits_fake_ab = self.D_abnorm_norm(fake_norm_for_D)
                loss_D_ab = discriminator_loss(logits_real_ab, logits_fake_ab, use_lsgan=self.use_lsgan)
                loss_D_ab_used = 0.5 * loss_D_ab
                loss_D_ab_used.backward()
                nn_utils.clip_grad_norm_(self.D_abnorm_norm.parameters(), max_norm = 5.0)
                self.D_abnorm_norm_opt.step()

                # -------------------------
                # 3) Generator adversarial losses (discriminator outputs on non-detached fakes)
                # -------------------------
                logits_fake_abnorm_for_G = self.D_norm_abnorm(fake_abnorm)  # no detach
                G_norm_abnorm_adv = generator_loss_from_logits(logits_fake_abnorm_for_G, use_lsgan=self.use_lsgan)

                logits_fake_norm_for_G = self.D_abnorm_norm(fake_norm)
                G_abnorm_norm_adv = generator_loss_from_logits(logits_fake_norm_for_G, use_lsgan=self.use_lsgan)

                L_gan = G_norm_abnorm_adv + G_abnorm_norm_adv

                # -------------------------
                # 4) Identity loss (optional)
                # -------------------------
                if self.lambda_id > 0.0:
                    id1 = identity_loss(self.G_abnorm_norm, normal_images)
                    id2 = identity_loss(self.G_norm_abnorm, abnormal_images)
                    L_id = id1 + id2
                    L_id = self.lambda_id * L_id
                else:
                    L_id = torch.tensor(0.0, device=self.device)

                # -------------------------
                # 5) Full generator update
                # -------------------------
                L_G_total = L_gan + L_cyc + L_id

                self.G_norm_abnorm_opt.zero_grad()
                self.G_abnorm_norm_opt.zero_grad()

                L_G_total.backward()

                # check gradients (before optimizer.step())
                g_grad_norm = grad_norm(self.G_norm_abnorm.parameters()) + grad_norm(self.G_abnorm_norm.parameters())
                d1_grad_norm = grad_norm(self.D_norm_abnorm.parameters())
                d2_grad_norm = grad_norm(self.D_abnorm_norm.parameters())

                self.G_norm_abnorm_opt.step()
                self.G_abnorm_norm_opt.step()

                # -------------------------
                # Diagnostics & recording (per-batch)
                # -------------------------
                with torch.no_grad():
                    # Mean logits (D was called on detached pool fakes for update)
                    mean_logit_real_norm = float(logits_real_norm.mean().cpu().item())
                    mean_logit_fake_norm_forD = float(logits_fake_norm.mean().cpu().item())

                    mean_logit_real_ab = float(logits_real_ab.mean().cpu().item())
                    mean_logit_fake_ab_forD = float(logits_fake_ab.mean().cpu().item())

                    # Also compute generator-facing logits (no detach) to see what G is seeing
                    mean_logit_fake_norm_forG = float(logits_fake_norm_for_G.mean().cpu().item())
                    mean_logit_fake_ab_forG = float(logits_fake_abnorm_for_G.mean().cpu().item())

                    # Convert to probabilities for simple accuracy measure (BCE-style)
                    prob_real_norm = torch.sigmoid(logits_real_norm)
                    prob_fake_norm_forG = torch.sigmoid(logits_fake_norm_for_G)
                    prob_real_ab = torch.sigmoid(logits_real_ab)
                    prob_fake_ab_forG = torch.sigmoid(logits_fake_abnorm_for_G)

                    # Accuracy estimates (batch-size=1 => 0 or 1 each)
                    acc_real_norm = float((prob_real_norm > 0.5).float().mean().cpu().item())
                    acc_fake_norm = float((prob_fake_norm_forG <= 0.5).float().mean().cpu().item())
                    acc_real_ab = float((prob_real_ab > 0.5).float().mean().cpu().item())
                    acc_fake_ab = float((prob_fake_ab_forG <= 0.5).float().mean().cpu().item())

                # Compute component losses explicitly for reporting
                if self.use_lsgan:
                    ones_rn = torch.ones_like(logits_real_norm)
                    zeros_fn = torch.zeros_like(logits_fake_norm)
                    loss_real_norm_comp = F.mse_loss(logits_real_norm, ones_rn).detach().cpu().item()
                    loss_fake_norm_comp = F.mse_loss(logits_fake_norm, zeros_fn).detach().cpu().item()

                    ones_ra = torch.ones_like(logits_real_ab)
                    zeros_fa = torch.zeros_like(logits_fake_ab)
                    loss_real_ab_comp = F.mse_loss(logits_real_ab, ones_ra).detach().cpu().item()
                    loss_fake_ab_comp = F.mse_loss(logits_fake_ab, zeros_fa).detach().cpu().item()
                else:
                    ones_rn = torch.ones_like(logits_real_norm)
                    zeros_fn = torch.zeros_like(logits_fake_norm)
                    loss_real_norm_comp = F.binary_cross_entropy_with_logits(logits_real_norm, ones_rn).detach().cpu().item()
                    loss_fake_norm_comp = F.binary_cross_entropy_with_logits(logits_fake_norm, zeros_fn).detach().cpu().item()

                    ones_ra = torch.ones_like(logits_real_ab)
                    zeros_fa = torch.zeros_like(logits_fake_ab)
                    loss_real_ab_comp = F.binary_cross_entropy_with_logits(logits_real_ab, ones_ra).detach().cpu().item()
                    loss_fake_ab_comp = F.binary_cross_entropy_with_logits(logits_fake_ab, zeros_fa).detach().cpu().item()

                report = {
                    # raw and used (divided by 2) D losses:
                    #"loss_D_norm_raw": float(loss_D_norm.detach().cpu().item()),
                    "loss_D_norm_used": float(loss_D_norm_used.detach().cpu().item()),
                    #"loss_D_ab_raw": float(loss_D_ab.detach().cpu().item()),
                    "loss_D_ab_used": float(loss_D_ab_used.detach().cpu().item()),
                    # component losses:
                    #"loss_D_norm_real": loss_real_norm_comp,
                    #"loss_D_norm_fake": loss_fake_norm_comp,
                    #"loss_D_ab_real": loss_real_ab_comp,
                    #"loss_D_ab_fake": loss_fake_ab_comp,
                    # generator losses
                    "loss_G_gan": float(L_gan.detach().cpu().item()),
                    "loss_cyc": float(L_cyc_raw.detach().cpu().item()),
                    "loss_id": float(L_id.detach().cpu().item()) if isinstance(L_id, torch.Tensor) else float(L_id),
                    # logits & acc (both D-perspective and G-perspective)
                    "mean_logit_real_norm": mean_logit_real_norm,
                    "mean_logit_fake_norm_forD": mean_logit_fake_norm_forD,
                    "mean_logit_fake_norm_forG": mean_logit_fake_norm_forG,
                    "mean_logit_real_ab": mean_logit_real_ab,
                    "mean_logit_fake_ab_forD": mean_logit_fake_ab_forD,
                    "mean_logit_fake_ab_forG": mean_logit_fake_ab_forG,
                    "acc_real_norm": acc_real_norm,
                    "acc_fake_norm": acc_fake_norm,
                    "acc_real_ab": acc_real_ab,
                    "acc_fake_ab": acc_fake_ab,
                }

                # accumulate running metrics for epoch-averaging
                for k, v in report.items():
                    running_metrics[k] = running_metrics.get(k, 0.0) + v

                avg_metrics = {k: v / (b + 1) for k, v in running_metrics.items()}

                # Logging to tqdm with compact view
                if b % print_every == 0:
                    short_report = {
                        "D_norm_used": f"{avg_metrics['loss_D_norm_used']:.4f}",
                        "D_ab_used": f"{avg_metrics['loss_D_ab_used']:.4f}",
                        "G_gan": f"{avg_metrics['loss_G_gan']:.4f}",
                        "cyc": f"{avg_metrics['loss_cyc']:.4f}",
                        "G_grad": f"{g_grad_norm:.4f}",
                        "D1_grad": f"{d1_grad_norm:.4f}",
                        "D2_grad": f"{d2_grad_norm:.4f}"
                    }
                    loop.set_postfix(short_report)

            # end of epoch: persist per-batch averaged record so far (safe to crash)
            avg_metrics['timestamp'] = datetime.utcnow().isoformat()
            avg_metrics['epoch'] = int(epoch)
            self.record.append(avg_metrics)

            try:
                record_df = pd.DataFrame(self.record)
                record_df.to_csv("train_record.csv", index=False)
            except Exception as e:
                print("Warning: failed to write train_record.csv:", e)

            # Step schedulers (if enabled)
            if self.scheduler_enabled and self._schedulers:
                for s in self._schedulers.values():
                    s.step()

            # Early stopping check (monitor a chosen metric from avg_metrics)
            monitor_key = self.early_stopping_monitor
            if monitor_key in avg_metrics:
                current = float(avg_metrics[monitor_key])
                should_stop, improved = self.early_stopping.step(current, epoch=epoch, trainer_obj=self)
                if self.early_stopping.verbose:
                    print(f"[Epoch {epoch}] Monitor {monitor_key} = {current:.6f} | improved={improved} | bad_epochs={self.early_stopping.num_bad_epochs}/{self.early_stopping.patience}")
                if should_stop:
                    print(f"[EarlyStopping] stopping training at epoch {epoch} (no improvement for {self.early_stopping.patience} epochs)")
                    break
            else:
                # metric not present (unlikely) -> continue
                if self.early_stopping.verbose:
                    print(f"[EarlyStopping] monitor key '{monitor_key}' not in epoch metrics; skipping early-stopping evaluation.")

        print("Training finished.")
