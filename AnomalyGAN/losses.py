import torch
from torch import nn
from torch.nn import functional as F


bce_logits = nn.BCEWithLogitsLoss(reduction='mean')

def adv_value_logprob(D1_real_logits, D1_fake_logits):
    """
    Compute the value of adv(...) as written in the paper (log probs).
    This returns:
    E[ log D1(real) ] + E[ log (1 - D1(fake)) ]
    NOTE: D1_*_logits are raw logits. We convert to probabilities via sigmoid.
    (This is the *value* used in the paper; discriminators maximize it, generators
    minimize its fake-term; see paper.) :contentReference[oaicite:8]{index=8}
    """
    p_real = torch.sigmoid(D1_real_logits)
    p_fake = torch.sigmoid(D1_fake_logits)
    # add eps for numerical safety when taking log
    eps = 1e-8
    term_real = torch.log(p_real + eps).mean()
    term_fake = torch.log(1.0 - p_fake + eps).mean()
    return term_real + term_fake

def adv2_value_logprob(D2_real_logits, D2_fake_logits):
    """
    Paper-form D2 value:
    E[ log D2(fake) ] + E[ log (1 - D2(real)) ]
    See Eq.(3) and related text. :contentReference[oaicite:9]{index=9}
    """
    p_real = torch.sigmoid(D2_real_logits)
    p_fake = torch.sigmoid(D2_fake_logits)
    eps = 1e-8
    term_fake = torch.log(p_fake + eps).mean()
    term_real = torch.log(1.0 - p_real + eps).mean()
    return term_fake + term_real

def discriminator_d1_loss(logits_real, logits_fake):
    """
    D1 should classify real -> 1, fake -> 0.
    Use BCEWithLogitsLoss on logits (stable).
    """
    ones = torch.ones_like(logits_real)
    zeros = torch.zeros_like(logits_fake)
    loss_real = bce_logits(logits_real, ones)
    loss_fake = bce_logits(logits_fake, zeros)
    return loss_real + loss_fake

def discriminator_d2_loss(logits_real, logits_fake):
    """
    D2 is opposite: assigns 1 to generated images and 0 to real images
    (so it encourages diversity by ranking generated images higher).
    This implements: real -> 0, fake -> 1 (BCE with flipped targets).
    """
    zeros = torch.zeros_like(logits_real)
    ones = torch.ones_like(logits_fake)
    loss_real = bce_logits(logits_real, zeros)  # push real down
    loss_fake = bce_logits(logits_fake, ones)   # push fake up
    return loss_real + loss_fake

# --- 2) Cycle consistency loss (L_cyc) --------------------------------------
# Paper: L_cyc = E ||F_norm - I_norm||_1 + E ||F_abnl - I_abnl||_1  (Eq. 6). :contentReference[oaicite:10]{index=10}
def cycle_consistency_loss(reconstructed_norm, input_norm, reconstructed_abnl, input_abnl):
    """
    All tensors are (B,C,H,W). Returns scalar L1 loss.
    """
    l1 = F.l1_loss(reconstructed_norm, input_norm, reduction="mean")
    l2 = F.l1_loss(reconstructed_abnl, input_abnl, reduction="mean")
    return l1 + l2

# --- 3) Abnormal-aware semantic loss (L_aware / L_semantic) -------------------
# Paper: compute feature maps at three layers of the AbnormalAwareNet (ReLU2/ReLU5/ReLU7),
# then compute normalized difference across each feature map (sum_i ||fea_i(MF) - fea_i(MI)||^2 / (D_i*H_i*W_i))
# and sum over i. This is a perceptual-like loss focused on cropped anomaly patches. :contentReference[oaicite:11]{index=11}

def semantic_loss(feature_extractor, fake_crop, real_crop, layer_weights=None):
    feats_fake = feature_extractor(fake_crop)
    feats_real = feature_extractor(real_crop)
    loss = torch.tensor(0., device=fake_crop.device)
    if layer_weights is None:
        layer_weights = [1.0] * len(feats_fake)
    for w, f_fake, f_real in zip(layer_weights, feats_fake, feats_real):
        loss += w * F.mse_loss(f_fake, f_real, reduction='mean')
    return loss


def abnormal_aware_loss(feature_extractor, MF_norm, MI_norm, MF_abnl, MI_abnl):
    """
    L_aware = L_semantic(MF_norm, MI_norm) + L_semantic(MF_abnl, MI_abnl)
    Here MF_* are crops from generated images (resized to 64x64) and
    MI_* are crops from real images (resized to 64x64) as described in the paper. :contentReference[oaicite:12]{index=12}
    """
    loss1 = semantic_loss(feature_extractor, MF_norm, MI_norm)
    loss2 = semantic_loss(feature_extractor, MF_abnl, MI_abnl)
    return loss1 + loss2