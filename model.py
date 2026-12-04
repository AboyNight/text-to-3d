"""Conditional VAE: text prompt -> multi-part 32x32x32 voxel grids
(one occupancy channel per named part). The prompt is turned into a learned
class embedding (class word inferred from the prompt) plus word embeddings
for size/neutral words."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import dataset

COND = 64
LATENT = 16
N_PARTS = len(dataset.PARTS)
N_CLASSES = len(dataset.CLASSES)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, dim=COND):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, dim)
        self.class_emb = nn.Embedding(N_CLASSES, dim)
        self.word_proj = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, mask, class_ids):
        idx = torch.arange(self.word_emb.num_embeddings, device=mask.device)
        w = mask.float() @ self.word_emb(idx)
        n = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        words = self.word_proj(w / n)
        known_cls = (class_ids >= 0).float().unsqueeze(1)
        cls = self.class_emb(class_ids.clamp(min=0)) * known_cls
        return words + cls


class VAE(nn.Module):
    def __init__(self, vocab_size, latent=LATENT, cond=COND, n_parts=N_PARTS):
        super().__init__()
        self.text = TextEncoder(vocab_size, cond)
        self.latent = latent
        self.n_parts = n_parts
        ch = [16, 32, 48]
        self.enc = nn.Sequential(
            nn.Conv3d(n_parts, ch[0], 4, 2, 1), nn.ReLU(),
            nn.Conv3d(ch[0], ch[1], 4, 2, 1), nn.ReLU(),
            nn.Conv3d(ch[1], ch[2], 4, 2, 1), nn.ReLU(),
        )
        flat = ch[2] * 4 * 4 * 4
        self.mu = nn.Linear(flat + cond, latent)
        self.logvar = nn.Linear(flat + cond, latent)
        self.dec_fc = nn.Linear(latent + cond, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose3d(ch[2], ch[1], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose3d(ch[1], ch[0], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose3d(ch[0], ch[0] // 2, 4, 2, 1), nn.ReLU(),
            nn.Conv3d(ch[0] // 2, n_parts, 3, 1, 1),
        )

    def forward(self, vox, mask, class_ids):
        cond = self.text(mask, class_ids)
        h = self.enc(vox).flatten(1)
        h = torch.cat([h, cond], dim=1)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-2.0, 4.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode_z(z, cond), mu, logvar

    def decode_z(self, z, cond):
        h = self.dec_fc(torch.cat([z, cond], dim=1))
        h = h.view(-1, 48, 4, 4, 4)
        return self.dec(h)

    @torch.no_grad()
    def generate(self, prompt, scale=0.4, device="cpu"):
        mask = torch.zeros(1, len(dataset.VOCAB), device=device)
        for t in prompt.lower().split():
            if t in dataset.VOCAB:
                mask[0, dataset.VOCAB.index(t)] = 1.0
        cls = dataset.infer_class(prompt)
        class_ids = torch.tensor([dataset.CLASSES.index(cls) if cls else -1],
                                 device=device)
        cond = self.text(mask, class_ids)
        z = torch.randn(1, self.latent, device=device) * scale
        return torch.sigmoid(self.decode_z(z, cond))[0]


def loss_fn(recon, target, mu, logvar, pos_weight, beta=0.05, neg_weight=1.0):
    w = 1.0 + (neg_weight - 1.0) * (1.0 - target)
    bce = F.binary_cross_entropy_with_logits(
        recon, target, weight=w, pos_weight=pos_weight)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return bce + beta * kld, bce.item(), kld.item()
