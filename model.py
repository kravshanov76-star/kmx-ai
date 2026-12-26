import torch
import torch.nn as nn
import torch.nn.functional as F

class Diqqat(nn.Module):
    def __init__(self, olcham, boshlar, kontekst):
        super().__init__()
        self.bosh_olcham = olcham // boshlar
        self.boshlar = boshlar
        self.qkv = nn.Linear(olcham, olcham * 3)
        self.chiqish = nn.Linear(olcham, olcham)
        self.register_buffer("niqob", torch.tril(torch.ones(kontekst, kontekst)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.boshlar, self.bosh_olcham).transpose(1, 2)
        k = k.view(B, T, self.boshlar, self.bosh_olcham).transpose(1, 2)
        v = v.view(B, T, self.boshlar, self.bosh_olcham).transpose(1, 2)
        ball = q @ k.transpose(-2, -1) / (self.bosh_olcham ** 0.5)
        ball = ball.masked_fill(self.niqob[:T, :T] == 0, float("-inf"))
        ogirlik = F.softmax(ball, dim=-1)
        y = (ogirlik @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.chiqish(y)

class Blok(nn.Module):
    def __init__(self, olcham, boshlar, kontekst):
        super().__init__()
        self.norm1 = nn.LayerNorm(olcham)
        self.diqqat = Diqqat(olcham, boshlar, kontekst)
        self.norm2 = nn.LayerNorm(olcham)
        self.mlp = nn.Sequential(
            nn.Linear(olcham, olcham * 4), nn.GELU(),
            nn.Linear(olcham * 4, olcham))

    def forward(self, x):
        x = x + self.diqqat(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class KMXModel(nn.Module):
    def __init__(self, lugat, olcham=128, boshlar=4, qatlamlar=4, kontekst=128):
        super().__init__()
        self.kontekst = kontekst
        self.harf_emb = nn.Embedding(lugat, olcham)
        self.joy_emb = nn.Embedding(kontekst, olcham)
        self.bloklar = nn.Sequential(*[Blok(olcham, boshlar, kontekst) for _ in range(qatlamlar)])
        self.norm = nn.LayerNorm(olcham)
        self.bosh = nn.Linear(olcham, lugat)

    def forward(self, idx, nishon=None):
        B, T = idx.shape
        x = self.harf_emb(idx) + self.joy_emb(torch.arange(T, device=idx.device))
        x = self.norm(self.bloklar(x))
        logitlar = self.bosh(x)
        yoqotish = None
        if nishon is not None:
            yoqotish = F.cross_entropy(logitlar.view(-1, logitlar.size(-1)), nishon.view(-1))
        return logitlar, yoqotish

    @torch.no_grad()
    def yoz(self, idx, nechta, harorat=0.8):
        for _ in range(nechta):
            logitlar, _ = self(idx[:, -self.kontekst:])
            ehtimol = F.softmax(logitlar[:, -1, :] / harorat, dim=-1)
            keyingi = torch.multinomial(ehtimol, 1)
            idx = torch.cat([idx, keyingi], dim=1)
        return idx
