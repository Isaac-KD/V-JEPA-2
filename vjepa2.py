"""V-JEPA 2 (Assran et al., 2025), rewritten for this project. It loads the weights published by Meta.

The encoder watches a film and gives one vector per patch (2 images x 16 x 16 pixels). The predictor receives the
vectors of the past and imagines the vectors of the future.
Two differences with the public code (transformers):
1. the film is cut BEFORE the encoder, so no vector of the past has seen the future;
2. the learned "guess here" token must be given: the public code uses token number 1 by default, which is zero in the
published weights.
test_vjepa2.py checks that both codes give the same vectors.
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
SIDE = 16  # patches per side of an image


def patch_places(slices, h=SIDE, w=SIDE, device="cpu"):
    """Place of each patch, in the order of the encoder: (slice of two images, row, column)."""
    axes = [torch.as_tensor(list(slices), dtype=torch.float32, device=device)] + [
        torch.arange(n, dtype=torch.float32, device=device) for n in (h, w)
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def rotation(places, head_dim):
    """The position embedding of V-JEPA 2: cosines and sines, one third of the head per axis.
    It is not a true rotation: the two numbers of a pair get two different angles. We keep it, because the published
    weights were trained with it."""
    d = 2 * ((head_dim // 3) // 2)
    frequency = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float32, device=places.device) / (d / 2.0))
    cos = torch.ones(len(places), head_dim, device=places.device)
    sin = torch.zeros_like(cos)
    for axis in range(3):
        angle = (places[:, axis, None] * frequency).repeat(1, 2)
        cos[:, axis * d : (axis + 1) * d], sin[:, axis * d : (axis + 1) * d] = angle.cos(), angle.sin()
    return cos, sin


def rotate(x, cos, sin):
    y = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
    return x * cos + y * sin


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.proj = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, cos, sin):
        B, N, D = x.shape
        q, k, v = (
            m(x).view(B, N, self.heads, D // self.heads).transpose(1, 2) for m in (self.query, self.key, self.value)
        )
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        x = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, ratio):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attention, self.mlp = Attention(dim, heads), MLP(dim, int(dim * ratio))

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.head_dim = c["hidden_size"] // c["num_attention_heads"]
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = nn.Module()
        patch = (c["tubelet_size"], c["patch_size"], c["patch_size"])
        self.embeddings.patch_embeddings.proj = nn.Conv3d(3, c["hidden_size"], patch, patch)
        self.layer = nn.ModuleList(
            Block(c["hidden_size"], c["num_attention_heads"], c["mlp_ratio"]) for _ in range(c["num_hidden_layers"])
        )
        self.layernorm = nn.LayerNorm(c["hidden_size"], eps=1e-6)

    def forward(self, video):
        """(B, 3, T, H, W) -> (B, patches, D)."""
        x = self.embeddings.patch_embeddings.proj(video)
        T, h, w = x.shape[2:]
        x, (cos, sin) = x.flatten(2).transpose(1, 2), rotation(patch_places(range(T), h, w, x.device), self.head_dim)
        for block in self.layer:
            x = block(x, cos, sin)
        return self.layernorm(x)


class Predictor(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.head_dim = c["pred_hidden_size"] // c["pred_num_attention_heads"]
        self.embeddings = nn.Module()
        self.embeddings.predictor_embeddings = nn.Linear(c["hidden_size"], c["pred_hidden_size"])
        self.embeddings.mask_tokens = nn.Parameter(torch.zeros(c["pred_num_mask_tokens"], 1, 1, c["pred_hidden_size"]))
        self.layer = nn.ModuleList(
            Block(c["pred_hidden_size"], c["pred_num_attention_heads"], c["pred_mlp_ratio"])
            for _ in range(c["pred_num_hidden_layers"])
        )
        self.layernorm = nn.LayerNorm(c["pred_hidden_size"], eps=1e-6)
        self.proj = nn.Linear(c["pred_hidden_size"], c["hidden_size"])

    def forward(self, past, past_places, future_places, token):
        """past: vectors of the encoder (B, N, D). Gives the imagined vectors at the places of the future."""
        x = self.embeddings.predictor_embeddings(past)
        guess_here = token.to(x)[None, None].expand(len(x), len(future_places), -1)
        cos, sin = rotation(torch.cat([past_places, future_places]), self.head_dim)
        x = torch.cat([x, guess_here], 1)
        for block in self.layer:
            x = block(x, cos, sin)
        return self.proj(self.layernorm(x[:, past.shape[1] :]))


class VJEPA2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config, self.encoder, self.predictor = config, Encoder(config), Predictor(config)

    @classmethod
    def published(cls, name="facebook/vjepa2-vitl-fpc64-256"):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        folder = snapshot_download(name, allow_patterns=["config.json", "model.safetensors"])
        config = dict(
            tubelet_size=2, patch_size=16, mlp_ratio=4.0, pred_mlp_ratio=4.0, pred_num_mask_tokens=10
        ) | json.load(open(os.path.join(folder, "config.json")))
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=True, assign=True)
        return model.eval().requires_grad_(False)


def normalise(x):
    """The scaling of the targets in the training of V-JEPA 2: mean 0 and standard deviation 1 inside each vector."""
    return F.layer_norm(x.float(), (x.shape[-1],))


def to_input(images):
    """Images (B, T, H, W, 3) from 0 to 255 -> (B, 3, T, H, W), scaled as in V-JEPA 2."""
    x = images.float().permute(0, 4, 1, 2, 3) / 255
    return (x - MEAN.to(x)) / STD.to(x)


class Imaginer:
    """V-JEPA 2 on this machine, with one of our predictors instead of the published one if we ask for it. It takes the
    graphics card if there is one; DEVICE=cpu in front of a command forbids it."""

    def __init__(self):
        self.device = torch.device(os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = VJEPA2.published().to(self.device)
        self.as_published = {k: v.clone() for k, v in self.model.predictor.state_dict().items()}

    def half_precision(self):
        return torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda")

    def use(self, weights=None):
        """weights: a file written by train_predictor.py; None: the predictor published by Meta."""
        self.model.predictor.load_state_dict(
            torch.load(weights, map_location=self.device) if weights else self.as_published
        )

    @torch.no_grad()
    def encode(self, images):
        """(B, T, 256, 256, 3) from 0 to 255 -> (B, T / 2, 256 patches, 1024)."""
        x = torch.as_tensor(np.ascontiguousarray(images)).to(self.device)
        with self.half_precision():
            z = self.model.encoder(to_input(x))
        return z.float().reshape(len(x), x.shape[1] // 2, SIDE * SIDE, -1)

    def encode_future(self, films, whole=False):
        """The true vectors of the next second: the future encoded on its own, or, as Meta does, the future half of the
        whole film."""
        half = films.shape[1] // 2
        return self.encode(films)[:, half // 2 :] if whole else self.encode(films[:, half:])

    def imagine(self, past, slices=4):
        """The next slices (two images each), all at once: (B, slices, 256, 1024)."""
        B, seen = past.shape[:2]
        places = lambda a, b: patch_places(range(a, b), device=self.device)
        with self.half_precision():
            y = self.model.predictor(
                past.flatten(1, 2),
                places(0, seen),
                places(seen, seen + slices),
                self.model.predictor.embeddings.mask_tokens[0, 0, 0],
            )
        return y.float().reshape(B, slices, SIDE * SIDE, -1)
