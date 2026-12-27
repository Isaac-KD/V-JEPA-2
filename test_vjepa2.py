"""Does our V-JEPA 2 (vjepa2.py) give the same vectors as the public code (transformers)? With the published weights,
then with ours in the predictor.

python test_vjepa2.py      three films, no graphics card needed, about two minutes

The public predictor uses the "guess here" token number 1 by default, which is zero in the published weights. We give it
the number 0, which was learned."""

import os
import pickle
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import VJEPA2Model

from render import unpack
from scenes import FUTURE, HERE, SEEN
from vjepa2 import Imaginer, to_input


def example_films():
    return np.stack([unpack(e["images"])[:SEEN] for e in pickle.load(open(f"{HERE}/examples/films.pkl", "rb"))])


@torch.no_grad()
def main():
    os.environ["DEVICE"] = "cpu"
    films, ours = example_films(), Imaginer()
    folder = snapshot_download("facebook/vjepa2-vitl-fpc64-256", allow_patterns=["config.json", "model.safetensors"])
    public = VJEPA2Model.from_pretrained(folder, attn_implementation="sdpa").eval()
    past = torch.arange(SEEN // 2 * 256)[None].repeat(len(films), 1)
    future = torch.arange(SEEN // 2 * 256, (SEEN + FUTURE) // 2 * 256)[None].repeat(len(films), 1)
    good = True

    def compare(name, a, b):
        nonlocal good
        gap = float((a - b).abs().max())
        good &= gap < 1e-3
        print(f"{name:42s} largest difference {gap:.1e}, mean size of the numbers {float(b.abs().mean()):.2f}")

    video = to_input(torch.as_tensor(films)).transpose(1, 2)
    a, b = ours.encode(films), public.encoder(pixel_values_videos=video).last_hidden_state
    compare("encoder", a.flatten(1, 2), b)
    for name in ("published", "ball_hits"):
        weights = f"{HERE}/weights/{name}.pt"
        if name != "published":
            if not os.path.exists(weights):
                print(f"{weights} is not here: not tested")
                continue
            ours.use(weights)
            public.predictor.load_state_dict(torch.load(weights, map_location="cpu"))
        token = public.predictor.embeddings.mask_tokens.data
        token[1] = token[0]
        imagined = public.predictor(
            encoder_hidden_states=b, context_mask=[past], target_mask=[future]
        ).last_hidden_state
        compare(f"predictor, {name}", ours.imagine(a).flatten(1, 2), imagined)
    print("The same vectors." if good else "NOT the same vectors.")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
