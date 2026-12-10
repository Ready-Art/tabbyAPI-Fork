"""Verify the vision prompt tokenization round-trip (CPU, no GPU).

Checks that the boi/eoi special tokens round-trip and that the soft-token alias
expands to the indexed id range, so the fork prefill injects image features at the
right positions. Uses the real quant tokenizer.

    ~/exl2work/venv/bin/python tests/test_vision_tokenize.py --model_dir <quant>
"""
import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
from exllamav2.generator import ExLlamaV2MMEmbedding


class _FakeModel:
    class config:
        hidden_size = 5376


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--boi", type=int, default=255999)
    ap.add_argument("--eoi", type=int, default=258882)
    args = ap.parse_args()

    cfg = ExLlamaV2Config()
    cfg.model_dir = args.model_dir
    cfg.prepare()
    tok = ExLlamaV2Tokenizer(cfg)

    pieces = tok.get_id_to_piece_list(True)
    boi_piece = pieces[args.boi]
    eoi_piece = pieces[args.eoi]
    print(f"boi id {args.boi} -> piece {boi_piece!r}")
    print(f"eoi id {args.eoi} -> piece {eoi_piece!r}")
    assert tok.single_id(boi_piece) == args.boi, "boi piece does not round-trip"
    assert tok.single_id(eoi_piece) == args.eoi, "eoi piece does not round-trip"

    N = 266
    emb = torch.zeros(N, 5376, dtype=torch.float16)
    mme = ExLlamaV2MMEmbedding(model=_FakeModel(), embeddings=emb, text_alias=None)
    alias = mme.text_alias
    prompt = f"<|turn>user\nDescribe this: {boi_piece}{alias}{eoi_piece}<turn|>\n"

    ids = tok.encode(prompt, add_bos=True, encode_special_tokens=True,
                     embeddings=[mme]).flatten().tolist()
    fi = mme.first_index
    # the indexed range must appear contiguously
    idx_pos = [i for i, t in enumerate(ids) if fi <= t < fi + N]
    assert len(idx_pos) == N, f"expected {N} indexed ids, got {len(idx_pos)}"
    assert idx_pos == list(range(idx_pos[0], idx_pos[0] + N)), "indexed ids not contiguous"
    # boi immediately before, eoi immediately after
    assert ids[idx_pos[0] - 1] == args.boi, f"boi not before soft tokens: {ids[idx_pos[0]-1]}"
    assert ids[idx_pos[-1] + 1] == args.eoi, f"eoi not after soft tokens: {ids[idx_pos[-1]+1]}"
    print(f"OK: {N} soft-token ids [{fi}..{fi+N-1}] contiguous, wrapped by boi/eoi")
    print(f"prompt len {len(ids)} tokens")


if __name__ == "__main__":
    main()