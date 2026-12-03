"""GPT-2 byte-level BPE tokenizer: fast tiktoken default with pure-Python picoGPT fallback.

Based on OpenAI's classic GPT-2 BPE encoder (and Jay Mody's picoGPT), extended to
decode Diffusion-NanoGPT's `MASK_ID = 50257` cleanly as `[MASK]`.
"""

from __future__ import annotations

import json
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

try:
    import regex as _re

    _PAT = _re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
except ImportError:
    import re as _re

    _PAT = _re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:_|[^\s\w])+|\s+(?!\S)|\s+""")

MASK_ID = 50257
MASK_TOKEN = "[MASK]"
_GPT2_URL = "https://openaipublic.blob.core.windows.net/gpt-2/models/124M"


@lru_cache()
def bytes_to_unicode() -> dict[int, str]:
    """Map every byte 0..255 to a printable Unicode character (OpenAI GPT-2 convention)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    """Return all adjacent symbol pairs in a tuple of symbols."""
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class Encoder:
    """Pure-Python GPT-2 byte-level BPE tokenizer with `[MASK]` support."""

    def __init__(
        self,
        encoder: dict[str, int],
        bpe_merges: list[tuple[str, str]],
        errors: str = "replace",
        mask_id: int = MASK_ID,
    ) -> None:
        self.encoder = encoder
        self.decoder = {v: k for k, v in encoder.items()}
        self.errors = errors
        self.mask_id = mask_id
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.cache: dict[str, str] = {}

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        pairs = get_pairs(word)
        if not pairs:
            return token

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)

        merged = " ".join(word)
        self.cache[token] = merged
        return merged

    def encode(self, text: str) -> list[int]:
        bpe_tokens: list[int] = []
        for token in _PAT.findall(text):
            encoded = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_tok] for bpe_tok in self.bpe(encoded).split(" "))
        return bpe_tokens

    def decode(self, tokens) -> str:
        out: list[str] = []
        buf: list[str] = []
        for tok in tokens:
            t = int(tok)
            if t == self.mask_id:
                if buf:
                    out.append(bytearray(self.byte_decoder[c] for c in "".join(buf)).decode("utf-8", errors=self.errors))
                    buf = []
                out.append(MASK_TOKEN)
            else:
                buf.append(self.decoder[t])
        if buf:
            out.append(bytearray(self.byte_decoder[c] for c in "".join(buf)).decode("utf-8", errors=self.errors))
        return "".join(out)


class TiktokenEncoder:
    """Thin wrapper over `tiktoken`'s GPT-2 encoding with `[MASK]` decoding support."""

    def __init__(self, enc, mask_id: int = MASK_ID) -> None:
        self._enc = enc
        self.mask_id = mask_id

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text)

    def decode(self, tokens) -> str:
        out: list[str] = []
        buf: list[int] = []
        for tok in tokens:
            t = int(tok)
            if t == self.mask_id:
                if buf:
                    out.append(self._enc.decode(buf))
                    buf = []
                out.append(MASK_TOKEN)
            else:
                buf.append(t)
        if buf:
            out.append(self._enc.decode(buf))
        return "".join(out)


def load_bpe_encoder(models_dir: str | os.PathLike | None = None, mask_id: int = MASK_ID) -> Encoder:
    """Load pure-Python GPT-2 BPE from `encoder.json` + `vocab.bpe`, downloading if absent."""
    if models_dir is None:
        local = Path(__file__).resolve().parent
        if (local / "encoder.json").is_file() and (local / "vocab.bpe").is_file():
            cache_dir = local
        else:
            cache_dir = Path.home() / ".cache" / "diffusion-picogpt"
    else:
        cache_dir = Path(models_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("encoder.json", "vocab.bpe"):
        fpath = cache_dir / fname
        if not fpath.is_file():
            urllib.request.urlretrieve(f"{_GPT2_URL}/{fname}", fpath)

    with open(cache_dir / "encoder.json", "r", encoding="utf-8") as f:
        encoder = json.load(f)
    with open(cache_dir / "vocab.bpe", "r", encoding="utf-8") as f:
        bpe_lines = f.read().splitlines()
    bpe_merges = [tuple(line.split()) for line in bpe_lines[1:] if line and not line.startswith("#")]
    return Encoder(encoder=encoder, bpe_merges=bpe_merges, mask_id=mask_id)


def get_encoder(
    models_dir: str | os.PathLike | None = None,
    mask_id: int = MASK_ID,
    prefer_tiktoken: bool = True,
):
    """Return fast `tiktoken` GPT-2 encoder when installed, else pure-Python `Encoder`."""
    if prefer_tiktoken:
        try:
            import tiktoken

            return TiktokenEncoder(tiktoken.get_encoding("gpt2"), mask_id=mask_id)
        except ImportError:
            pass
    return load_bpe_encoder(models_dir=models_dir, mask_id=mask_id)
