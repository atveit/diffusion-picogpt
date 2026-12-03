"""Parity & smoke tests: PyTorch DiffusionGPT vs pure-NumPy diffusion-picogpt."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
NANOGPT_ROOT = REPO_ROOT.parent / "diffusion-nanogpt"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(NANOGPT_ROOT))

from diffusion_nanogpt.model import DiffusionConfig, DiffusionGPT, EVAL_EPS
from diffusion_picogpt import (
    diffusion_gpt_forward,
    generate_block,
    generate_mdlm,
    load_weights,
)
from encoder import MASK_ID, bytes_to_unicode, get_encoder, load_bpe_encoder
from export_weights import export_checkpoint, export_state_dict


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def build_randomized_model(cfg: DiffusionConfig, seed: int = 123) -> DiffusionGPT:
    """Create a DiffusionGPT with realistic non-zero weights (including proj/lm_head)."""
    torch.manual_seed(seed)
    model = DiffusionGPT(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".gains"):
                p.normal_(mean=1.0, std=0.1)
            elif name == "skip_weights":
                p.normal_(mean=0.9, std=0.15)
            elif name.endswith(".ve_lamb"):
                p.uniform_(0.25, 0.75)
            elif name.endswith(".bias"):
                p.normal_(mean=0.0, std=0.05)
            elif name in ("embed.weight",) or name.startswith("value_embeds."):
                p.normal_(mean=0.0, std=0.4)
            else:
                p.normal_(mean=0.0, std=(0.5 / max(p.shape[-1], 1)) ** 0.5)
    return model


def test_quant_parity(tmpdir: Path) -> None:
    print("=== 1. PyTorch vs Pure-NumPy Parity (fp32 / fp16 / int8 / int4) ===")
    # Use head_dim=128 (exercises attn_scale=0.12), 6 layers (exercises all 3 VEs + 3 U-Net skips).
    cfg = DiffusionConfig(
        vocab_size=512,
        real_vocab_size=500,
        mask_id=500,
        num_layers=6,
        model_dim=256,
        num_heads=2,
        head_dim=128,
        logit_softcap=15.0,
        use_unet_skips=True,
        use_value_embeds=True,
        use_time_cond=False,
    )
    model = build_randomized_model(cfg, seed=7)

    # Save a checkpoint with `_orig_mod.` prefix to test checkpoint loading & stripping end-to-end.
    ckpt_path = tmpdir / "tiny_ckpt.pt"
    prefixed_sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    torch.save({"config": asdict(cfg), "model": prefixed_sd, "track": "block", "val_nelbo": 3.14}, ckpt_path)

    rng = np.random.default_rng(99)
    seq_len, block_size = 32, 8
    x_noisy_np = rng.integers(0, cfg.real_vocab_size, size=(seq_len,), dtype=np.int64)
    x_noisy_np[::4] = cfg.mask_id
    x_clean_np = rng.integers(0, cfg.real_vocab_size, size=(seq_len,), dtype=np.int64)

    x_noisy_pt = torch.from_numpy(x_noisy_np).unsqueeze(0)
    x_clean_pt = torch.from_numpy(x_clean_np).unsqueeze(0)
    t_mdlm = torch.tensor([0.25], dtype=torch.float32)
    t_blocks = torch.full((1, seq_len // block_size), 0.25, dtype=torch.float32)

    with torch.no_grad():
        logits_mdlm_pt = model.forward_eval_mdlm(x_noisy_pt, t=t_mdlm)[0].numpy()
        logits_block_pt = model.forward_eval_block(x_noisy_pt, x_clean_pt, t_blocks, block_size=block_size)[0].numpy()

    for quant in ("fp32", "fp16", "int8", "int4"):
        npz_path = tmpdir / f"model_{quant}.npz"
        stats = export_checkpoint(ckpt_path, npz_path, quant=quant)
        params, loaded_cfg = load_weights(npz_path)

        logits_mdlm_np = diffusion_gpt_forward(x_noisy_np, params, loaded_cfg, t=0.25)
        logits_block_np = diffusion_gpt_forward(
            x_noisy_np, params, loaded_cfg, x_clean=x_clean_np, block_size=block_size, t=t_blocks[0].numpy()
        )

        assert np.all(np.isfinite(logits_mdlm_np)), f"{quant} MDLM logits contain non-finite values"
        assert np.all(np.isfinite(logits_block_np)), f"{quant} Block logits contain non-finite values"

        diff_mdlm = float(np.max(np.abs(logits_mdlm_pt - logits_mdlm_np)))
        diff_block = float(np.max(np.abs(logits_block_pt - logits_block_np)))
        cos_mdlm = cosine_sim(logits_mdlm_pt, logits_mdlm_np)
        cos_block = cosine_sim(logits_block_pt, logits_block_np)

        print(
            f"  [{quant:4s}] size={stats['size_mb']:.3f}MB rmse={stats['rmse']:.2e} | "
            f"MDLM max_diff={diff_mdlm:.2e} cos={cos_mdlm:.6f} | "
            f"Block max_diff={diff_block:.2e} cos={cos_block:.6f}"
        )

        if quant == "fp32":
            assert diff_mdlm < 1e-4, f"fp32 MDLM max_diff too high: {diff_mdlm}"
            assert diff_block < 1e-4, f"fp32 Block max_diff too high: {diff_block}"
        elif quant == "fp16":
            assert diff_mdlm < 5e-3 and diff_block < 5e-3
            assert cos_mdlm > 0.9999 and cos_block > 0.9999
        elif quant == "int8":
            assert diff_mdlm < 5e-2, f"int8 MDLM max_diff too high: {diff_mdlm}"
            assert diff_block < 5e-2, f"int8 Block max_diff too high: {diff_block}"
            assert cos_mdlm > 0.999 and cos_block > 0.999
        elif quant == "int4":
            assert cos_mdlm > 0.98, f"int4 MDLM cos too low: {cos_mdlm}"
            assert cos_block > 0.98, f"int4 Block cos too low: {cos_block}"

    # Verify time-conditioning + non-multiple-of-64 column padding in int4.
    cfg_tc = DiffusionConfig(
        vocab_size=128, real_vocab_size=120, mask_id=120,
        num_layers=4, model_dim=48, num_heads=3, head_dim=16,
        use_unet_skips=True, use_value_embeds=True, use_time_cond=True,
    )
    model_tc = build_randomized_model(cfg_tc, seed=19)
    tc_fp32, tc_int4 = tmpdir / "tc_fp32.npz", tmpdir / "tc_int4.npz"
    export_state_dict(model_tc.state_dict(), asdict(cfg_tc), tc_fp32, quant="fp32")
    export_state_dict(model_tc.state_dict(), asdict(cfg_tc), tc_int4, quant="int4", group_size=64)

    x_tc = np.array([1, 2, 120, 4, 120, 6, 7, 120], dtype=np.int64)
    xc_tc = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    tb_tc = torch.tensor([[0.4, 0.7]], dtype=torch.float32)
    with torch.no_grad():
        pt_tc_m = model_tc.forward_eval_mdlm(torch.from_numpy(x_tc)[None], t=torch.tensor([0.375]))[0].numpy()
        pt_tc_b = model_tc.forward_eval_block(torch.from_numpy(x_tc)[None], torch.from_numpy(xc_tc)[None], tb_tc, 4)[0].numpy()

    p32, c32 = load_weights(tc_fp32)
    diff_tc_m = float(np.max(np.abs(pt_tc_m - diffusion_gpt_forward(x_tc, p32, c32, t=0.375))))
    diff_tc_b = float(np.max(np.abs(pt_tc_b - diffusion_gpt_forward(x_tc, p32, c32, x_clean=xc_tc, block_size=4, t=tb_tc[0].numpy()))))
    print(f"  [time_cond fp32] MDLM max_diff={diff_tc_m:.2e} | Block max_diff={diff_tc_b:.2e}")
    assert diff_tc_m < 1e-4 and diff_tc_b < 1e-4

    p4, c4 = load_weights(tc_int4)
    out_tc_4 = diffusion_gpt_forward(x_tc, p4, c4, t=0.375)
    assert out_tc_4.shape == pt_tc_m.shape and np.all(np.isfinite(out_tc_4))

    # Smoke tests on int4 model: mdlm, block, infill.
    print("=== 2. Generation Smoke Tests on int4 Model (mdlm / block / infill) ===")
    params4, cfg4 = load_weights(tmpdir / "model_int4.npz")
    gen_rng = np.random.default_rng(2026)

    out_mdlm = generate_mdlm(params4, cfg4, seq_len=24, steps=8, prompt_ids=[5, 10, 15], temperature=0.8, top_k=50, rng=gen_rng)
    assert len(out_mdlm) == 24 and list(out_mdlm[:3]) == [5, 10, 15]
    assert np.all((out_mdlm >= 0) & (out_mdlm < cfg4["real_vocab_size"]))

    out_block = generate_block(params4, cfg4, num_blocks=3, block_size=8, steps_per_block=4, prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], temperature=0.8, top_k=50, rng=gen_rng)
    assert len(out_block) == 24 and list(out_block[:10]) == list(range(1, 11))
    assert np.all((out_block >= 0) & (out_block < cfg4["real_vocab_size"]))

    frames = []
    out_infill = generate_mdlm(
        params4, cfg4, seq_len=16, steps=6, prompt_ids=[11, 12, 13], suffix_ids=[21, 22, 23],
        temperature=0.0, rng=gen_rng, on_step=lambda s, n, x: frames.append(int(np.sum(x == cfg4["mask_id"]))),
    )
    assert len(out_infill) == 16 and list(out_infill[:3]) == [11, 12, 13] and list(out_infill[-3:]) == [21, 22, 23]
    assert frames[-1] == 0 and frames == sorted(frames, reverse=True)
    print(f"  mdlm ok | block ok | infill mask progression: {frames}")


def _write_gpt2_bpe_files_from_tiktoken(out_dir: Path) -> None:
    """Reconstruct exact OpenAI encoder.json & vocab.bpe offline from tiktoken's gpt2 table."""
    import tiktoken

    tk = tiktoken.get_encoding("gpt2")
    ranks = tk._mergeable_ranks  # dict[bytes, int] of length 50256
    b2u = bytes_to_unicode()

    encoder_map: dict[str, int] = {}
    for raw_bytes, rank in ranks.items():
        encoder_map["".join(b2u[b] for b in raw_bytes)] = rank
    encoder_map["<|endoftext|>"] = 50256

    # Reconstruct exact merge order (ranks 256..50255) by finding the unique split whose
    # two halves both have lower rank and would be merged first.
    by_rank = [None] * len(ranks)
    for raw_bytes, rank in ranks.items():
        by_rank[rank] = raw_bytes

    bpe_lines = ["#version: 0.2"]
    for rank in range(256, len(ranks)):
        parts = [bytes([b]) for b in by_rank[rank]]
        while len(parts) > 2:
            best_i, best_r = -1, rank
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1], rank)
                if r < best_r:
                    best_r, best_i = r, i
            assert best_i >= 0
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        sa = "".join(b2u[x] for x in parts[0])
        sb = "".join(b2u[x] for x in parts[1])
        bpe_lines.append(f"{sa} {sb}")

    (out_dir / "encoder.json").write_text(json.dumps(encoder_map), encoding="utf-8")
    (out_dir / "vocab.bpe").write_text("\n".join(bpe_lines) + "\n", encoding="utf-8")


def test_encoder(tmpdir: Path) -> None:
    print("=== 3. Tokenizer Verification (tiktoken default + pure-Python BPE fallback) ===")
    fast_enc = get_encoder(prefer_tiktoken=True)
    bpe_dir = tmpdir / "gpt2_bpe"
    bpe_dir.mkdir(parents=True, exist_ok=True)
    _write_gpt2_bpe_files_from_tiktoken(bpe_dir)
    pure_enc = load_bpe_encoder(models_dir=bpe_dir)
    fallback_enc = get_encoder(models_dir=bpe_dir, prefer_tiktoken=False)

    samples = [
        "Hello, world!",
        "Diffusion-NanoGPT doesn't stop at 1,024 tokens — it's 100% pure NumPy!",
        "  leading spaces,   multiple\tspaces\nand newlines.\n\n",
        "don't, won't, I've, you're, he'll, she'd, it's",
        "snake_case_var = foo_bar(12345) + 3.14159",
        "Café naïve résumé — 日本語 🚀",
    ]
    for text in samples:
        ids_fast = fast_enc.encode(text)
        ids_pure = pure_enc.encode(text)
        ids_fb = fallback_enc.encode(text)
        assert ids_fast == ids_pure == ids_fb, f"Token mismatch on {text!r}: {ids_fast} vs {ids_pure}"
        assert fast_enc.decode(ids_fast) == text
        assert pure_enc.decode(ids_pure) == text

    # Verify MASK_ID = 50257 decodes cleanly as [MASK] in both encoders (including around UTF-8).
    masked_seq = fast_enc.encode("The quick") + [MASK_ID, MASK_ID] + fast_enc.encode(" fox 🚀") + [MASK_ID]
    dec_fast = fast_enc.decode(masked_seq)
    dec_pure = pure_enc.decode(masked_seq)
    assert dec_fast == "The quick[MASK][MASK] fox 🚀[MASK]", f"Unexpected fast decode: {dec_fast!r}"
    assert dec_pure == dec_fast, f"Pure decode mismatch: {dec_pure!r} vs {dec_fast!r}"
    print(f"  exact parity across {len(samples)} diverse strings + [MASK] decoding: {dec_pure!r}")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        test_quant_parity(tmpdir)
        test_encoder(tmpdir)
    print("\nALL PARITY & SMOKE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
