#!/usr/bin/env python3
"""Converts a llama.cpp LoRA of a Qwen4 target's residual writers into the
residual LoRA Splash runs (--residual-lora, model/ResidualLoraFiles.hpp).

An abliteration LoRA, as SC117/Qwen4-35B-A3B-abliterated-UD-GGUF's
Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf is, edits the matrices that
write into the residual: each layer's mixer output (``attn_output`` or
``ssm_out``) and its FFN's down projections (``ffn_down_shexp`` and every
routed expert's ``ffn_down_exps``). Each update B A of a writer W is
Q K Q^T W, where the columns of Q span the directions the layer's writers of
one site (its mixer, or its FFN) share and K is the site's own r x r matrix:
the update moves the writer's output y by Q K Q^T y. The MoE's routing
weights and the shared expert's gate scale outputs alone, so the whole FFN
output moves by the same Q K Q^T of it. Splash adds that to the block output
of the site, so the 3-D expert pairs need no update of their own:

    branch += up (down branch),  down = Q^T [r][hidden],  up = Q K [hidden][r]

Q comes from the adapter's B alone. K needs the base weights: A = C Q^T W,
so this reads the target's GGUF and regresses Q^T W on the adapter's update
of each writer (the quantized weights' rounding then sits on the regressed
side, so K is not shrunk by it). It refuses an adapter of other tensors, of
B outside one span per site, or whose writers' updates the site's K does not
fit (``--tolerance``, the mean relative error).

    python dev/tools/residual_lora.py ADAPTER.gguf OUT_DIR BASE.gguf [BASE-00002.gguf ...]

needs gguf and numpy (uv run --with gguf --with numpy python ...). OUT_DIR
receives residual_lora.safetensors: F32 ``blk.L.mixer.down``, ``blk.L.mixer.up``,
``blk.L.ffn.down`` and ``blk.L.ffn.up`` of each layer L the adapter edits, the
update scaled by the adapter's alpha / rank and by ``--scale``.
"""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

MIXER = ("attn_output", "ssm_out")
FFN = ("ffn_down_shexp", "ffn_down_exps")
PAIR = re.compile(r"^blk\.(\d+)\.(\w+)\.weight\.lora_([ab])$")


def matrix(tensor) -> np.ndarray:
    """A tensor's values in numpy order: [experts][rows][columns]."""
    values = dequantize(tensor.data, tensor.tensor_type).astype(np.float64)
    return values.reshape(tuple(reversed([int(n) for n in tensor.shape])))


def field(reader: GGUFReader, key: str):
    entry = reader.fields.get(key)
    return None if entry is None else entry.contents()


def adapter_pairs(reader: GGUFReader) -> dict[tuple[int, str], dict[str, np.ndarray]]:
    if (
        field(reader, "general.type") != "adapter"
        or field(reader, "adapter.type") != "lora"
    ):
        raise SystemExit("not a llama.cpp LoRA adapter")
    if field(reader, "general.architecture") != "qwen4exp":
        raise SystemExit("not an adapter of a qwen4exp target")
    pairs: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for tensor in reader.tensors:
        match = PAIR.match(tensor.name)
        if not match or match[2] not in MIXER + FFN:
            raise SystemExit(f"the adapter edits {tensor.name}, not a residual writer")
        pairs.setdefault((int(match[1]), match[2]), {})[match[3]] = matrix(tensor)
    for key, pair in pairs.items():
        if set(pair) != {"a", "b"}:
            raise SystemExit(f"blk.{key[0]}.{key[1]} holds one half of a pair")
    return pairs


def writers(pair: dict[str, np.ndarray]):
    """A pair's (A [r][in], B [hidden][r]) per writer: one, or an expert's each."""
    a, b = pair["a"], pair["b"]
    if a.ndim == 2:
        yield 0, a, b
        return
    for expert in range(a.shape[0]):
        yield expert, a[expert], b[expert]


def site(
    layer: int, names: list[str], pairs, base, scale: float, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """The site's down (Q^T) and up (Q K), from its writers' pairs and weights."""
    bs = [b for name in names for _, _, b in writers(pairs[(layer, name)])]
    rank = bs[0].shape[1]
    u, sigma, _ = np.linalg.svd(np.concatenate(bs, axis=1), full_matrices=False)
    q = u[:, :rank]
    if sigma[rank:].size and sigma[rank] > 1e-2 * sigma[0]:
        raise SystemExit(
            f"blk.{layer}: the {'/'.join(names)} updates span more than {rank} directions"
        )
    pd = np.zeros((rank, rank))
    dd = np.zeros((rank, rank))
    terms = []
    for name in names:
        weights = matrix(base[f"blk.{layer}.{name}.weight"])
        if weights.ndim == 2:
            weights = weights[None]
        for expert, a, b in writers(pairs[(layer, name)]):
            d = q.T @ b @ a * scale
            p = q.T @ weights[expert]
            pd += p @ d.T
            dd += d @ d.T
            terms.append((d, p))
    k = np.linalg.inv(pd @ np.linalg.inv(dd))
    errors = [np.linalg.norm(d - k @ p) / np.linalg.norm(d) for d, p in terms]
    print(
        f"blk.{layer} {'/'.join(names)}: {len(terms)} writers, K {np.round(k, 3).tolist()}, "
        f"fit error mean {np.mean(errors):.4f} max {np.max(errors):.4f}"
    )
    if np.mean(errors) > tolerance:
        raise SystemExit(
            f"blk.{layer}: the writers' updates are not one Q K Q^T of their outputs"
        )
    return q.T, q @ k


def write_safetensors(
    path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]
) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    blobs = []
    for name, values in tensors.items():
        blob = np.ascontiguousarray(values, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(values.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for blob in blobs:
            out.write(blob)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("adapter", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("base", type=Path, nargs="+", help="the target's GGUF files")
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="the update's strength, as llama.cpp's --lora-scaled",
    )
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    reader = GGUFReader(args.adapter)
    pairs = adapter_pairs(reader)
    alpha = field(reader, "adapter.lora.alpha")
    base = {
        tensor.name: tensor for path in args.base for tensor in GGUFReader(path).tensors
    }
    tensors: dict[str, np.ndarray] = {}
    for layer in sorted({layer for layer, _ in pairs}):
        for name, group in (("mixer", MIXER), ("ffn", FFN)):
            present = [each for each in group if (layer, each) in pairs]
            if not present:
                continue
            if name == "ffn" and present != list(FFN):
                raise SystemExit(
                    f"blk.{layer}: the adapter edits {present} of the FFN, not all its writers"
                )
            rank = pairs[(layer, present[0])]["a"].shape[-2]
            scale = (alpha / rank if alpha else 1.0) * args.scale
            down, up = site(layer, present, pairs, base, scale, args.tolerance)
            tensors[f"blk.{layer}.{name}.down"] = down
            tensors[f"blk.{layer}.{name}.up"] = up
    args.out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    write_safetensors(
        args.out / "residual_lora.safetensors",
        tensors,
        {
            "adapter": args.adapter.name,
            "adapter_sha256": digest,
            "scale": str(args.scale),
        },
    )
    print(f"wrote {len(tensors)} tensors to {args.out / 'residual_lora.safetensors'}")


if __name__ == "__main__":
    main()
