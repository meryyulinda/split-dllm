"""Wire codecs of the DASR framework for the boundary rows (edge -> cloud).

bf16 and INT8 deltas are encoded in src/remote_split.py (EdgeRunner._step). This module
adds the plain quantizers that DASR uses as its approximate tier:

  int8  per-row absmax:            q = round(x / s), s = max|x| / 127 per row (fp16)
                                   payload: r*d int8 + r fp16 scales  = r (d + 2) bytes
  int4  absmax in groups of 128:   q = round(x / s), s = max|x| / 7 per group (fp16)
                                   payload: r*d/2 bytes (two values per byte, low nibble
                                   first, stored as q + 8) + r*d/128 fp16 scales
                                   = r (d/2 + d/64) bytes

The arithmetic is that of src/split_runtime.quantize_abs (Exp19), so a split run with
these codecs reproduces the single-process Exp19 answers on the same GPU type.
"""
from __future__ import annotations

INT4_GROUP = 128


def encode_plain(rows, int4=False):
    """rows: (1, r, d) bf16 on the edge GPU -> list of numpy arrays (the payload)."""
    import torch
    xf = rows.float()
    r, d = int(xf.shape[1]), int(xf.shape[2])
    if not int4:
        scale = (xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0).half()
        q = torch.clamp(torch.round(xf / scale.float()), -127, 127).to(torch.int8)
        return [q.contiguous().cpu().numpy(), scale.reshape(-1).contiguous().cpu().numpy()]
    if d % INT4_GROUP:
        raise ValueError(f"int4 needs d divisible by {INT4_GROUP}")
    g = xf.view(1, r, d // INT4_GROUP, INT4_GROUP)
    scale = (g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0).half()
    q = torch.clamp(torch.round(g / scale.float()), -8, 7)
    u = (q + 8).to(torch.uint8).view(1, r, d)
    packed = u[..., 0::2] | (u[..., 1::2] << 4)
    return [packed.contiguous().cpu().numpy(), scale.reshape(-1).contiguous().cpu().numpy()]


def decode_plain(body, off, int4, r, d, device):
    """Payload at body[off:] -> dequantized rows (1, r, d) bf16 on `device`."""
    import torch
    if not int4:
        q = torch.frombuffer(body, dtype=torch.int8, count=r * d, offset=off).view(1, r, d)
        s = torch.frombuffer(body, dtype=torch.float16, count=r, offset=off + r * d).view(1, r, 1)
        return (q.to(device).float() * s.to(device).float()).to(torch.bfloat16)
    n = r * d // 2
    p = torch.frombuffer(body, dtype=torch.uint8, count=n, offset=off).to(device).view(1, r, d // 2)
    groups = d // INT4_GROUP
    s = torch.frombuffer(body, dtype=torch.float16, count=r * groups, offset=off + n)
    s = s.to(device).float().view(1, r, groups, 1)
    q = torch.stack([p & 0xF, p >> 4], dim=-1).view(1, r, d).float() - 8.0
    return (q.view(1, r, groups, INT4_GROUP) * s).view(1, r, d).to(torch.bfloat16)


def payload_bytes(codec, r, d):
    """Uplink payload of r rows (without the 16-byte ROWS header)."""
    if codec == "bf16":
        return r * 2 * d
    if codec in ("int8", "int8_delta"):
        return r * (d + 2)
    if codec == "int4":
        return r * (d // 2 + 2 * (d // INT4_GROUP))
    raise ValueError(codec)
