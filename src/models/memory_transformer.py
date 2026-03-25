# src/models/memory_transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def prototype_orthogonal_loss(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    p: (B, K, D) or (1, K, D)
    Encourage prototypes to be decorrelated / diverse.
    """
    if p.dim() != 3:
        raise ValueError(f"Expected p with shape (B,K,D), got {p.shape}")
    B, K, D = p.shape

    p_norm = p / (p.norm(dim=-1, keepdim=True) + eps)       # (B,K,D)
    gram = torch.matmul(p_norm, p_norm.transpose(1, 2))     # (B,K,K)

    I = torch.eye(K, device=p.device, dtype=p.dtype).unsqueeze(0)
    return (gram - I).pow(2).mean()


def _act(name: str):
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ["silu", "swish"]:
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unknown activation: {name}")


class PrototypeMemoryTransformer(nn.Module):
    """
    Two-step Cross-Attn Memory module (no mask handling by default):
      Step1 (Read):  P <- X   (prototypes query region tokens)
      Step2 (Write): X <- P   (region tokens query prototypes)
      Then residual back to X with a learnable gate, and final LayerNorm.

    Notes:
      - Output only uses x (same as your original module).
      - We still do P<-X because it makes P sample-dependent "slots".
    """

    def __init__(
        self,
        embed_dim: int,
        num_prototypes: int = 256,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,        # used for attn dropout + ffn dropout
        activation: str = "gelu",
        norm_first: bool = True,     # pre-LN if True
        gate_init: float = -3.0,
    ):
        super().__init__()
        assert num_prototypes > 0
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_prototypes = num_prototypes
        self.depth = depth
        self.norm_first = norm_first

        # learnable prototypes (global parameters)
        self.prototypes = nn.Parameter(torch.randn(1, num_prototypes, embed_dim) * 0.02)

        hidden = int(embed_dim * mlp_ratio)
        act = _act(activation)

        # Repeat "blocks" depth times:
        #   P <- X (cross-attn) + FFN on P
        #   X <- P (cross-attn) + FFN on X
        self.p_norm1 = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.p_attn  = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(depth)
        ])
        self.p_norm2 = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.p_ffn   = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, hidden),
                act,
                nn.Dropout(dropout),
                nn.Linear(hidden, embed_dim),
                nn.Dropout(dropout),
            )
            for _ in range(depth)
        ])

        self.x_norm1 = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.x_attn  = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(depth)
        ])
        self.x_norm2 = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.x_ffn   = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, hidden),
                act,
                nn.Dropout(dropout),
                nn.Linear(hidden, embed_dim),
                nn.Dropout(dropout),
            )
            for _ in range(depth)
        ])

        # Same gating idea as your original code: start near identity
        self.resid_gate = nn.Parameter(torch.ones(1, 1, 1) * gate_init)
        self.out_norm = nn.LayerNorm(embed_dim)

    @torch.no_grad()
    def current_gate_value(self) -> float:
        return float(torch.sigmoid(self.resid_gate).mean().item())
        
    def forward(self, x: torch.Tensor, x_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        x: (B, N, D)
        x_key_padding_mask: (B, N) bool, True = ignore (masked/padded tokens)
        return: (B, N, D)
        """
        B, N, D = x.shape
        assert D == self.embed_dim

        p = self.prototypes.expand(B, -1, -1)
        x_orig = x

        for i in range(self.depth):
            if self.norm_first:
                # Step1: P <- X  (Read)   **mask is used here**
                p_in = self.p_norm1[i](p)
                p_msg, _ = self.p_attn[i](
                    query=p_in,
                    key=x,
                    value=x,
                    key_padding_mask=x_key_padding_mask,  
                    need_weights=False,
                )
                p = p + p_msg
                p = p + self.p_ffn[i](self.p_norm2[i](p))

                # Step2: X <- P  (Write)  (no mask needed)
                x_in = self.x_norm1[i](x)
                x_msg, _ = self.x_attn[i](
                    query=x_in,
                    key=p,
                    value=p,
                    need_weights=False,
                )
                x = x + x_msg
                x = x + self.x_ffn[i](self.x_norm2[i](x))
            else:
                # Post-LN variant
                p_msg, _ = self.p_attn[i](
                    p, x, x,
                    key_padding_mask=x_key_padding_mask,  # ✅ ADD
                    need_weights=False
                )
                p = self.p_norm1[i](p + p_msg)
                p = self.p_norm2[i](p + self.p_ffn[i](p))

                x_msg, _ = self.x_attn[i](x, p, p, need_weights=False)
                x = self.x_norm1[i](x + x_msg)
                x = self.x_norm2[i](x + self.x_ffn[i](x))

        gate = torch.sigmoid(self.resid_gate)
        x_out = x_orig + gate * (x - x_orig)

        if x_key_padding_mask is not None:
            keep = (~x_key_padding_mask).unsqueeze(-1)   # True for visible tokens
            x_out = torch.where(keep, x_out, x_orig)

        return self.out_norm(x_out)