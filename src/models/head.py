
import torch
import torch.nn as nn

MLP_CONFIG = {
    'hidden_dim': 2048,
    'num_layers': 2,
    'use_bn': True,
    'activation': nn.ReLU,
}

class PoolerHead(nn.Module):
    """GAP => Concat => BN => Linear classifier
    params: in_dim: int, input feature dimension    
    num_classes: int, number of classes for classification
    
    Note: expected input shape: (B, in_dim)
    """
    def __init__(self, in_dim, num_classes, head_type='linear', use_bn=True, mlp_config=None, **kwargs):
        super().__init__()
        self.channel_bn = nn.BatchNorm2d(in_dim) if use_bn else nn.Identity()
        
        if head_type == "linear":
            self.out_proj = nn.Linear(in_dim, num_classes)
        elif head_type == "mlp":
            config = mlp_config if mlp_config is not None else MLP_CONFIG
            layers = []
            input_dim = in_dim
            for i in range(config['num_layers'] - 1):
                layers.append(nn.Linear(input_dim, config['hidden_dim']))
                if config['use_bn']:
                    layers.append(nn.BatchNorm1d(config['hidden_dim']))
                layers.append(config['activation']())
                input_dim = config['hidden_dim']
            layers.append(nn.Linear(input_dim, num_classes))
            self.out_proj = nn.Sequential(*layers)
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

    def forward(self, batch: torch.Tensor):
        batch = batch.unsqueeze(2).unsqueeze(3)
        out = self.channel_bn(batch)
        out = torch.flatten(out, start_dim=1)
        out = self.out_proj(out)
        return out
    
class LinearEvalModel(nn.Module):
    """Frozen backbone + trainable heads"""
    def __init__(self, backbone, freeze_backbone=True, embed_dim=768, num_classes=1000, **kwargs):
        super().__init__()
        self.backbone = backbone
        self.concat_pool4 = PoolerHead(in_dim=embed_dim * 4, num_classes=num_classes, **kwargs)
        self.last_pool = PoolerHead(in_dim=embed_dim, num_classes=num_classes, **kwargs)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self 

    def forward(self, x, **kwargs):
        with torch.no_grad():
            feats = self.backbone.get_intermediate_features(x, ["lastPOOL", "concatPOOL4"])
        last_feat = feats["lastPOOL"]
        concat_feat = feats["concatPOOL4"]
        out_pool4 = self.concat_pool4(concat_feat)
        out_last = self.last_pool(last_feat)
        return out_pool4, out_last


class LinearEvalModelWithMemory(nn.Module):
    """Frozen backbone + trainable memory + trainable heads"""
    def __init__(
        self,
        backbone,
        memory_module,
        freeze_backbone=True,
        freeze_memory=False,
        embed_dim=768,
        num_classes=1000,
        use_cls_pool=False,
        **kwargs,
    ):
        super().__init__()
        self.backbone = backbone
        self.memory_module = memory_module
        self.freeze_backbone = freeze_backbone
        self.freeze_memory = freeze_memory
        self.use_cls_pool = use_cls_pool

        self.concat_pool4 = PoolerHead(in_dim=embed_dim * 4, num_classes=num_classes, **kwargs)
        self.last_pool = PoolerHead(in_dim=embed_dim, num_classes=num_classes, **kwargs)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if freeze_memory:
            for p in self.memory_module.parameters():
                p.requires_grad = False

        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        if self.freeze_memory:
            self.memory_module.eval()
        return self

    def _pool_last_tokens(self, tokens):
        # tokens: (B, N, D)
        # 注意：当前 lastBLK 实际已经去掉了 cls token
        # 所以一般建议用 mean pooling
        if self.use_cls_pool:
            return tokens[:, 0]
        return tokens.mean(dim=1)

    def forward(self, x, **kwargs):
        # 1. 取 backbone 特征
        if self.freeze_backbone:
            with torch.no_grad():
                feats = self.backbone.get_intermediate_features(x, ["lastBLK", "concatPOOL4"])
        else:
            feats = self.backbone.get_intermediate_features(x, ["lastBLK", "concatPOOL4"])

        last_tokens = feats["lastBLK"]         # (B, N, D)
        concat_feat = feats["concatPOOL4"]     # (B, 4D)

        # 2. memory 作用在最后一层 tokens 上
        if self.freeze_memory:
            with torch.no_grad():
                last_tokens_mem = self.memory_module(last_tokens, x_key_padding_mask=None)
        else:
            last_tokens_mem = self.memory_module(last_tokens, x_key_padding_mask=None)

        # 3. token pooling -> feature
        last_feat_mem = self._pool_last_tokens(last_tokens_mem)

        # 4. 两个 head
        out_pool4 = self.concat_pool4(concat_feat)
        out_last = self.last_pool(last_feat_mem)
        return out_pool4, out_last

    def get_param_groups(self):
        head_params = list(self.concat_pool4.parameters()) + list(self.last_pool.parameters())
        memory_params = list(self.memory_module.parameters()) if self.memory_module is not None else []
        backbone_params = list(self.backbone.parameters())
        return {
            "head": head_params,
            "memory": memory_params,
            "backbone": backbone_params,
        }