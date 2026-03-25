from src.models.vision_transformer import VisionTransformer, VisionTransformerPredictor, init_weights
from src.models.masked_vision_transformer import MaskedVisionTransformer, MaskedVisionTransformerPredictor
from src.models.head import LinearEvalModel, LinearEvalModelWithMemory
from src.models.memory_transformer import PrototypeMemoryTransformer
from src.models import vision_transformer as vit
from src.models import masked_vision_transformer as masked_vit
from src.models.projector import VICRegProjector

import torch

def init_memory_module(
    device,
    embed_dim: int,
    memory_cfg: dict = None,
):
    memory_cfg = memory_cfg or {}
    memory_module = PrototypeMemoryTransformer(
        embed_dim=embed_dim,
        num_prototypes=memory_cfg.get("num_prototypes", 256),
        depth=memory_cfg.get("depth", 2),
        num_heads=memory_cfg.get("num_heads", 8),
        mlp_ratio=memory_cfg.get("mlp_ratio", 4.0),
        dropout=memory_cfg.get("dropout", 0.0),
        gate_init=memory_cfg.get("gate_init", -3.0),
    ).to(device)
    for m in memory_module.modules():
        init_weights(m)
    return memory_module

def init_model(
    device, 
    patch_size: int = 16,
    use_projector: bool = False,
    model_name: str = 'vit_base',
    crop_size: int = 224,
    pred_depth: int = 6,
    emb_dim: int = 768,
    pred_emb_dim: int = 384,
    include_mask_token: bool = True,
    learned_pos_emb: bool = False,
    apply_stop: bool = False,
    drop_path_rate: float = 0.0,
    stop_var: float = 0.0,
    use_class_token: bool = False,
    use_masked_vit: bool = False,
    **kwargs,
):
    if "use_stop" in kwargs:
        # Backward-compatible alias used by existing configs.
        apply_stop = kwargs.pop("use_stop")

    vit_model = vit if not use_masked_vit else masked_vit
    
    encoder = vit_model.__dict__[model_name](
        img_size=[crop_size],
        patch_size=patch_size,
        use_projector=use_projector,
        drop_path_rate=drop_path_rate,
        use_class_token=use_class_token,
    ).to(device)
    
    predictor = vit_model.__dict__['vit_predictor'](
        num_patches=encoder.patch_embed.num_patches,
        emb_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=encoder.num_heads,
        include_mask_token=include_mask_token,
        learned_pos_emb=learned_pos_emb,
        apply_stop=apply_stop,
        stop_var=stop_var,
    ).to(device)
    
    for m in encoder.modules():
        init_weights(m)
    
    for m in predictor.modules():
        init_weights(m)
        
    return encoder, predictor

def init_target_encoder(
    device, 
    patch_size: int = 16,
    model_name: str = 'vit_base',
    crop_size: int = 224,
    use_masked_vit: bool = False,
    use_class_token: bool = False,
    use_memory: bool = False,
    memory_cfg: dict = None,
    **kwargs,
):
    vit_model = vit if not use_masked_vit else masked_vit
    target_encoder = vit_model.__dict__[model_name](
        img_size=[crop_size],
        patch_size=patch_size,
        use_projector=False,
        drop_path_rate=0.0,
        use_class_token=use_class_token,
    ).to(device)

    for m in target_encoder.modules():
        init_weights(m)

    memory_module = None
    if use_memory:
        memory_module = init_memory_module(
            device=device,
            embed_dim=target_encoder.embed_dim,
            memory_cfg=memory_cfg,
        )

    return target_encoder, memory_module

def init_probing_model(
    backbone: torch.nn.Module,
    freeze_backbone: bool = True,
    embed_dim: int = 768,
    num_classes: int = 1000,
    head_type: str = 'linear',
    use_bn: bool = True,
    mlp_config: dict = None,
    use_memory: bool = False,
    memory_module: torch.nn.Module = None,
    freeze_memory: bool = False,
    use_cls_pool: bool = False,
    **kwargs,
):
    if use_memory:
        assert memory_module is not None, "use_memory=True but memory_module is None"
        head = LinearEvalModelWithMemory(
            backbone=backbone,
            memory_module=memory_module,
            freeze_backbone=freeze_backbone,
            freeze_memory=freeze_memory,
            embed_dim=embed_dim,
            num_classes=num_classes,
            head_type=head_type,
            use_bn=use_bn,
            mlp_config=mlp_config,
            use_cls_pool=use_cls_pool,
            **kwargs,
        )
    else:
        head = LinearEvalModel(
            backbone=backbone,
            freeze_backbone=freeze_backbone,
            embed_dim=embed_dim,
            num_classes=num_classes,
            head_type=head_type,
            use_bn=use_bn,
            mlp_config=mlp_config,
            **kwargs,
        )
    return head

def init_projector(
    projector_type: str = 'vicreg',
    in_dim: int = 768,
    hidden_dim: int = 3072,
    out_dim: int = 3072,
    num_layers: int = 3,
    fc_bias: bool = False,
    **kwargs,
):
    if projector_type == 'vicreg':
        projector = VICRegProjector(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            fc_bias=fc_bias,
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported projector_type: {projector_type}")
    return projector
