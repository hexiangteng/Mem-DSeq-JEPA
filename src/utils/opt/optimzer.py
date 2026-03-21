import torch
import torch.optim as optim
from torch import nn
from typing import Optional
from itertools import chain

from src.utils.opt.scheduler import LinearEMASchedule,WarmupCosineLRSchedule,CosineWDSchedule, MultiStepValuesLRSchedule
from src.utils.log import get_logger
from torch.nn.parallel import DistributedDataParallel
logger = get_logger(__name__)

def _compute_scaled_lr(base_lr, world_size, batch_size_per_replica, base_lr_batch_size, auto_lr_scaling=False):
    base_lr = base_lr
    if auto_lr_scaling:
        per_device_bs = batch_size_per_replica
        accum = 1
        effective_bs = per_device_bs * world_size * accum
        scale = effective_bs / base_lr_batch_size
        return scale * base_lr
    else:
        return base_lr

def get_wd_filter(
    bias_decay: bool = False,
    norm_decay: bool = False,
):
    """
    Create a weight decay filter function based on the provided conditions.
    params:
        bias_decay (bool): Whether to apply weight decay to bias parameters.
        norm_decay (bool): Whether to apply weight decay to normalization layers.
    returns:
        function: A function that determines if weight decay should be applied to a parameter.
    """
    def is_bias(n: str) -> bool:
        return n.endswith("bias")

    def is_norm_like(n: str, p) -> bool:
        return len(getattr(p, "shape", ())) == 1

    def should_decay(n, p) -> bool:
        if is_bias(n):
            return bias_decay
        if is_norm_like(n, p):
            return norm_decay
        return True
    return should_decay

def get_optimizer(
    optimizer_name: str,
    param_groups = None,
    **kwargs
):
    """
    Create an optimizer based on the provided name.
    Args:
        optimizer_name (str): Name of the optimizer ('sgd' or 'adamw').
    Returns:
        torch.optim.Optimizer: The corresponding optimizer class.
    """
    assert param_groups is not None, "param_groups must be provided"
    if optimizer_name.lower() == 'sgd':
        return optim.SGD(param_groups, **kwargs)
    elif optimizer_name.lower() == 'adamw':
        return optim.AdamW(param_groups, **kwargs)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

def get_pretrain_optimizer(
    encoder: nn.Module,
    predictor: nn.Module,
    optimizer_name: str = 'adamw',
    bias_decay: bool = False,
    norm_decay: bool = False,
    mlp_projector: nn.Module = None,
    memory: nn.Module = None,
    vit_lr_mult: float = 1.0,       # <-- NEW
    pred_lr_mult: float = 1.0,      # <-- NEW
    memory_lr_mult: float = 1.0,    # <-- NEW
):
    """
    Same behavior as before when all *_lr_mult are 1.0.
    Adds lr_scale per param group to support differential LR.
    """
    wd_filter = get_wd_filter(bias_decay, norm_decay)

    def make_groups(named_params, lr_scale: float):
        # Keep your "filter out frozen params" behavior
        named_params = [(n, p) for (n, p) in named_params if p.requires_grad]
        decay_params    = [p for n, p in named_params if wd_filter(n, p)]
        no_decay_params = [p for n, p in named_params if not wd_filter(n, p)]

        groups = []
        if len(decay_params) > 0:
            groups.append({"params": decay_params, "lr_scale": lr_scale})
        if len(no_decay_params) > 0:
            groups.append({"params": no_decay_params, "weight_decay": 0.0, "WD_exclude": True, "lr_scale": lr_scale})
        return groups

    param_groups = []
    # encoder groups (small lr)
    param_groups += make_groups(encoder.named_parameters(), vit_lr_mult)

    # predictor groups (usually small too, or freeze it)
    param_groups += make_groups(predictor.named_parameters(), pred_lr_mult)

    # optional projector (default scale 1.0)
    if mlp_projector is not None:
        param_groups += make_groups(mlp_projector.named_parameters(), 1.0)

    # memory groups (bigger lr)
    if memory is not None:
        param_groups += make_groups(memory.named_parameters(), memory_lr_mult)

    optimizer = get_optimizer(optimizer_name, param_groups)
    return optimizer

def get_probing_optimizer(
    model: nn.Module,
    optimizer_name: str = 'sgd',
    bias_decay: bool = False,
    norm_decay: bool = False,
    weight_decay: float = 0.0,
    base_lr: float = 0.01,
    world_size: int = 8,
    batch_size_per_replica: int = 32,
    base_lr_batch_size: int = 256,
    auto_lr_scaling: bool = False,
    **kwargs,
):
    """
    Create optimizer for linear probing stage.

    Args:
        model (nn.Module): The linear evaluation model.
        optimizer_name (str): Name of optimizer ('adamw', 'sgd', etc.)
        bias_decay (bool): Apply weight decay to bias params if True.
        norm_decay (bool): Apply weight decay to norm layers if True.
    Returns:
        torch.optim.Optimizer: Configured optimizer.
    """
    wd_filter = get_wd_filter(bias_decay, norm_decay)

    all_named = list(model.named_parameters())
    decay_params    = [p for n, p in all_named if wd_filter(n, p)]
    no_decay_params = [p for n, p in all_named if not wd_filter(n, p)]

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0, "WD_exclude": True},
    ]
    lr = _compute_scaled_lr(
        base_lr,
        world_size,
        batch_size_per_replica,
        base_lr_batch_size,
        auto_lr_scaling,
    )
    optimizer = get_optimizer(optimizer_name, param_groups, lr=lr, **kwargs)
    return optimizer

def save_jepa_checkpoint(
    save_path: str,
    epoch: int,
    encoder: nn.Module,
    predictor: nn.Module,
    target_encoder: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lr_scheduler,
    wd_scheduler,
    ema_scheduler,
    lambda_scheduler=None,
    memory: nn.Module = None,
):
    def _unwrap(m: nn.Module) -> nn.Module:
        return m.module if isinstance(m, DistributedDataParallel) else m

    checkpoint = {
        'epoch': epoch,
        'encoder': _unwrap(encoder).state_dict(),
        'predictor': _unwrap(predictor).state_dict(),
        'opt': None if opt is None else opt.state_dict(),
        'scaler': None if scaler is None else scaler.state_dict(),
        'lr_scheduler': None if lr_scheduler is None else lr_scheduler.state_dict(),
        'wd_scheduler': None if wd_scheduler is None else wd_scheduler.state_dict(),
        'ema_scheduler': None if ema_scheduler is None else ema_scheduler.state_dict(),
        'lambda_scheduler': None if lambda_scheduler is None else lambda_scheduler.state_dict(),
    }

    if target_encoder is not None:
        checkpoint['target_encoder'] = _unwrap(target_encoder).state_dict()

    if memory is not None:
        checkpoint['memory'] = _unwrap(memory).state_dict()

    torch.save(checkpoint, save_path)
    logger.info(f'Saved checkpoint at epoch {epoch} to {save_path}')

def _strip_module_prefix(sd: dict) -> dict:
    """If state_dict keys are like 'module.xxx', strip the 'module.' prefix."""
    if any(k.startswith("module.") for k in sd.keys()):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd

def load_checkpoint(
    resume_path: str,
    encoder: nn.Module,
    predictor: nn.Module,
    target_encoder: Optional[nn.Module],
    opt: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    lr_scheduler,
    wd_scheduler,
    ema_scheduler,
    lambda_scheduler=None,
    memory: Optional[nn.Module] = None,
    load_opt: bool = True,          # set False when loading an old ckpt (no memory / different optimizer groups)
    strict_encoder: bool = False,   # False recommended if your current encoder has extra params (e.g., cls_token)
    strict_predictor: bool = True,
    strict_target: bool = True,
    strict_memory: bool = True,
):
    """
    Robust checkpoint loader that supports:
      - old ckpts saved under DDP (keys start with 'module.')
      - ckpts that do not contain 'memory'
      - weights-only resume (load_opt=False)
      - encoder architecture drift (strict_encoder=False)

    Returns:
      encoder, predictor, target_encoder, opt, scaler, epoch
    """
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    epoch = checkpoint.get("epoch", 0) + 1

    def _unwrap(m: nn.Module) -> nn.Module:
        return m.module if hasattr(m, "module") else m

    # ---- debug: explicit cls_token check in checkpoint encoder ----
    enc_sd_raw = checkpoint.get("encoder", {})
    has_cls = ("cls_token" in enc_sd_raw) or ("module.cls_token" in enc_sd_raw)
    logger.info(f"[ckpt] encoder has cls_token: {has_cls}")

    # ---- load encoder ----
    enc_sd = _strip_module_prefix(enc_sd_raw)
    msg = _unwrap(encoder).load_state_dict(enc_sd, strict=strict_encoder)
    logger.info(f"[encoder] loaded from epoch {epoch}; missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")

    # ---- load predictor ----
    pred_sd = _strip_module_prefix(checkpoint.get("predictor", {}))
    msg = _unwrap(predictor).load_state_dict(pred_sd, strict=strict_predictor)
    logger.info(f"[predictor] loaded from epoch {epoch}; missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")

    # ---- load target encoder ----
    if target_encoder is not None and "target_encoder" in checkpoint:
        tgt_sd = _strip_module_prefix(checkpoint["target_encoder"])
        msg = _unwrap(target_encoder).load_state_dict(tgt_sd, strict=strict_target)
        logger.info(f"[target_encoder] loaded from epoch {epoch}; missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")

    # ---- load memory (optional; compatible with old ckpts) ----
    if memory is not None:
        if "memory" in checkpoint:
            mem_sd = _strip_module_prefix(checkpoint["memory"])
            msg = _unwrap(memory).load_state_dict(mem_sd, strict=strict_memory)
            logger.info(f"[memory] loaded from epoch {epoch}; missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
        else:
            logger.info('[memory] checkpoint has no "memory" key; memory stays randomly initialized.')

    # ---- load optimizer/schedulers (optional) ----
    if load_opt:
        if opt is not None and "opt" in checkpoint:
            opt.load_state_dict(checkpoint["opt"])
        if scaler is not None and "scaler" in checkpoint and checkpoint["scaler"] is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        if lr_scheduler is not None and "lr_scheduler" in checkpoint and checkpoint["lr_scheduler"] is not None:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        if wd_scheduler is not None and "wd_scheduler" in checkpoint and checkpoint["wd_scheduler"] is not None:
            wd_scheduler.load_state_dict(checkpoint["wd_scheduler"])
        if ema_scheduler is not None and "ema_scheduler" in checkpoint and checkpoint["ema_scheduler"] is not None:
            ema_scheduler.load_state_dict(checkpoint["ema_scheduler"])
        if lambda_scheduler is not None and "lambda_scheduler" in checkpoint and checkpoint["lambda_scheduler"] is not None:
            lambda_scheduler.load_state_dict(checkpoint["lambda_scheduler"])
        logger.info(f"[opt] loaded optimizer/schedulers from epoch {epoch}")
    else:
        logger.info("[opt] weights-only resume: skipped loading optimizer/scheduler/scaler states.")

    logger.info(f"read-path: {resume_path}")
    del checkpoint
    return encoder, predictor, target_encoder, opt, scaler, epoch

def load_jepa_target_encoder_weights(
    target_encoder: nn.Module,
    checkpoint_path: str,
    map_device: str = 'cpu',
):  
    checkpoint = torch.load(checkpoint_path, map_location=map_device, weights_only=False)
    target_encoder_ckpt = checkpoint['target_encoder'] if 'target_encoder' in checkpoint else checkpoint['encoder']
    
    if "module." in list(target_encoder_ckpt.keys())[0]:
        # Remove 'module.' prefix if present (from DDP training)
        target_encoder_ckpt = {k.replace("module.", ""): v for k, v in target_encoder_ckpt.items()}
    target_encoder.load_state_dict(target_encoder_ckpt)
    return target_encoder

def load_jepa_all_weights_for_analysis(
    encoder: nn.Module,
    predictor: nn.Module,
    target_encoder: nn.Module,
    checkpoint_path: str,
    map_device: str = 'cpu',
):
    checkpoint = torch.load(checkpoint_path, map_location=map_device, weights_only=False)
    
    encoder_ckpt = checkpoint['encoder']
    predictor_ckpt = checkpoint['predictor']
    target_encoder_ckpt = checkpoint['target_encoder'] if 'target_encoder' in checkpoint else checkpoint['encoder']
    
    if "module." in list(encoder_ckpt.keys())[0]:
        # Remove 'module.' prefix if present (from DDP training)
        encoder_ckpt = {k.replace("module.", ""): v for k, v in encoder_ckpt.items()}
    if "module." in list(predictor_ckpt.keys())[0]:
        predictor_ckpt = {k.replace("module.", ""): v for k, v in predictor_ckpt.items()}
    if "module." in list(target_encoder_ckpt.keys())[0]:
        target_encoder_ckpt = {k.replace("module.", ""): v for k, v in target_encoder_ckpt.items()}
    
    encoder.load_state_dict(encoder_ckpt)
    predictor.load_state_dict(predictor_ckpt)
    target_encoder.load_state_dict(target_encoder_ckpt)
    
    return encoder, predictor, target_encoder
    
def save_probing_checkpoint(
    save_path: str,
    epoch: int, 
    model_with_head: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lr_scheduler: MultiStepValuesLRSchedule,
):
    checkpoint = {
        'epoch': epoch,
        'model': model_with_head.state_dict(),
        'opt': opt.state_dict(),
        'scaler': scaler.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
    }
    torch.save(checkpoint, save_path)
    logger.info(f'Saved probing checkpoint at epoch {epoch} to {save_path}')

def load_probing_checkpoint(
    resume_path: str,
    model_with_head: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lr_scheduler: MultiStepValuesLRSchedule,
):
    checkpoint = torch.load(resume_path, map_location=torch.device('cpu'), weights_only=False)
    epoch = checkpoint['epoch']

    # -- loading model
    pretrained_dict = checkpoint['model']
    msg = model_with_head.load_state_dict(pretrained_dict)
    logger.info(f'loaded probing model from epoch {epoch} with msg: {msg}')

    # -- loading optimizers
    opt.load_state_dict(checkpoint['opt'])
    scaler.load_state_dict(checkpoint['scaler'])
    lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

    logger.info(f'loaded optimizers from epoch {epoch}')
    logger.info(f'read-path: {resume_path}')
    del checkpoint
    return model_with_head, opt, scaler, lr_scheduler, epoch
    
    
    