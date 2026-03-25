import argparse
import os
import yaml
import copy
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.cuda import Event as CUDAEvent

from src.utils.masks import get_mask_collator
from src.models import init_model, init_memory_module
from src.utils.distributed import init_distributed_mode, get_rank, get_world_size
from src.utils.distributed import is_main_process as is_main
from src.utils.log import setup_logging, get_logger, AverageMeter
from src.dataset import make_jepa_transforms, make_dataset
from src.utils.opt.optimzer import get_pretrain_optimizer
from src.utils.opt.scheduler import (
    get_cosine_wd_scheduler,
    get_ema_scheduler,
    get_warmup_cosine_lr_scheduler,
    get_lambda_scheduler,
)
from src.utils.opt.scaler import get_gradient_scaler
from src.utils.opt.optimzer import load_checkpoint, save_jepa_checkpoint
from src.eval.feature_extractor import KNNEvaluatorDistributed, build_feature_bank_ddp

from src.frameworks.dseqjepa.attention import SelfGuidedAttention
from src.models.memory_transformer import prototype_orthogonal_loss


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def logical_or_for_mask(tensors: List[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        raise ValueError("Tensor list cannot be empty.")
    stacked = torch.stack(tensors, dim=0)
    return stacked.amax(dim=0)


def generate_dseq_masks(regions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    regions: (B, Nd, N), 1 means selected area, 0 otherwise
    returns:
        context_masks: (B*(Nd-1), N), 0 keep, 1 masked
        target_masks:  (B*(Nd-1), N), 1 compute loss, 0 ignore
    """
    B, D, N = regions.shape
    if D < 2:
        raise ValueError(f"regions second dim must be >= 2, got {regions.shape}")

    masks = []
    prev_masks = []
    for i in range(D - 1):
        curr_region = regions[:, i, :]
        if prev_masks:
            masks.append(logical_or_for_mask(prev_masks))
        else:
            masks.append(curr_region)
        prev_masks.append(curr_region)

    masks = torch.stack(masks, dim=0)  # (Nd-1, B, N)
    context_masks = (1 - masks).transpose(0, 1).reshape(-1, N)
    target_masks = regions[:, 1:, :].reshape(-1, N)
    return context_masks, target_masks


def masked_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    pred:   (B, N, D)
    target: (B, N, D)
    mask:   (B, N), 1 means compute loss
    """
    mask = mask.bool()

    if pred.shape != target.shape:
        raise ValueError(f"pred and target shape mismatch: {pred.shape} vs {target.shape}")
    if mask.dim() != 2 or mask.shape[:2] != pred.shape[:2]:
        raise ValueError(f"mask shape mismatch: mask={mask.shape}, pred={pred.shape}")

    num_valid = mask.sum()
    if num_valid.item() == 0:
        return pred.sum() * 0.0

    mask3 = mask.unsqueeze(-1).expand_as(pred)
    pred_masked = pred[mask3].view(-1, pred.size(-1))
    target_masked = target[mask3].view(-1, target.size(-1))
    return F.smooth_l1_loss(pred_masked, target_masked, reduction="mean")


def indices_to_binary_mask(masks, N, device=None):
    if len(masks) == 0:
        raise ValueError("masks list cannot be empty")
    B = masks[0].shape[0]
    binary_masks = []
    for m in masks:
        binary_mask = torch.zeros((B, N), device=device, dtype=torch.float32)
        binary_mask.scatter_(1, m, 1.0)
        binary_masks.append(binary_mask)
    return torch.stack(binary_masks, dim=0)  # (Nd, B, N)


def calculate_masked_ratio(masks: torch.Tensor) -> float:
    total_elements = masks.numel()
    masked_elements = masks.sum().item()
    return masked_elements / max(total_elements, 1)


def log_gpu_memory_all_ranks(logger, device, prefix: str = "", reset_peak: bool = False):
    if not torch.cuda.is_available():
        return

    torch.cuda.synchronize(device)

    alloc = torch.cuda.memory_allocated(device)
    reserv = torch.cuda.memory_reserved(device)
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserv = torch.cuda.max_memory_reserved(device)

    stats = torch.tensor(
        [alloc, reserv, peak_alloc, peak_reserv],
        device=device,
        dtype=torch.float64
    ) / (1024.0 ** 2)

    if is_dist_avail_and_initialized():
        world_size = dist.get_world_size()
        gathered = [torch.zeros_like(stats) for _ in range(world_size)]
        dist.all_gather(gathered, stats)
        if dist.get_rank() == 0:
            lines = []
            for r, s in enumerate(gathered):
                a, rs, pa, pr = s.tolist()
                lines.append(
                    f"rank{r}: alloc={a:.1f}MiB, reserved={rs:.1f}MiB, "
                    f"peak_alloc={pa:.1f}MiB, peak_reserved={pr:.1f}MiB"
                )
            logger.info(f"[GPU-MEM]{' ' + prefix if prefix else ''} " + " | ".join(lines))
    else:
        a, rs, pa, pr = stats.tolist()
        logger.info(
            f"[GPU-MEM]{' ' + prefix if prefix else ''} "
            f"alloc={a:.1f}MiB, reserved={rs:.1f}MiB, peak_alloc={pa:.1f}MiB, peak_reserved={pr:.1f}MiB"
        )

    if reset_peak:
        torch.cuda.reset_peak_memory_stats(device)


def all_reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if is_dist_avail_and_initialized():
        value = value.clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return value


def broadcast_bool_from_rank0(flag: bool, device: torch.device) -> bool:
    if not is_dist_avail_and_initialized():
        return flag
    t = torch.tensor([1 if flag else 0], device=device, dtype=torch.int64)
    dist.broadcast(t, src=0)
    return bool(t.item())


def sample_global_dseq_flag(lambda_val: float, device: torch.device, rank: int) -> bool:
    if rank == 0:
        local_flag = (torch.rand(1).item() < lambda_val)
    else:
        local_flag = False
    return broadcast_bool_from_rank0(local_flag, device)


def safe_barrier(device_id: Optional[int] = None):
    if not is_dist_avail_and_initialized():
        return
    try:
        if device_id is not None and torch.cuda.is_available():
            dist.barrier(device_ids=[device_id])
        else:
            dist.barrier()
    except Exception:
        pass


def get_grad_params(optimizer):
    params = []
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is not None:
                params.append(p)
    return params

def get_optimizer_group_stats(optimizer):
    stats = {}
    for i, group in enumerate(optimizer.param_groups):
        name = group.get("group_name", f"group_{i}")
        stats[name] = {
            "lr": float(group.get("lr", 0.0)),
            "wd": float(group.get("weight_decay", 0.0)),
            "lr_scale": float(group.get("lr_scale", 1.0)),
            "n_tensors": len(group["params"]),
            "n_params": int(sum(p.numel() for p in group["params"])),
        }
    return stats


def format_optimizer_group_stats(optimizer):
    stats = get_optimizer_group_stats(optimizer)
    parts = []
    for name, s in stats.items():
        parts.append(
            f"{name}(lr={s['lr']:.3e},wd={s['wd']:.3e},scale={s['lr_scale']:.3f},n={s['n_params']})"
        )
    return " | ".join(parts)


def optimizer_has_nonfinite_grad(optimizer) -> bool:
    for p in get_grad_params(optimizer):
        if not torch.isfinite(p.grad).all():
            return True
    return False

def module_grad_norm(module):
    if module is None:
        return 0.0, 0
    total_sq = 0.0
    count = 0
    for p in module.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().float().pow(2).sum().item()
            count += 1
    return total_sq ** 0.5, count


@torch.no_grad()
def clone_named_params(module):
    if module is None:
        return {}
    return {
        n: p.detach().float().clone()
        for n, p in module.named_parameters()
        if p.requires_grad
    }


@torch.no_grad()
def compute_param_rel_change(module, ref_params):
    if module is None or not ref_params:
        return 0.0
    total_diff_sq = 0.0
    total_ref_sq = 0.0
    for n, p in module.named_parameters():
        if not p.requires_grad or n not in ref_params:
            continue
        cur = p.detach().float()
        ref = ref_params[n]
        diff = cur - ref
        total_diff_sq += diff.pow(2).sum().item()
        total_ref_sq += ref.pow(2).sum().item()
    return (total_diff_sq ** 0.5) / ((total_ref_sq ** 0.5) + 1e-12)


def main(params, args):
    init_distributed_mode(args)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    rank = get_rank()
    world_size = get_world_size()

    setup_logging(rank, world_size)
    logger = get_logger()
    logger.info(f"Using device: {device}, rank: {rank}, world_size: {world_size}, distributed: {args.distributed}")

    log_dir = params["logging"]["log_dir"]
    ckpt_logdir = os.path.join(log_dir, "checkpoints")
    tb_logdir = os.path.join(log_dir, "tb_logs")
    vis_logdir = os.path.join(log_dir, "visualizations")

    use_wandb = False
    use_tensorboard = False
    use_csv = False
    wandb_logger = None
    tensorboard_logger = None
    csv_logger = None

    if is_main():
        use_wandb = params["logging"]["wandb"].get("use_wandb", False)
        use_tensorboard = params["logging"].get("use_tensorboard", False)
        use_csv = params["logging"].get("use_csv", False)

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(tb_logdir, exist_ok=True)
        os.makedirs(ckpt_logdir, exist_ok=True)
        os.makedirs(vis_logdir, exist_ok=True)

        if use_wandb:
            from src.utils.log import WandbLogger
            wandb_logger = WandbLogger(
                project_name=params["logging"]["wandb"]["project_name"],
                run_name=params["logging"]["wandb"]["run_name"],
                entity=params["logging"]["wandb"]["entity"],
                config=params,
                rank=rank,
            )

        if use_tensorboard:
            from src.utils.log import TensorboardLogger
            tensorboard_logger = TensorboardLogger(log_dir=tb_logdir, rank=rank)

        if use_csv:
            from src.utils.log import CSVLogger
            csv_logger = CSVLogger(log_dir=log_dir, rank=rank)

        with open(os.path.join(log_dir, "config.yaml"), "w") as f:
            yaml.dump(params, f)

    logger.info("Initializing model...")
    framework_name = params["framework"]["name"]
    model_name = params["framework"]["model"]["name"]
    model_id = f"{framework_name}_{model_name}"

    patch_size = params["mask"]["patch_size"]
    crop_size = params["data"]["augmentation"]["crop_size"]

    encoder, predictor = init_model(
        device,
        patch_size=patch_size,
        **params["framework"]["model"],
        crop_size=crop_size,
        use_masked_vit=True,
    )
    target_encoder = copy.deepcopy(encoder)

    use_memory = params["framework"]["model"].get("use_memory", False)
    memory = None
    if use_memory:
        enc_embed_dim = getattr(encoder, "embed_dim", None)
        if enc_embed_dim is None:
            enc_embed_dim = getattr(getattr(encoder, "module", None), "embed_dim", None)
        assert enc_embed_dim is not None, "Cannot infer encoder embed_dim."

        mcfg = params["framework"]["model"].get("memory", {})
        memory = init_memory_module(
            device=device,
            embed_dim=enc_embed_dim,
            memory_cfg=mcfg,
        )
        if "beta_mem" in mcfg:
            logger.warning(
                "[config] framework.model.memory.beta_mem is deprecated and unused in this implementation; "
                "it will be ignored. Memory influence is controlled by the residual gate and training loss."
            )
        logger.info(f"Memory enabled: {memory}")
    else:
        logger.info("Memory disabled.")

    logger.info("Initializing data...")
    mask_collator = get_mask_collator(**params["mask"], input_size=crop_size)
    logger.info(f"Mask Info: {mask_collator.get_info()}")

    train_transform, test_transform = make_jepa_transforms(
        crop_size=crop_size,
        crop_scale=params["data"]["augmentation"]["crop_scale"],
        color_jitter=params["data"]["augmentation"]["color_jitter_strength"],
        horizontal_flip=params["data"]["augmentation"]["use_horizontal_flip"],
        color_distortion=params["data"]["augmentation"]["use_color_distortion"],
        gaussian_blur=params["data"]["augmentation"]["use_gaussian_blur"],
    )

    _, train_loader, train_sampler = make_dataset(
        dataset_name=params["data"]["dataset_name"],
        transform=train_transform,
        batch_size=params["data"]["batch_size_per_replica"],
        collator=mask_collator,
        pin_mem=params["data"]["pin_memory"],
        num_workers=params["data"]["num_workers"],
        world_size=world_size,
        rank=rank,
        root_path=params["data"]["root_path"],
        data=params["data"]["dataset_name"],
    )

    _, train_subset_loader, _ = make_dataset(
        dataset_name=params["data"]["dataset_name"],
        transform=test_transform,
        batch_size=params["data"]["batch_size_per_replica"],
        collator=mask_collator,
        pin_mem=params["data"]["pin_memory"],
        num_workers=params["data"]["num_workers"],
        world_size=world_size,
        rank=rank,
        root_path=params["data"]["root_path"],
        training=True,
        subset_file=params["data"].get("train_subset_file", None),
        data=params["data"]["dataset_name"],
    )

    _, val_loader, _ = make_dataset(
        dataset_name=params["data"]["dataset_name"],
        transform=test_transform,
        batch_size=params["data"]["batch_size_per_replica"],
        collator=None,
        pin_mem=params["data"]["pin_memory"],
        num_workers=params["data"]["num_workers"],
        world_size=world_size,
        rank=rank,
        root_path=params["data"]["root_path"],
        training=False,
        data=params["data"]["dataset_name"],
    )

    ipe = len(train_loader)
    logger.info(f"Data Info: Dataset={params['data']['dataset_name']}, #Images={len(train_loader.dataset)}, IPE={ipe}")

    opt_params = params["opt"]
    num_epochs = opt_params["epochs"]

    optimizer = get_pretrain_optimizer(
        encoder=encoder,
        predictor=predictor,
        memory=memory,
        optimizer_name=opt_params["name"],
        bias_decay=opt_params["bias_decay"],
        norm_decay=opt_params["norm_decay"],
        vit_lr_mult=opt_params.get("vit_lr_mult", 1.0),
        pred_lr_mult=opt_params.get("pred_lr_mult", 1.0),
        memory_lr_mult=opt_params.get("memory_lr_mult", 1.0),
    )

    lr_scheduler = get_warmup_cosine_lr_scheduler(
        optimizer=optimizer,
        warmup_steps=ipe * opt_params["lr_warmup_epochs"],
        start_lr=opt_params["lr_start"],
        ref_lr=opt_params["lr_warmup"],
        T_max=ipe * num_epochs,
        final_lr=opt_params["lr_end"],
        fix_lr_thres=opt_params["fix_lr_thres"],
        fix_strategy=opt_params["fix_lr_strategy"],
    )

    wd_scheduler = get_cosine_wd_scheduler(
        optimizer=optimizer,
        ref_wd=opt_params["wd_start"],
        T_max=ipe * num_epochs,
        final_wd=opt_params["wd_end"],
        fix_wd_thres=opt_params["fix_wd_thres"],
        fix_strategy=opt_params["fix_wd_strategy"],
    )

    ema_scheduler = get_ema_scheduler(
        ema_start=params["framework"]["model"]["ema_start"],
        ema_end=params["framework"]["model"]["ema_end"],
        num_epochs=num_epochs,
        iters_per_epoch=ipe,
        ipe_scale=opt_params["ipe_scale"],
    )

    lambda_scheduler = get_lambda_scheduler(
        lambda_start=params["framework"]["lambda"]["lambda_start"],
        lambda_end=params["framework"]["lambda"]["lambda_end"],
        num_epochs=num_epochs,
        iters_per_epoch=ipe,
        ipe_scale=opt_params["ipe_scale"],
    )

    scaler = get_gradient_scaler(
        use_bf16=opt_params["use_bfloat16"],
        device=device,
    )

    attn_config = params["framework"]["attention"]
    attn = SelfGuidedAttention(
        strategy=attn_config["strategy"],
        depth=attn_config["depth"],
        alpha=attn_config["alpha"],
        pool_window_size=attn_config["pool_window_size"],
        region_num=attn_config["region_num"],
    )

    if args.distributed:
        encoder = DDP(encoder, device_ids=[args.gpu], output_device=args.gpu, find_unused_parameters=True)
        predictor = DDP(predictor, device_ids=[args.gpu], output_device=args.gpu, find_unused_parameters=True)
        target_encoder = DDP(target_encoder, device_ids=[args.gpu], output_device=args.gpu, find_unused_parameters=True)
        if memory is not None:
            memory = DDP(memory, device_ids=[args.gpu], output_device=args.gpu, find_unused_parameters=True)

    for p in unwrap_model(target_encoder).parameters():
        p.requires_grad = False
    logger.info("Target encoder parameters frozen.")

    start_epoch = 1
    resume_path = params["resume"]["resume_path"]
    resumed = False
    if resume_path is not None and os.path.isfile(resume_path):
        load_opt = params["resume"].get("load_opt", True)
        encoder, predictor, target_encoder, optimizer, scaler, start_epoch = load_checkpoint(
            resume_path,
            encoder,
            predictor,
            target_encoder,
            optimizer,
            scaler,
            lr_scheduler,
            wd_scheduler,
            ema_scheduler,
            lambda_scheduler=lambda_scheduler,
            memory=memory,
            load_opt=load_opt,
        )
        resumed = True
        logger.info(f"Resumed from checkpoint: {resume_path} at epoch {start_epoch}")
    else:
        logger.info(f"No checkpoint found at {resume_path}. Start training from scratch.")

    eval_strategy = params["logging"]["eval"]["eval_strategy"]
    eval_freq = params["logging"]["eval"]["eval_epoch_freq"]
    logger.info(f"Evaluating with strategy: {eval_strategy} every {eval_freq} epochs.")

    mem_mod_for_track = unwrap_model(memory) if memory is not None else None
    memory_param_ref = clone_named_params(mem_mod_for_track)

    enc_mod_for_eval = unwrap_model(encoder)
    if eval_strategy == "knn":
        knn = KNNEvaluatorDistributed(
            k=params["logging"]["eval"]["knn_k"],
            temperature=params["logging"]["eval"]["knn_t"],
            num_classes=params["logging"]["eval"]["num_classes"],
            feature_dim=enc_mod_for_eval.embed_dim,
            feature_strategies=params["logging"]["eval"]["feature_strategy"],
        )
    else:
        raise NotImplementedError(f"Evaluation strategy {eval_strategy} not implemented.")

    logger.info("Starting training...")

    if not resumed:
        wd_scheduler.step()
        lr_scheduler.step()
        ema_scheduler.step()
        lambda_scheduler.step()

    for epoch in range(start_epoch, num_epochs + 1):
        logger.info(f"Starting epoch {epoch}/{num_epochs}")

        freeze_enc_epochs = opt_params.get("freeze_encoder_epochs", 0)
        freeze_pred_epochs = opt_params.get("freeze_predictor_epochs", 0)

        enc_trainable = (epoch > freeze_enc_epochs)
        pred_trainable = (epoch > freeze_pred_epochs)

        for p in unwrap_model(encoder).parameters():
            p.requires_grad = enc_trainable
        for p in unwrap_model(predictor).parameters():
            p.requires_grad = pred_trainable

        logger.info(
            f"[Freeze] epoch={epoch}: encoder_trainable={enc_trainable}, "
            f"predictor_trainable={pred_trainable}, memory={'on' if memory is not None else 'off'}"
        )
        logger.info(f"[OPT-GROUPS] epoch={epoch} {format_optimizer_group_stats(optimizer)}")

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        loss_meter = AverageMeter()
        dseq_usage_meter = AverageMeter()
        mask_enc_meter = AverageMeter()
        mask_pred_meter = AverageMeter()
        time_enc_meter = AverageMeter()
        time_pred_meter = AverageMeter()

        enc_mod = unwrap_model(encoder)
        pred_mod = unwrap_model(predictor)
        tgt_mod = unwrap_model(target_encoder)
        mem_mod = unwrap_model(memory) if memory is not None else None

        for step, (batch, masks_enc, masks_pred) in enumerate(train_loader):
            imgs = batch[0].to(device, non_blocking=True)
            _labels = batch[1].to(device, non_blocking=True)
            masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]
            masks_pred = [m.to(device, non_blocking=True) for m in masks_pred]

            B = imgs.size(0)
            N = (imgs.shape[2] // patch_size) * (imgs.shape[3] // patch_size)

            context_masks = 1 - (
                indices_to_binary_mask(masks_enc, N, device=imgs.device)
                .transpose(1, 2)
                .reshape(-1, N)
            )
            target_masks = (
                indices_to_binary_mask(masks_pred, N, device=imgs.device)
                .transpose(1, 2)
                .reshape(-1, N)
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=opt_params["use_bfloat16"]):
                start_evt = CUDAEvent(enable_timing=True)
                end_evt = CUDAEvent(enable_timing=True)
                start_evt.record()
                with torch.no_grad():
                    target_z, attn_z = tgt_mod.forward_with_intermediate(imgs, blocks=[attn.depth])
                    target_z = F.layer_norm(target_z, (target_z.size(-1),))
                end_evt.record()
                torch.cuda.synchronize(device)
                time_pred_meter.step(start_evt.elapsed_time(end_evt) / 1000.0)

                lambda_val = float(lambda_scheduler.current_lambda())
                use_dseqjepa = sample_global_dseq_flag(lambda_val, device, rank)

                def jepa_loss() -> torch.Tensor:
                    start_evt = CUDAEvent(enable_timing=True)
                    end_evt = CUDAEvent(enable_timing=True)
                    start_evt.record()

                    context_z = encoder(imgs, masks=context_masks)
                    context_z = context_z.repeat_interleave(len(masks_pred), dim=0)

                    context_masks_rep = context_masks.repeat_interleave(len(masks_pred), dim=0)
                    target_z_pred = predictor(context_z, context_masks_rep, target_masks)

                    target_z_rep = target_z.repeat_interleave(len(masks_pred), dim=0)
                    loss = masked_smooth_l1_loss(target_z_pred, target_z_rep, target_masks)

                    end_evt.record()
                    torch.cuda.synchronize(device)
                    time_enc_meter.step(start_evt.elapsed_time(end_evt) / 1000.0)

                    mask_enc_meter.step(calculate_masked_ratio(context_masks_rep))
                    mask_pred_meter.step(calculate_masked_ratio(target_masks))
                    return loss

                def dseqjepa_loss() -> torch.Tensor:
                    region_query = tgt_mod.cls_token.expand(B, -1, -1)
                    regions = attn(attn_z[0], region_query)
                    context_masks_dseq, target_masks_dseq = generate_dseq_masks(regions)

                    start_evt = CUDAEvent(enable_timing=True)
                    end_evt = CUDAEvent(enable_timing=True)
                    start_evt.record()

                    num_steps = attn.region_num - 1
                    imgs_rep = imgs.repeat_interleave(num_steps, dim=0)
                    target_z_rep = target_z.repeat_interleave(num_steps, dim=0)

                    valid_target = (target_masks_dseq.sum(dim=1) > 0)
                    valid_context = (context_masks_dseq.sum(dim=1) < context_masks_dseq.size(1))
                    valid_rows = valid_target & valid_context

                    if step % max(1, params["logging"]["log_step_freq"] * 5) == 0 and is_dist_avail_and_initialized():
                        valid_count = torch.tensor([int(valid_rows.sum().item())], device=device, dtype=torch.int64)
                        gathered = [torch.zeros_like(valid_count) for _ in range(world_size)]
                        dist.all_gather(gathered, valid_count)
                        if rank == 0:
                            logger.info(f"[DSEQ VALID ROWS] step={step} counts={[int(x.item()) for x in gathered]}")

                    if not valid_rows.any():
                        mask_enc_meter.step(calculate_masked_ratio(context_masks_dseq))
                        mask_pred_meter.step(calculate_masked_ratio(target_masks_dseq))
                        return imgs.sum() * 0.0

                    context_z_sel = encoder(
                        imgs_rep[valid_rows],
                        masks=context_masks_dseq[valid_rows],
                    )

                    loss_div = imgs.sum() * 0.0

                    if memory is not None:
                        # Memory is only applied on the context branch during pretraining.
                        # This keeps the target encoder as the representation backbone we later probe.
                        x_key_padding_mask = (context_masks_dseq[valid_rows] > 0)
                        context_z_sel = memory(context_z_sel, x_key_padding_mask)

                        mcfg = params["framework"]["model"].get("memory", {})
                        lambda_div = float(mcfg.get("lambda_div", 0.0))
                        if lambda_div > 0:
                            proto = mem_mod.prototypes.float()
                            loss_div = lambda_div * prototype_orthogonal_loss(proto)

                    target_z_pred_sel = predictor(
                        context_z_sel,
                        context_masks_dseq[valid_rows],
                        target_masks_dseq[valid_rows],
                    )

                    loss_main = masked_smooth_l1_loss(
                        target_z_pred_sel,
                        target_z_rep[valid_rows],
                        target_masks_dseq[valid_rows],
                    )

                    loss = loss_main + loss_div

                    end_evt.record()
                    torch.cuda.synchronize(device)
                    time_enc_meter.step(start_evt.elapsed_time(end_evt) / 1000.0)

                    mask_enc_meter.step(calculate_masked_ratio(context_masks_dseq))
                    mask_pred_meter.step(calculate_masked_ratio(target_masks_dseq))
                    return loss

            loss = dseqjepa_loss() if use_dseqjepa else jepa_loss()
            dseq_usage_meter.step(float(use_dseqjepa))

            if not torch.isfinite(loss):
                logger.warning(f"Non-finite loss detected at epoch={epoch}, step={step}, loss={loss.detach().item()}")
                safe_barrier(args.gpu)
                raise RuntimeError(f"Non-finite loss on rank {rank}: {loss.detach().item()}")

            loss.backward()

            mem_grad_norm, mem_grad_count = module_grad_norm(mem_mod)

            bad_grad_local = optimizer_has_nonfinite_grad(optimizer)
            bad_grad = torch.tensor([1 if bad_grad_local else 0], device=device, dtype=torch.int64)
            if is_dist_avail_and_initialized():
                dist.all_reduce(bad_grad, op=dist.ReduceOp.MAX)

            if bad_grad.item() > 0:
                logger.warning(f"Skip optimizer step due to non-finite gradients at epoch={epoch}, step={step}")
                optimizer.zero_grad(set_to_none=True)
                safe_barrier(args.gpu)
                continue

            if opt_params["clip_grad"] > 0.0:
                params_to_clip = get_grad_params(optimizer)
                if len(params_to_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(params_to_clip, opt_params["clip_grad"])

            optimizer.step()

            m = ema_scheduler.current_ema()
            with torch.no_grad():
                for param_q, param_k in zip(enc_mod.parameters(), tgt_mod.parameters()):
                    param_k.data.mul_(m).add_((1.0 - m) * param_q.detach().data)

            loss_val = float(loss.detach().item())
            loss_meter.step(loss_val)

            log_step = (epoch - 1) * ipe + step

            mem_gate = mem_mod.current_gate_value() if (mem_mod is not None and hasattr(mem_mod, "current_gate_value")) else -1.0
            if step % params["logging"]["log_step_freq"] == 0:
                group_stats = get_optimizer_group_stats(optimizer)

                enc_lr = group_stats.get("encoder_decay", {}).get("lr", -1.0)
                pred_lr = group_stats.get("predictor_decay", {}).get("lr", -1.0)
                mem_lr = group_stats.get("memory_decay", {}).get("lr", -1.0)

                logger.info(
                    f"Epoch [{epoch}/{num_epochs}] Step [{step}/{ipe}] "
                    f"Loss: {loss_meter.val:.4f} ({loss_meter.avg:.4f}) "
                    f"Mask_enc: {mask_enc_meter.avg:.4f} "
                    f"Mask_pred: {mask_pred_meter.avg:.4f} "
                    f"Time_enc: {time_enc_meter.avg:.4f}s "
                    f"Time_pred: {time_pred_meter.avg:.4f}s "
                    f"Lambda: {lambda_scheduler.current_lambda():.4f} "
                    f"LR_main: {lr_scheduler.get_current_lr():.6f} "
                    f"LR_enc: {enc_lr:.3e} "
                    f"LR_pred: {pred_lr:.3e} "
                    f"LR_mem: {mem_lr:.3e} "
                    f"MemGrad: {mem_grad_norm:.3e} "
                    f"MemGradTensors: {mem_grad_count} "
                    f"MemGate: {mem_gate:.4f} "
                    f"WD: {wd_scheduler.get_current_wd():.6f} "
                    f"EMA: {ema_scheduler.current_ema():.4f} "
                    f"DSeq-JEPA Usage: {dseq_usage_meter.avg:.4f}"
                )

                if is_main():
                    if use_csv and csv_logger is not None:
                        csv_logger.log_metrics(
                            {
                                "epoch": epoch,
                                "step": log_step,
                                "loss": loss_meter.val,
                                "loss_avg": loss_meter.avg,
                                "mask_enc": mask_enc_meter.avg,
                                "mask_pred": mask_pred_meter.avg,
                                "time_enc": time_enc_meter.avg,
                                "time_pred": time_pred_meter.avg,
                                "lr_main": lr_scheduler.get_current_lr(),
                                "lr_encoder": enc_lr,
                                "lr_predictor": pred_lr,
                                "lr_memory": mem_lr,
                                "mem_grad_norm": mem_grad_norm,
                                "mem_grad_tensors": mem_grad_count,
                                "wd": wd_scheduler.get_current_wd(),
                                "ema_m": ema_scheduler.current_ema(),
                                "lambda": lambda_scheduler.current_lambda(),
                                "dseq_usage": dseq_usage_meter.avg,
                            },
                            step=log_step,
                        )

                    if use_tensorboard and tensorboard_logger is not None:
                        tensorboard_logger.log_metrics(
                            {
                                "Loss/step": loss_meter.val,
                                "Loss/avg": loss_meter.avg,
                                "Mask/mask_enc": mask_enc_meter.avg,
                                "Mask/mask_pred": mask_pred_meter.avg,
                                "Time/time_enc_avg": time_enc_meter.avg,
                                "Time/time_pred_avg": time_pred_meter.avg,
                                "LR/lr": lr_scheduler.get_current_lr(),
                                "WD/wd": wd_scheduler.get_current_wd(),
                                "EMA/momentum": ema_scheduler.current_ema(),
                                "Lambda/value": lambda_scheduler.current_lambda(),
                                "DSeq/usage": dseq_usage_meter.avg,
                            },
                            step=log_step,
                        )

                    if use_wandb and wandb_logger is not None:
                        wandb_logger.log_metrics(
                            {
                                "Loss/step": loss_meter.val,
                                "Loss/avg": loss_meter.avg,
                                "Mask/mask_enc": mask_enc_meter.avg,
                                "Mask/mask_pred": mask_pred_meter.avg,
                                "Time/time_enc_avg": time_enc_meter.avg,
                                "Time/time_pred_avg": time_pred_meter.avg,
                                "LR/lr": lr_scheduler.get_current_lr(),
                                "WD/wd": wd_scheduler.get_current_wd(),
                                "EMA/momentum": ema_scheduler.current_ema(),
                                "Lambda/value": lambda_scheduler.current_lambda(),
                                "DSeq/usage": dseq_usage_meter.avg,
                            },
                            step=log_step,
                        )

            lr_scheduler.step()
            wd_scheduler.step()
            ema_scheduler.step()
            lambda_scheduler.step()

        if memory is not None:
            mem_rel_change = compute_param_rel_change(mem_mod, memory_param_ref)
            logger.info(f"[MEM-UPDATE] epoch={epoch} rel_change_from_start={mem_rel_change:.6e}")
        safe_barrier(args.gpu)

        if epoch % eval_freq == 0:
            tgt_mod = unwrap_model(target_encoder)
            if eval_strategy == "knn":
                bank_feats, bank_labels = build_feature_bank_ddp(
                    tgt_mod,
                    loader=train_subset_loader,
                    normalize=True,
                    use_amp=opt_params["use_bfloat16"],
                    feature_strategies=knn.feature_strategies,
                )

                for strategy in bank_feats.keys():
                    knn.set_bank(bank_feats[strategy], bank_labels[strategy], strategy)
                


                results_dict = knn.evaluate_ddp(
                    model=tgt_mod,
                    loader=val_loader,
                    normalize=True,
                    sim_chunk_size=params["logging"]["eval"].get("sim_chunk_size", 4096),
                    use_amp=opt_params["use_bfloat16"],
                )

                if is_main():
                    for strategy in bank_feats.keys():
                        logger.info(
                            f"Epoch [{epoch}/{num_epochs}] "
                            f"KNN Eval Strategy: {strategy} "
                            f"Top-1 Acc: {results_dict[strategy]['top1']:.2f}%, "
                            f"Top-5 Acc: {results_dict[strategy]['top5']:.2f}%"
                        )

                        if use_tensorboard and tensorboard_logger is not None:
                            tensorboard_logger.log_metrics(
                                {
                                    f"KNN/{strategy}_Top1": results_dict[strategy]["top1"],
                                    f"KNN/{strategy}_Top5": results_dict[strategy]["top5"],
                                },
                                step=log_step,
                            )

                        if use_wandb and wandb_logger is not None:
                            wandb_logger.log_metrics(
                                {
                                    f"KNN/{strategy}_Top1": results_dict[strategy]["top1"],
                                    f"KNN/{strategy}_Top5": results_dict[strategy]["top5"],
                                },
                                step=log_step,
                            )
            else:
                raise NotImplementedError(f"Evaluation strategy {eval_strategy} not implemented.")

        safe_barrier(args.gpu)

        if is_main():
            if epoch % params["logging"]["ckpt"]["ckpt_epoch_freq"] == 0:
                save_jepa_checkpoint(
                    save_path=os.path.join(ckpt_logdir, f"{model_id}_epoch{epoch}.pth"),
                    epoch=epoch,
                    encoder=encoder,
                    predictor=predictor,
                    target_encoder=target_encoder,
                    opt=optimizer,
                    scaler=scaler,
                    lr_scheduler=lr_scheduler,
                    wd_scheduler=wd_scheduler,
                    ema_scheduler=ema_scheduler,
                    lambda_scheduler=lambda_scheduler,
                    memory=memory,
                )
            elif params["logging"]["ckpt"]["save_latest"]:
                save_jepa_checkpoint(
                    save_path=os.path.join(ckpt_logdir, f"{model_id}_latest.pth"),
                    epoch=epoch,
                    encoder=encoder,
                    predictor=predictor,
                    target_encoder=target_encoder,
                    opt=optimizer,
                    scaler=scaler,
                    lr_scheduler=lr_scheduler,
                    wd_scheduler=wd_scheduler,
                    ema_scheduler=ema_scheduler,
                    lambda_scheduler=lambda_scheduler,
                    memory=memory,
                )

        safe_barrier(args.gpu)

    if is_main():
        if use_wandb and wandb_logger is not None:
            wandb_logger.close()
        if use_tensorboard and tensorboard_logger is not None:
            tensorboard_logger.close()
        if use_csv and csv_logger is not None:
            csv_logger.close()

    safe_barrier(args.gpu)
    if is_dist_avail_and_initialized():
        dist.destroy_process_group()

    logger.info(f"Training completed. Results are saved in {log_dir}")
