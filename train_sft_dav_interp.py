#!/usr/bin/env python
import argparse
import contextlib
import logging
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DummyScheduler, ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader, RandomSampler

from dav.pipelines import DAVPipeline
from dav.utils import img_utils
from train_sft_dav_main import (
    H5PanoramicVideoDataset,
    build_optimizer,
    check_runtime_versions,
    encode_to_latents,
    load_and_cache_validation_clips,
    maybe_promote_checkpoint_to_milestone,
    resolve_resume_path,
    trim_checkpoints,
)


logger = get_logger(__name__, log_level="INFO")


def initialize_interp_model(model_base, init_mode, unet_cls):
    interp_model = unet_cls.from_pretrained(model_base, subfolder="unet_interp")

    if init_mode == "bundle_interp":
        logger.info("Initialized unet_interp from %s/unet_interp", model_base)
        return interp_model

    if init_mode != "bundle_unet":
        raise ValueError(f"Unsupported interp_init_mode: {init_mode}")

    keyframe_model = unet_cls.from_pretrained(model_base, subfolder="unet")
    interp_state = interp_model.state_dict()
    key_state = keyframe_model.state_dict()

    copied_keys = 0
    skipped_keys = []
    special_conv_in = False

    for key, value in key_state.items():
        if key == "conv_in.weight":
            target = interp_state[key]
            if (
                target.ndim == value.ndim == 4
                and target.shape[0] == value.shape[0]
                and target.shape[2:] == value.shape[2:]
                and target.shape[1] >= value.shape[1]
            ):
                new_weight = target.clone()
                new_weight.zero_()
                new_weight[:, : value.shape[1]] = value.to(dtype=new_weight.dtype)
                interp_state[key] = new_weight
                copied_keys += 1
                special_conv_in = True
                continue

        if key in interp_state and interp_state[key].shape == value.shape:
            interp_state[key] = value.to(dtype=interp_state[key].dtype)
            copied_keys += 1
        else:
            skipped_keys.append(key)

    interp_model.load_state_dict(interp_state, strict=True)
    logger.info(
        "Initialized unet_interp from %s/unet with %s copied keys (%s conv_in adaptation), %s skipped keys",
        model_base,
        copied_keys,
        "with" if special_conv_in else "without",
        len(skipped_keys),
    )
    if skipped_keys:
        preview = ", ".join(skipped_keys[:10])
        logger.info("First skipped keys: %s", preview)

    del keyframe_model
    return interp_model


def build_interp_condition(depth_latents):
    masked_depth_latents = torch.zeros_like(depth_latents)
    masked_depth_latents[:, 0] = depth_latents[:, 0]
    masked_depth_latents[:, -1] = depth_latents[:, -1]

    mask = torch.zeros_like(depth_latents)
    mask[:, 0] = 1.0
    mask[:, -1] = 1.0
    return masked_depth_latents, mask


def run_validation(
    accelerator,
    args,
    validation_pipe,
    fixed_keyframe_unet,
    unet_interp,
    global_step,
    cached_val_clips,
    weight_dtype,
):
    accelerator.wait_for_everyone()
    if args.no_validation or not cached_val_clips:
        accelerator.wait_for_everyone()
        return

    if not accelerator.is_main_process:
        accelerator.wait_for_everyone()
        return

    logger.info(
        "Running validation at step %s on %s clip(s) using fixed keyframe unet + current unet_interp",
        global_step,
        len(cached_val_clips),
    )
    validation_pipe.unet = fixed_keyframe_unet.to(accelerator.device, dtype=weight_dtype)
    validation_pipe.unet.eval()
    validation_pipe.unet_interp = accelerator.unwrap_model(unet_interp)
    validation_pipe.unet_interp.eval()

    validation_dir = os.path.join(args.output_dir, "validation_videos")
    os.makedirs(validation_dir, exist_ok=True)

    autocast_dtype = torch.float16 if accelerator.mixed_precision == "fp16" else None
    use_autocast = accelerator.mixed_precision in {"fp16", "bf16"} and torch.cuda.is_available()
    if accelerator.mixed_precision == "bf16":
        autocast_dtype = torch.bfloat16

    with torch.no_grad():
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype) if use_autocast else contextlib.nullcontext()
        )
        with autocast_context:
            for clip in cached_val_clips:
                image_tensor = torch.from_numpy(clip["frames_np"].transpose(0, 3, 1, 2)).float() / 255.0
                image_tensor = image_tensor.to(accelerator.device)

                try:
                    pipe_out = validation_pipe(
                        image_tensor,
                        num_frames=args.validation_num_frames,
                        num_overlap_frames=args.validation_num_overlap_frames,
                        num_interp_frames=args.validation_num_interp_frames,
                        decode_chunk_size=args.validation_decode_chunk_size,
                        num_inference_steps=args.validation_denoise_steps,
                    )
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        logger.warning("OOM during validation for clip %s, skipping.", clip["name"])
                        torch.cuda.empty_cache()
                        continue
                    raise

                merged = np.concatenate([pipe_out.image, pipe_out.disparity_colored], axis=2)
                base_path = os.path.join(validation_dir, f"step_{global_step}_{clip['name']}")
                img_utils.write_video(base_path + "_input.mp4", pipe_out.image, fps=args.original_fps)
                img_utils.write_video(base_path + "_vis.mp4", merged, fps=args.original_fps)
                np.save(base_path + "_disparity.npy", pipe_out.disparity.astype(np.float32))

    validation_pipe.unet.to("cpu")
    validation_pipe.unet_interp.train()
    accelerator.wait_for_everyone()


def save_final_artifacts(accelerator, args, vae, scheduler, fixed_keyframe_unet, unet_interp):
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return

    unwrapped_unet_interp = accelerator.unwrap_model(unet_interp)

    interp_dir = os.path.join(args.output_dir, "unet_interp")
    os.makedirs(interp_dir, exist_ok=True)
    unwrapped_unet_interp.save_pretrained(interp_dir)

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    vae.save_pretrained(os.path.join(final_dir, "vae"))
    scheduler.save_pretrained(os.path.join(final_dir, "scheduler"))
    fixed_keyframe_unet.save_pretrained(os.path.join(final_dir, "unet"))
    unwrapped_unet_interp.save_pretrained(os.path.join(final_dir, "unet_interp"))


def parse_args():
    parser = argparse.ArgumentParser(description="Second-stage unet_interp finetuning for DepthAnyVideo.")
    parser.add_argument(
        "--model_base",
        type=str,
        default="sft_pano_dav_data1/20260327-154714/final_step_20000",
    )
    parser.add_argument(
        "--keyframe_model_base",
        type=str,
        default="sft_pano_dav_data1/20260327-154714/final_step_20000",
    )
    parser.add_argument(
        "--interp_init_mode",
        type=str,
        default="bundle_interp",
        choices=["bundle_interp", "bundle_unet"],
    )
    parser.add_argument("--json_root", type=str, default="/workspace1/songcx/dataset/pvdepth")
    parser.add_argument("--h5_data_root", type=str, default="/workspace/songcx/dataset/pvdepth_h5")
    parser.add_argument("--train_jsons", nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, default="./sft_pano_dav_interp_data1")
    parser.add_argument("--num_frames", type=int, default=6)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--original_fps", type=int, default=20)
    parser.add_argument("--min_fps", type=int, default=1)
    parser.add_argument("--max_fps", type=int, default=20)
    parser.add_argument("--per_gpu_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=20)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--no_validation", action="store_true")
    parser.add_argument("--validation_steps", type=int, default=1000)
    parser.add_argument("--num_validation_images", type=int, default=1)
    parser.add_argument(
        "--validation_json",
        type=str,
        default="/workspace1/songcx/dataset/pvdepth/test_benchmark/setting_dynamic_fps02_len50.json",
    )
    parser.add_argument("--validation_denoise_steps", type=int, default=3)
    parser.add_argument("--validation_decode_chunk_size", type=int, default=16)
    parser.add_argument("--validation_num_frames", type=int, default=32)
    parser.add_argument("--validation_num_interp_frames", type=int, default=16)
    parser.add_argument("--validation_num_overlap_frames", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--vae_encode_chunk_size", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    original_output_dir = args.output_dir
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )

    if args.resume_from_checkpoint:
        resume_path = resolve_resume_path(original_output_dir, args.resume_from_checkpoint)
        if resume_path is not None:
            args.resume_from_checkpoint = resume_path
            args.output_dir = str(Path(resume_path).parent)
            if accelerator.is_main_process:
                print(f"--- Resuming training in existing directory: {args.output_dir} ---")
        else:
            args.resume_from_checkpoint = None

    if not args.resume_from_checkpoint:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S") if accelerator.is_main_process else None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            objects_to_broadcast = [timestamp]
            torch.distributed.broadcast_object_list(objects_to_broadcast, src=0)
            timestamp = objects_to_broadcast[0]
        args.output_dir = os.path.join(original_output_dir, timestamp)
        if accelerator.is_main_process:
            print(f"--- Starting new run, saving to: {args.output_dir} ---")

    accelerator.wait_for_everyone()
    logging_dir = os.path.join(args.output_dir, "logs")
    accelerator.project_configuration = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=logging_dir,
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(logging_dir, exist_ok=True)

    check_runtime_versions()

    from dav.models import UNetSpatioTemporalRopeConditionModel
    from diffusers import AutoencoderKLTemporalDecoder, FlowMatchEulerDiscreteScheduler
    from diffusers.utils.import_utils import is_xformers_available

    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    vae = AutoencoderKLTemporalDecoder.from_pretrained(args.model_base, subfolder="vae")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_base, subfolder="scheduler")
    fixed_keyframe_unet = UNetSpatioTemporalRopeConditionModel.from_pretrained(
        args.keyframe_model_base, subfolder="unet"
    )
    unet_interp = initialize_interp_model(args.model_base, args.interp_init_mode, UNetSpatioTemporalRopeConditionModel)

    vae.requires_grad_(False)
    fixed_keyframe_unet.requires_grad_(False)
    unet_interp.requires_grad_(True)

    trainable_params = 0
    frozen_params = 0
    for name, param in unet_interp.named_parameters():
        if "temporal" in name:
            param.requires_grad = False
            frozen_params += param.numel()
        else:
            param.requires_grad = True
            trainable_params += param.numel()

    logger.info("Trainable interp params: %s", trainable_params)
    logger.info("Frozen temporal interp params: %s", frozen_params)

    if args.gradient_checkpointing:
        unet_interp.enable_gradient_checkpointing()

    if args.enable_xformers_memory_efficient_attention:
        if not is_xformers_available():
            raise ValueError("xformers is not installed but --enable_xformers_memory_efficient_attention was set.")
        unet_interp.enable_xformers_memory_efficient_attention()

    vae.to(accelerator.device, dtype=weight_dtype)
    fixed_keyframe_unet.to("cpu")
    fixed_keyframe_unet.eval()
    unet_interp.to(accelerator.device, dtype=weight_dtype)
    vae.eval()

    train_dataset = H5PanoramicVideoDataset(
        train_jsons=args.train_jsons,
        json_root=args.json_root,
        h5_root=args.h5_data_root,
        resolution=(args.width, args.height),
        clip_len=args.num_frames,
        original_fps=args.original_fps,
        target_fps_range=(args.min_fps, args.max_fps),
        use_absolute_position_ids=False,
    )

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.per_gpu_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    params_to_optimize = [param for param in unet_interp.parameters() if param.requires_grad]
    use_deepspeed_optimizer = (
        accelerator.state.deepspeed_plugin is not None
        and "optimizer" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    use_deepspeed_scheduler = (
        accelerator.state.deepspeed_plugin is not None
        and "scheduler" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    optimizer = build_optimizer(args, params_to_optimize, use_deepspeed_optimizer)

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if use_deepspeed_scheduler:
        lr_scheduler = DummyScheduler(
            name=args.lr_scheduler,
            optimizer=optimizer,
            total_num_steps=args.max_train_steps * accelerator.num_processes,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        )
    else:
        lr_scheduler = get_scheduler(
            args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
            num_training_steps=args.max_train_steps * accelerator.num_processes,
        )

    unet_interp, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet_interp, optimizer, train_dataloader, lr_scheduler
    )

    validation_pipe = None
    cached_val_clips = []
    if accelerator.is_main_process and not args.no_validation:
        validation_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_base, subfolder="scheduler")
        validation_pipe = DAVPipeline(
            vae=vae,
            unet=fixed_keyframe_unet,
            unet_interp=accelerator.unwrap_model(unet_interp),
            scheduler=validation_scheduler,
        )
        cached_val_clips = load_and_cache_validation_clips(
            json_path=args.validation_json,
            data_root=args.json_root,
            width=args.width,
            height=args.height,
            num_clips=args.num_validation_images,
        )

    global_step = 0
    first_epoch = 0

    resume_path = args.resume_from_checkpoint
    if resume_path is not None:
        accelerator.print(f"Resuming from checkpoint: {resume_path}")
        accelerator.load_state(resume_path)
        checkpoint_name = os.path.basename(resume_path.rstrip("/"))
        if checkpoint_name.startswith("checkpoint-"):
            global_step = int(checkpoint_name.split("-")[-1])
            first_epoch = global_step // max(1, num_update_steps_per_epoch)

    progress_bar = range(global_step, args.max_train_steps)
    if accelerator.is_local_main_process:
        from tqdm.auto import tqdm

        progress_bar = tqdm(progress_bar, total=args.max_train_steps, initial=global_step, desc="Steps")

    running_loss = 0.0
    for epoch in range(first_epoch, args.num_train_epochs):
        unet_interp.train()
        for _, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet_interp):
                video = batch["video"].to(accelerator.device, dtype=weight_dtype, non_blocking=True)
                depth = batch["depth"].to(accelerator.device, dtype=weight_dtype, non_blocking=True)

                video = video * 2.0 - 1.0
                depth = depth * 2.0 - 1.0

                with torch.no_grad():
                    rgb_latents = encode_to_latents(video, vae, args.vae_encode_chunk_size)
                    depth_latents = encode_to_latents(depth, vae, args.vae_encode_chunk_size)
                    masked_depth_latents, mask = build_interp_condition(depth_latents)

                bsz = depth_latents.shape[0]
                timestep_indices = torch.randint(
                    0,
                    scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=accelerator.device,
                )
                timesteps = scheduler.timesteps[timestep_indices.cpu()].to(device=accelerator.device)

                noise = torch.randn_like(depth_latents)
                noisy_depth_latents = scheduler.scale_noise(depth_latents, timesteps, noise)
                latent_model_input = torch.cat(
                    [noisy_depth_latents, rgb_latents, masked_depth_latents, mask],
                    dim=2,
                )

                image_embeddings = torch.zeros(
                    (bsz, 1, 1024),
                    device=accelerator.device,
                    dtype=latent_model_input.dtype,
                )

                model_pred = unet_interp(
                    latent_model_input,
                    timesteps,
                    encoder_hidden_states=image_embeddings,
                ).sample

                target = noise - depth_latents
                loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="mean")
                running_loss += loss.detach().item() / args.gradient_accumulation_steps

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        [param for param in unet_interp.parameters() if param.requires_grad],
                        args.max_grad_norm,
                    )
                if accelerator.state.deepspeed_plugin is None:
                    optimizer.step()
                lr_scheduler.step()
                if accelerator.state.deepspeed_plugin is None:
                    optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if accelerator.is_local_main_process:
                    progress_bar.update(1)
                if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    accelerator.print(
                        f"step={global_step} loss={running_loss:.6f} lr={lr_scheduler.get_last_lr()[0]:.2e}"
                    )
                    running_loss = 0.0

                if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0:
                    checkpoint_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(checkpoint_path)
                    if accelerator.is_main_process:
                        trim_checkpoints(args.output_dir, args.checkpoints_total_limit)
                        maybe_promote_checkpoint_to_milestone(
                            output_dir=args.output_dir,
                            checkpoint_path=checkpoint_path,
                            global_step=global_step,
                        )

                should_run_validation = global_step == 1 or (
                    args.validation_steps > 0 and global_step % args.validation_steps == 0
                )
                if should_run_validation:
                    run_validation(
                        accelerator=accelerator,
                        args=args,
                        validation_pipe=validation_pipe,
                        fixed_keyframe_unet=fixed_keyframe_unet,
                        unet_interp=unet_interp,
                        global_step=global_step,
                        cached_val_clips=cached_val_clips,
                        weight_dtype=weight_dtype,
                    )

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    save_final_artifacts(
        accelerator=accelerator,
        args=args,
        vae=vae,
        scheduler=scheduler,
        fixed_keyframe_unet=fixed_keyframe_unet,
        unet_interp=unet_interp,
    )


if __name__ == "__main__":
    main()
