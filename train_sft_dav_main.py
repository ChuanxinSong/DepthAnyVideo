#!/usr/bin/env python
import argparse
import bisect
import contextlib
import cv2
import json
import logging
import math
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import diffusers
import h5py
import numpy as np
import torch
import torchvision.transforms.functional as TF
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DummyOptim, DummyScheduler, ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader, Dataset, RandomSampler

from dav.pipelines import DAVPipeline
from dav.utils import img_utils


logger = get_logger(__name__, log_level="INFO")


def _parse_version_prefix(version_str):
    numeric = version_str.split("+")[0]
    parts = numeric.split(".")
    major = int(parts[0]) if len(parts) > 0 else 0
    minor = int(parts[1]) if len(parts) > 1 else 0
    return major, minor


def check_runtime_versions():
    torch_version = torch.__version__
    diffusers_version = diffusers.__version__
    logger.info("torch=%s diffusers=%s", torch_version, diffusers_version)

    if (
        not hasattr(torch, "float8_e4m3fn")
        and _parse_version_prefix(diffusers_version) >= (0, 33)
    ):
        raise RuntimeError(
            "The current environment is incompatible with this repo's DAV model import path. "
            "Detected diffusers>=0.33 with a torch build that lacks float8 support. "
            "Use the repo requirements instead, e.g. torch==2.4.0 and diffusers==0.30.3."
        )

    if _parse_version_prefix(torch_version) != (2, 4) or _parse_version_prefix(diffusers_version) != (0, 30):
        logger.warning(
            "This script was written against the repo requirements (torch==2.4.x, diffusers==0.30.x). "
            "Other versions may still work, but they are not the baseline configuration."
        )


class H5PanoramicVideoDataset(Dataset):
    def __init__(
        self,
        train_jsons,
        json_root,
        h5_root,
        resolution,
        clip_len,
        original_fps,
        target_fps_range,
        excluded_towns=None,
        use_absolute_position_ids=True,
    ):
        self.json_root = json_root
        self.h5_root = h5_root
        self.resolution = resolution
        self.clip_len = clip_len
        self.original_fps = original_fps
        self.target_fps_range = target_fps_range
        self.use_absolute_position_ids = use_absolute_position_ids
        self.excluded_towns = set(excluded_towns or ["town02", "town10", "town15"])

        self.clips = []
        self.cumulative_lengths = [0]
        total_frames = 0

        logger.info("Initializing H5 dataset from %s", json_root)
        for json_name in train_jsons:
            json_path = os.path.join(json_root, json_name)
            json_basename = os.path.splitext(os.path.basename(json_name))[0]

            if not os.path.exists(json_path):
                logger.warning("Skip missing json file: %s", json_path)
                continue

            with open(json_path, "r", encoding="utf-8") as handle:
                json_data = json.load(handle)

            for town, town_paths in json_data.items():
                if town in self.excluded_towns:
                    continue

                for path_name, clips_in_path in town_paths.items():
                    for clip_name, frames in clips_in_path.items():
                        clip_actual_len = len(frames)
                        if clip_actual_len < self.clip_len:
                            continue

                        h5_filename = f"{town}_{path_name}_{clip_name}.h5"
                        h5_path = os.path.join(self.h5_root, json_basename, h5_filename)
                        if not os.path.exists(h5_path):
                            continue

                        self.clips.append((h5_path, clip_actual_len))
                        total_frames += clip_actual_len
                        self.cumulative_lengths.append(total_frames)

        self.total_frames = total_frames
        if not self.clips:
            raise ValueError(
                f"No valid H5 clips found. json_root={json_root}, h5_root={h5_root}, train_jsons={train_jsons}"
            )

        logger.info("Loaded %s clips with %s total frames", len(self.clips), self.total_frames)

    def __len__(self):
        return self.total_frames

    def _find_clip_index(self, idx):
        return bisect.bisect_right(self.cumulative_lengths, idx) - 1

    def __getitem__(self, idx):
        clip_index = self._find_clip_index(idx)
        h5_path, clip_actual_len = self.clips[clip_index]

        target_fps = random.randint(self.target_fps_range[0], self.target_fps_range[1])
        frame_skip = max(1, round(self.original_fps / target_fps))

        required_len = (self.clip_len - 1) * frame_skip + 1
        if required_len > clip_actual_len:
            frame_skip = max(1, math.floor((clip_actual_len - 1) / (self.clip_len - 1)))
            target_fps = max(1, round(self.original_fps / frame_skip))

        max_start_idx = clip_actual_len - (self.clip_len - 1) * frame_skip - 1
        start_index = random.randint(0, max_start_idx)
        actual_indices = [start_index + i * frame_skip for i in range(self.clip_len)]

        with h5py.File(h5_path, "r") as handle:
            rgb_data = handle["rgb"][actual_indices, ...]
            depth_data = handle["depth"][actual_indices, ...]

        video = torch.from_numpy(rgb_data).float().permute(0, 3, 1, 2) / 255.0
        video = TF.resize(video, size=(self.resolution[1], self.resolution[0]), antialias=True)

        raw_depth = torch.from_numpy(depth_data).float().permute(0, 3, 1, 2)
        raw_depth = TF.resize(
            raw_depth,
            size=(self.resolution[1], self.resolution[0]),
            interpolation=TF.InterpolationMode.NEAREST,
        )

        disparity = 1.0 / (raw_depth + 1e-6)
        disparity_min = disparity.min()
        disparity_max = disparity.max()
        if disparity_max > disparity_min:
            disparity = (disparity - disparity_min) / (disparity_max - disparity_min + 1e-6)
        else:
            disparity = torch.zeros_like(disparity)

        depth = disparity.repeat(1, 3, 1, 1)
        if self.use_absolute_position_ids:
            position_ids = torch.tensor(actual_indices, dtype=torch.long)
        else:
            position_ids = torch.arange(self.clip_len, dtype=torch.long)

        return {
            "video": video,
            "depth": depth,
            "position_ids": position_ids,
            "target_fps": torch.tensor(float(target_fps), dtype=torch.float32),
        }


def encode_to_latents(frames, vae, chunk_size):
    batch_size, num_frames = frames.shape[:2]
    flat_frames = frames.reshape(batch_size * num_frames, *frames.shape[2:])
    latent_chunks = []

    for start in range(0, flat_frames.shape[0], chunk_size):
        chunk = flat_frames[start : start + chunk_size].to(dtype=vae.dtype)
        latents = vae.encode(chunk).latent_dist.mode()
        latent_chunks.append(latents)

    latents = torch.cat(latent_chunks, dim=0)
    latents = latents.reshape(batch_size, num_frames, *latents.shape[1:])
    return latents * vae.config.scaling_factor


def resolve_resume_path(output_dir, resume_from_checkpoint):
    if not resume_from_checkpoint:
        return None

    if resume_from_checkpoint == "latest":
        output_path = Path(output_dir)
        candidates = sorted(
            [p for p in output_path.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        return str(candidates[-1]) if candidates else None

    return resume_from_checkpoint


def build_optimizer(args, params_to_optimize, use_deepspeed_optimizer):
    if use_deepspeed_optimizer:
        return DummyOptim(
            params_to_optimize,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )

    return torch.optim.AdamW(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )


def _extract_validation_clips_from_json(json_path, num_clips):
    if not os.path.exists(json_path):
        logger.warning("Validation JSON not found: %s", json_path)
        return []

    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    clips = []
    if isinstance(data, dict):
        for town_name, paths_dict in data.items():
            for path_name, clips_dict in paths_dict.items():
                for clip_name, frames in clips_dict.items():
                    clips.append(
                        {
                            "name": clip_name,
                            "frames": frames,
                            "town": town_name,
                            "path": path_name,
                        }
                    )
                    if len(clips) >= num_clips:
                        return clips
    elif isinstance(data, list):
        for item in data[:num_clips]:
            clips.append(
                {
                    "name": item.get("source_clip", f"clip_{len(clips):04d}"),
                    "frames": item.get("frames", []),
                    "town": "",
                    "path": "",
                }
            )
    else:
        logger.warning("Unsupported validation JSON structure: %s", json_path)

    return clips


def load_and_cache_validation_clips(json_path, data_root, width, height, num_clips):
    logger.info("Loading validation clips from %s", json_path)
    clips_meta = _extract_validation_clips_from_json(json_path, num_clips)
    cached = []

    for clip_meta in clips_meta:
        frames_np = []
        for frame_info in clip_meta["frames"]:
            rgb_path = frame_info.get("rgb_path")
            if rgb_path is None:
                continue
            full_path = os.path.join(data_root, rgb_path)
            image_bgr = cv2.imread(full_path)
            if image_bgr is None:
                logger.warning("Skip missing validation frame: %s", full_path)
                frames_np = []
                break
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_rgb = cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_LANCZOS4)
            frames_np.append(image_rgb)

        if not frames_np:
            continue

        frames_np = np.stack(frames_np, axis=0)
        cached.append(
            {
                "name": clip_meta["name"],
                "frames_np": frames_np,
            }
        )

    logger.info("Cached %s validation clips", len(cached))
    return cached


def run_validation(accelerator, args, validation_pipe, unet, global_step, cached_val_clips, weight_dtype):
    accelerator.wait_for_everyone()
    if args.no_validation or not cached_val_clips:
        accelerator.wait_for_everyone()
        return

    if not accelerator.is_main_process:
        accelerator.wait_for_everyone()
        return

    logger.info("Running validation at step %s on %s clip(s)", global_step, len(cached_val_clips))
    validation_pipe.unet = accelerator.unwrap_model(unet)
    validation_pipe.unet.eval()
    validation_pipe.unet_interp.to(accelerator.device, dtype=weight_dtype)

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

    validation_pipe.vae.to(accelerator.device, dtype=weight_dtype)
    validation_pipe.unet_interp.to("cpu")
    validation_pipe.unet.train()
    accelerator.wait_for_everyone()


def save_final_artifacts(accelerator, args, vae, scheduler, unet, unet_interp):
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return

    unwrapped_unet = accelerator.unwrap_model(unet)

    unet_dir = os.path.join(args.output_dir, "unet")
    os.makedirs(unet_dir, exist_ok=True)
    unwrapped_unet.save_pretrained(unet_dir)

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    vae.save_pretrained(os.path.join(final_dir, "vae"))
    scheduler.save_pretrained(os.path.join(final_dir, "scheduler"))
    unwrapped_unet.save_pretrained(os.path.join(final_dir, "unet"))
    unet_interp.save_pretrained(os.path.join(final_dir, "unet_interp"))


def trim_checkpoints(output_dir, checkpoints_total_limit):
    if checkpoints_total_limit is None or checkpoints_total_limit <= 0:
        return

    checkpoint_dirs = [
        os.path.join(output_dir, name)
        for name in os.listdir(output_dir)
        if name.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, name))
    ]
    checkpoint_dirs = sorted(checkpoint_dirs, key=lambda path: int(path.split("-")[-1]))

    if len(checkpoint_dirs) <= checkpoints_total_limit:
        return

    for stale_path in checkpoint_dirs[: len(checkpoint_dirs) - checkpoints_total_limit]:
        shutil.rmtree(stale_path, ignore_errors=True)


def maybe_promote_checkpoint_to_milestone(output_dir, checkpoint_path, global_step):
    if not (global_step > 10000 and global_step % 20000 == 0):
        return

    if not os.path.exists(checkpoint_path):
        logger.warning("Tried to promote %s, but it does not exist.", checkpoint_path)
        return

    milestone_path = os.path.join(output_dir, f"milestone-{global_step}")
    try:
        if os.path.exists(milestone_path):
            shutil.rmtree(milestone_path)
            logger.info("Removed existing milestone %s before replacement.", milestone_path)
        os.rename(checkpoint_path, milestone_path)
        logger.info("Promoted checkpoint %s to permanent milestone %s.", checkpoint_path, milestone_path)
    except OSError as exc:
        logger.warning("Could not rename %s to %s: %s", checkpoint_path, milestone_path, exc)


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal main-UNet finetuning for DepthAnyVideo.")
    parser.add_argument("--model_base", type=str, default="hhyangcs/depth-any-video")
    parser.add_argument("--json_root", type=str, default="/workspace1/songcx/dataset/pvdepth")
    parser.add_argument("--h5_data_root", type=str, default="/workspace/songcx/dataset/pvdepth_h5")
    parser.add_argument("--train_jsons", nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, default="./sft_pano_dav_data1")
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
    parser.add_argument("--continuous_position_ids", action="store_true")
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
    unet = UNetSpatioTemporalRopeConditionModel.from_pretrained(args.model_base, subfolder="unet")
    unet_interp = UNetSpatioTemporalRopeConditionModel.from_pretrained(args.model_base, subfolder="unet_interp")

    vae.requires_grad_(False)
    unet_interp.requires_grad_(False)
    unet.requires_grad_(True)

    trainable_params = 0
    frozen_params = 0
    for name, param in unet.named_parameters():
        if "temporal" in name:
            param.requires_grad = False
            frozen_params += param.numel()
        else:
            param.requires_grad = True
            trainable_params += param.numel()

    logger.info("Trainable params: %s", trainable_params)
    logger.info("Frozen temporal params: %s", frozen_params)

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    if args.enable_xformers_memory_efficient_attention:
        if not is_xformers_available():
            raise ValueError("xformers is not installed but --enable_xformers_memory_efficient_attention was set.")
        unet.enable_xformers_memory_efficient_attention()

    vae.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)
    unet_interp.to("cpu")
    unet_interp.eval()
    vae.eval()

    train_dataset = H5PanoramicVideoDataset(
        train_jsons=args.train_jsons,
        json_root=args.json_root,
        h5_root=args.h5_data_root,
        resolution=(args.width, args.height),
        clip_len=args.num_frames,
        original_fps=args.original_fps,
        target_fps_range=(args.min_fps, args.max_fps),
        use_absolute_position_ids=not args.continuous_position_ids,
    )

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.per_gpu_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    params_to_optimize = [param for param in unet.parameters() if param.requires_grad]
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

    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )

    validation_pipe = None
    cached_val_clips = []
    if accelerator.is_main_process and not args.no_validation:
        validation_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_base, subfolder="scheduler")
        validation_pipe = DAVPipeline(
            vae=vae,
            unet=accelerator.unwrap_model(unet),
            unet_interp=unet_interp,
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
        unet.train()
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                video = batch["video"].to(accelerator.device, dtype=weight_dtype, non_blocking=True)
                depth = batch["depth"].to(accelerator.device, dtype=weight_dtype, non_blocking=True)
                position_ids = batch["position_ids"].to(accelerator.device, non_blocking=True)

                video = video * 2.0 - 1.0
                depth = depth * 2.0 - 1.0

                with torch.no_grad():
                    rgb_latents = encode_to_latents(video, vae, args.vae_encode_chunk_size)
                    depth_latents = encode_to_latents(depth, vae, args.vae_encode_chunk_size)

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
                latent_model_input = torch.cat([noisy_depth_latents, rgb_latents], dim=2)

                image_embeddings = torch.zeros(
                    (bsz, 1, 1024),
                    device=accelerator.device,
                    dtype=latent_model_input.dtype,
                )

                model_pred = unet(
                    latent_model_input,
                    timesteps,
                    encoder_hidden_states=image_embeddings,
                    position_ids=position_ids,
                ).sample

                target = noise - depth_latents
                loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="mean")
                running_loss += loss.detach().item() / args.gradient_accumulation_steps

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        [param for param in unet.parameters() if param.requires_grad],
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
                        unet=unet,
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
        unet=unet,
        unet_interp=unet_interp,
    )


if __name__ == "__main__":
    main()
