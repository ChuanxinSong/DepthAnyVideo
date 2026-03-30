#!/usr/bin/env python
import argparse
import importlib.util
import os
import shutil
from pathlib import Path

import diffusers
import torch
from safetensors.torch import load_file as load_safetensors


def _parse_version_prefix(version_str):
    numeric = version_str.split("+")[0]
    parts = numeric.split(".")
    major = int(parts[0]) if len(parts) > 0 else 0
    minor = int(parts[1]) if len(parts) > 1 else 0
    return major, minor


def check_runtime_versions():
    if (
        not hasattr(torch, "float8_e4m3fn")
        and _parse_version_prefix(diffusers.__version__) >= (0, 33)
    ):
        raise RuntimeError(
            "The current environment is incompatible with this repo's DAV model import path. "
            "Use the repo requirements instead, e.g. torch==2.4.0 and diffusers==0.30.3."
        )


def load_zero_to_fp32_module(checkpoint_dir):
    helper_path = os.path.join(checkpoint_dir, "zero_to_fp32.py")
    if not os.path.exists(helper_path):
        return None

    spec = importlib.util.spec_from_file_location("dav_zero_to_fp32", helper_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_state_dict_from_checkpoint(checkpoint_dir):
    zero_to_fp32 = load_zero_to_fp32_module(checkpoint_dir)
    if zero_to_fp32 is not None:
        return zero_to_fp32.get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir)

    safetensors_path = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.exists(safetensors_path):
        return load_safetensors(safetensors_path, device="cpu")

    pytorch_bin_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
    if os.path.exists(pytorch_bin_path):
        return torch.load(pytorch_bin_path, map_location="cpu")

    raise FileNotFoundError(
        "Could not find a supported checkpoint format under "
        f"{checkpoint_dir}. Expected one of: zero_to_fp32.py, model.safetensors, pytorch_model.bin"
    )


def normalize_state_dict_keys(state_dict):
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            normalized[key[len("module.") :]] = value
        else:
            normalized[key] = value
    return normalized


def infer_default_output_dir(checkpoint_dir, target_subfolder):
    checkpoint_path = Path(checkpoint_dir.rstrip("/"))
    checkpoint_name = checkpoint_path.name
    parent_dir = checkpoint_path.parent

    step_suffix = checkpoint_name.split("-")[-1] if "-" in checkpoint_name else checkpoint_name
    return str(parent_dir / f"{target_subfolder}_step_{step_suffix}")


def export_full_bundle(model_base, exported_model_dir, bundle_output_dir, target_subfolder):
    from diffusers import AutoencoderKLTemporalDecoder, FlowMatchEulerDiscreteScheduler
    from dav.models import UNetSpatioTemporalRopeConditionModel

    os.makedirs(bundle_output_dir, exist_ok=True)

    vae = AutoencoderKLTemporalDecoder.from_pretrained(model_base, subfolder="vae")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_base, subfolder="scheduler")
    unet = UNetSpatioTemporalRopeConditionModel.from_pretrained(model_base, subfolder="unet")
    unet_interp = UNetSpatioTemporalRopeConditionModel.from_pretrained(model_base, subfolder="unet_interp")

    vae.save_pretrained(os.path.join(bundle_output_dir, "vae"))
    scheduler.save_pretrained(os.path.join(bundle_output_dir, "scheduler"))
    unet_interp.save_pretrained(os.path.join(bundle_output_dir, "unet_interp"))
    unet.save_pretrained(os.path.join(bundle_output_dir, "unet"))

    target_model_dir = os.path.join(bundle_output_dir, target_subfolder)
    if os.path.exists(target_model_dir):
        shutil.rmtree(target_model_dir)
    shutil.copytree(exported_model_dir, target_model_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Export DAV UNet weights from a training checkpoint.")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Path like .../checkpoint-4500")
    parser.add_argument("--model_base", type=str, default="hhyangcs/depth-any-video")
    parser.add_argument(
        "--target_subfolder",
        type=str,
        default="unet",
        choices=["unet", "unet_interp"],
        help="Which model inside model_base this checkpoint should be loaded into/exported as.",
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Output dir for save_pretrained-formatted model")
    parser.add_argument(
        "--bundle_output_dir",
        type=str,
        default=None,
        help="Optional output dir for a full inference bundle containing vae/scheduler/unet/unet_interp.",
    )
    parser.add_argument("--allow_partial", action="store_true", help="Allow missing/unexpected keys when loading")
    return parser.parse_args()


def main():
    args = parse_args()
    check_runtime_versions()

    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    output_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else os.path.abspath(infer_default_output_dir(checkpoint_dir, args.target_subfolder))
    )

    fp32_state_dict = load_state_dict_from_checkpoint(checkpoint_dir)
    fp32_state_dict = normalize_state_dict_keys(fp32_state_dict)

    from dav.models import UNetSpatioTemporalRopeConditionModel

    model = UNetSpatioTemporalRopeConditionModel.from_pretrained(args.model_base, subfolder=args.target_subfolder)
    load_result = model.load_state_dict(fp32_state_dict, strict=not args.allow_partial)

    if args.allow_partial:
        print(f"Missing keys: {len(load_result.missing_keys)}")
        print(f"Unexpected keys: {len(load_result.unexpected_keys)}")
    else:
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                f"Unexpected partial load. Missing={load_result.missing_keys}, Unexpected={load_result.unexpected_keys}"
            )

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    print(f"Exported {args.target_subfolder} to: {output_dir}")

    if args.bundle_output_dir:
        bundle_output_dir = os.path.abspath(args.bundle_output_dir)
        export_full_bundle(args.model_base, output_dir, bundle_output_dir, args.target_subfolder)
        print(f"Exported full inference bundle to: {bundle_output_dir}")


if __name__ == "__main__":
    main()
