import torch
import tqdm
import numpy as np

from .dav_pipeline import DAVPipeline, DAVOutput, colorize_depth


class DAVPipelineTown0210(DAVPipeline):
    def _build_position_ids(self, batch_size, num_frames, device):
        return torch.arange(num_frames, device=device, dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)

    def __call__(
        self,
        image,
        num_frames,
        num_overlap_frames,
        num_interp_frames,
        decode_chunk_size,
        num_inference_steps,
        inference_mode="two_stage",
    ):
        if inference_mode not in {"single", "two_stage"}:
            raise ValueError(f"Unsupported inference_mode: {inference_mode}")

        model_dtype = next(self.unet.parameters()).dtype
        self.vae.to(dtype=model_dtype)

        image = image.unsqueeze(0)
        batch_size, total_frames = image.shape[:2]
        rgb = image * 2 - 1

        if inference_mode == "single":
            position_ids = self._build_position_ids(batch_size, total_frames, rgb.device)
            depth_latent = self.single_infer(
                rgb,
                position_ids=position_ids,
                num_inference_steps=num_inference_steps,
            )
        else:
            if self.unet_interp is None:
                raise ValueError("two_stage inference requires unet_interp to be loaded.")

            if total_frames <= num_frames or total_frames <= num_interp_frames + 2 - num_overlap_frames:
                depth_latent = self.single_infer(
                    rgb, num_inference_steps=num_inference_steps
                )
            else:
                key_frame_indices = []
                for i in range(0, total_frames, num_interp_frames + 2 - num_overlap_frames):
                    if (
                        i + num_interp_frames + 1 >= total_frames
                        or len(key_frame_indices) >= num_frames
                    ):
                        key_frame_indices.append(total_frames - num_interp_frames - 2)
                        key_frame_indices.append(total_frames - 1)
                        break
                    key_frame_indices.append(i)
                    key_frame_indices.append(i + num_interp_frames + 1)
                    if i + num_interp_frames + 1 == total_frames - 1:
                        break

                key_frame_indices = torch.tensor(key_frame_indices, device=rgb.device)
                sorted_key_frame_indices, origin_indices = torch.sort(key_frame_indices)
                key_rgb = rgb[:, sorted_key_frame_indices]
                key_depth_latent = self.single_infer(
                    key_rgb,
                    sorted_key_frame_indices.unsqueeze(0).repeat(batch_size, 1),
                    num_inference_steps=num_inference_steps,
                )
                key_depth_latent = key_depth_latent[:, origin_indices]

                pre_latent = None
                for i in tqdm.tqdm(range(0, len(key_frame_indices), 2)):
                    frame1 = key_depth_latent[:, i]
                    frame2 = key_depth_latent[:, i + 1]
                    masked_depth_latent = torch.zeros(
                        (
                            batch_size,
                            key_frame_indices[i + 1] - key_frame_indices[i] + 1,
                            *key_depth_latent.shape[2:],
                        )
                    ).to(key_depth_latent)
                    masked_depth_latent[:, 0] = frame1
                    masked_depth_latent[:, -1] = frame2

                    mask = torch.zeros_like(masked_depth_latent)
                    mask[:, [0, -1]] = 1.0

                    latent = self.single_interp_infer(
                        rgb[:, key_frame_indices[i] : key_frame_indices[i + 1] + 1],
                        masked_depth_latent,
                        mask,
                        num_inference_steps=num_inference_steps,
                    )

                    if pre_latent is not None:
                        overlap_a = pre_latent[:, key_frame_indices[i] :]
                        overlap_b = latent[:, : pre_latent.shape[1] - key_frame_indices[i]]
                        assert overlap_a.shape[1] == overlap_b.shape[1]
                        ratio = (
                            torch.linspace(0, 1, overlap_a.shape[1]).to(overlap_a).view(1, -1, 1, 1, 1)
                        )
                        overlap = overlap_a * (1 - ratio) + overlap_b * ratio
                        pre_latent[:, key_frame_indices[i] :] = overlap
                        pre_latent = torch.cat(
                            [pre_latent, latent[:, pre_latent.shape[1] - key_frame_indices[i] :]],
                            dim=1,
                        )
                    else:
                        pre_latent = latent

                depth_latent = pre_latent
                assert depth_latent.shape[1] == image.shape[1]

        disparity = self.decode(depth_latent, decode_chunk_size=decode_chunk_size)
        disparity = disparity.mean(dim=2, keepdim=False)
        disparity = torch.clamp(disparity * 0.5 + 0.5, 0.0, 1.0)

        disparity = disparity.squeeze(0)
        min_disp, max_disp = disparity.min(), disparity.max()
        disparity_colored = torch.clamp((max_disp - disparity) / (max_disp - min_disp), 0.0, 1.0)
        disparity_colored = colorize_depth(disparity_colored.cpu().numpy())
        disparity_colored = (disparity_colored * 255).astype(np.uint8)
        image = image.squeeze(0).permute(0, 2, 3, 1).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        disparity = disparity.cpu().numpy()

        return DAVOutput(
            disparity=disparity,
            disparity_colored=disparity_colored,
            image=image,
        )
