# import inspect
# import math
# from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# import numpy as np
# import PIL
# import PIL.Image
# import torch
# import trimesh
# from diffusers.image_processor import PipelineImageInput
# from diffusers.pipelines.pipeline_utils import DiffusionPipeline
# from diffusers.schedulers import FlowMatchEulerDiscreteScheduler  
# from diffusers.utils import logging
# from diffusers.utils.torch_utils import randn_tensor
# from transformers import (
#     BitImageProcessor,
#     Dinov2Model,
# )
# from ..utils.inference_utils import hierarchical_extract_geometry

# from ..models.autoencoders import TripoSGVAEModel
# from ..models.transformers import PartCrafterDiTModel
# from .pipeline_partcrafter_output import PartCrafterPipelineOutput
# from .pipeline_utils import TransformerDiffusionMixin

# # my experiment code begins here
# import os
# import json
# from datetime import datetime
# from ..my_reward.my_reward import (
#     ULIPReward,
#     OpenShapeReward,
# )

# # my experimen code ends here

# logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
# def retrieve_timesteps(
#     scheduler,
#     num_inference_steps: Optional[int] = None,
#     device: Optional[Union[str, torch.device]] = None,
#     timesteps: Optional[List[int]] = None,
#     sigmas: Optional[List[float]] = None,
#     **kwargs,
# ):
#     """
#     Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
#     custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

#     Args:
#         scheduler (`SchedulerMixin`):
#             The scheduler to get timesteps from.
#         num_inference_steps (`int`):
#             The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
#             must be `None`.
#         device (`str` or `torch.device`, *optional*):
#             The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
#         timesteps (`List[int]`, *optional*):
#             Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
#             `num_inference_steps` and `sigmas` must be `None`.
#         sigmas (`List[float]`, *optional*):
#             Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
#             `num_inference_steps` and `timesteps` must be `None`.

#     Returns:
#         `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
#         second element is the number of inference steps.
#     """
#     if timesteps is not None and sigmas is not None:
#         raise ValueError(
#             "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
#         )
#     if timesteps is not None:
#         accepts_timesteps = "timesteps" in set(
#             inspect.signature(scheduler.set_timesteps).parameters.keys()
#         )
#         if not accepts_timesteps:
#             raise ValueError(
#                 f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
#                 f" timestep schedules. Please check whether you are using the correct scheduler."
#             )
#         scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#         num_inference_steps = len(timesteps)
#     elif sigmas is not None:
#         accept_sigmas = "sigmas" in set(
#             inspect.signature(scheduler.set_timesteps).parameters.keys()
#         )
#         if not accept_sigmas:
#             raise ValueError(
#                 f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
#                 f" sigmas schedules. Please check whether you are using the correct scheduler."
#             )
#         scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#         num_inference_steps = len(timesteps)
#     else:
#         scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#     return timesteps, num_inference_steps


# class PartCrafterPipeline(DiffusionPipeline, TransformerDiffusionMixin):
#     """
#     Pipeline for image to 3D part-level object generation.       
#     """

#     def __init__(
#         self,   
#         vae: TripoSGVAEModel,
#         transformer: PartCrafterDiTModel,
#         scheduler: FlowMatchEulerDiscreteScheduler,
#         image_encoder_dinov2: Dinov2Model,
#         feature_extractor_dinov2: BitImageProcessor,
#         ulip_model=None, # my experiment code
#         openshape_model=None, # my experiment code
#         # sde_noise=None, # my experiment code
#     ):
#         super().__init__()

#         self.register_modules(
#             vae=vae,
#             transformer=transformer,
#             scheduler=scheduler,
#             image_encoder_dinov2=image_encoder_dinov2,
#             feature_extractor_dinov2=feature_extractor_dinov2,
#         )


#         # my experiment code begins here
        
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
#         # Initialize reward models ONCE
#         self.ulip_reward = (
#             ULIPReward(ulip_model, device=device)
#             if ulip_model is not None
#             else None
#         )
#         self.openshape_reward = (
#             OpenShapeReward(openshape_model, device=device)
#             if openshape_model is not None
#             else None
#         )
#         # my experiment code ends here



#     @property
#     def guidance_scale(self):
#         return self._guidance_scale

#     @property
#     def do_classifier_free_guidance(self):
#         return self._guidance_scale > 1

#     @property
#     def num_timesteps(self):
#         return self._num_timesteps

#     @property
#     def attention_kwargs(self):
#         return self._attention_kwargs

#     @property
#     def interrupt(self):
#         return self._interrupt

#     @property
#     def decode_progressive(self):
#         return self._decode_progressive

#     def encode_image(self, image, device, num_images_per_prompt):
#         dtype = next(self.image_encoder_dinov2.parameters()).dtype

#         if not isinstance(image, torch.Tensor):
#             image = self.feature_extractor_dinov2(image, return_tensors="pt").pixel_values

#         image = image.to(device=device, dtype=dtype)
#         image_embeds = self.image_encoder_dinov2(image).last_hidden_state
#         image_embeds = image_embeds.repeat_interleave(num_images_per_prompt, dim=0)
#         uncond_image_embeds = torch.zeros_like(image_embeds)

#         return image_embeds, uncond_image_embeds

#     def prepare_latents(
#         self,
#         batch_size,
#         num_tokens,
#         num_channels_latents,
#         dtype,
#         device,
#         generator,
#         latents: Optional[torch.Tensor] = None,
#     ):
#         shape = (batch_size, num_tokens, num_channels_latents)

#         if isinstance(generator, list) and len(generator) != batch_size:
#             raise ValueError(
#                 f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
#                 f" size of {batch_size}. Make sure the batch size matches the length of the generators."
#             )

#         noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
#         return noise

#     @torch.no_grad()
#     def __call__(
#         self,
#         image: PipelineImageInput,
#         num_inference_steps: int = 50,
#         num_tokens: int = 2048,
#         timesteps: List[int] = None,
#         guidance_scale: float = 7.0,
#         num_images_per_prompt: int = 1,
#         generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
#         latents: Optional[torch.FloatTensor] = None,
#         attention_kwargs: Optional[Dict[str, Any]] = None,
#         callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
#         callback_on_step_end_tensor_inputs: List[str] = ["latents"],
#         bounds: Union[Tuple[float], List[float], float] = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
#         dense_octree_depth: int = 8, 
#         hierarchical_octree_depth: int = 9,
#         max_num_expanded_coords: int = 1e8,
#         flash_octree_depth: int = 9,
#         use_flash_decoder: bool = True,
#         return_dict: bool = True,
#         sde_noise: Optional[float] = None,   # ⭐ ADD THIS
#         reward_logging: Optional[bool] = False, # my experiment code
#     ):
#         # 1. Define call parameters
#         self._guidance_scale = guidance_scale
#         self._attention_kwargs = attention_kwargs
#         self._interrupt = False
#         self._sde_noise = sde_noise  # my experiment code

#         # 2. Define call parameters
#         if isinstance(image, PIL.Image.Image):
#             batch_size = 1
#         elif isinstance(image, list):
#             batch_size = len(image)
#         elif isinstance(image, torch.Tensor):
#             batch_size = image.shape[0]
#         else:
#             raise ValueError("Invalid input type for image")

#         device = self._execution_device
#         dtype = self.image_encoder_dinov2.dtype

#         # 3. Encode condition
#         image_embeds, negative_image_embeds = self.encode_image(
#             image, device, num_images_per_prompt
#         )

#         if self.do_classifier_free_guidance:
#             image_embeds = torch.cat([negative_image_embeds, image_embeds], dim=0)

#         # 4. Prepare timesteps
#         timesteps, num_inference_steps = retrieve_timesteps(
#             self.scheduler, num_inference_steps, device, timesteps
#         )
#         num_warmup_steps = max(
#             len(timesteps) - num_inference_steps * self.scheduler.order, 0
#         )
#         self._num_timesteps = len(timesteps)

#         # 5. Prepare latent variables
#         num_channels_latents = self.transformer.config.in_channels
#         latents = self.prepare_latents(
#             batch_size * num_images_per_prompt,
#             num_tokens,
#             num_channels_latents,
#             image_embeds.dtype,
#             device,
#             generator,
#             latents,
#         )
        
#         # my experiment code begins here
#         # Prepare reward logging directory
#         if reward_logging:
#             print("Start reward logging setup...", flush=True)
#             reward_dir = "/scratch3/qin017/codebase/2025/PartCrafter/reward_logs" # absolute path termporarily
#             os.makedirs(reward_dir, exist_ok=True)

#             run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
#             reward_log_path = os.path.join(reward_dir, f"reward_{run_id}.json")

#             reward_logs = {
#                 "ulip": [],
#                 "openshape": [],
#             }

#         # a cheap partial decoder for denoising-time reward
#         def decode_to_pointcloud(latents_step, num_points=1024):
#             """
#             Very cheap partial decode for reward only
#             """
#             with torch.no_grad():
#                 pts = torch.randn(
#                     # 1, num_points, 3,
#                     num_points, 3,
#                     device=latents_step.device,
#                     dtype=latents_step.dtype,
#                 )

#                 pts_b = pts.unsqueeze(0)  # add batch dim: (1, N, 3)

#                 # sdf = self.vae.decode(
#                 #     latents_step.unsqueeze(0),
#                 #     sampled_points=pts,
#                 # ).sample

#                 sdf = self.vae.decode(
#                     latents_step.unsqueeze(0),
#                     sampled_points=pts_b,
#                 ).sample.squeeze(0).squeeze(-1)  # (N,)


#                 mask = sdf < 0
#                 # pc = pts[mask.squeeze()]
#                 pc = pts[mask] 
#                 if pc.shape[0] < 50:
#                     return None
#                 return pc[:num_points]


#         # my experiment code ends here


#         # 6. Denoising loop
#         self.set_progress_bar_config(
#             desc="Denoising", 
#             ncols=125,
#             disable=self._progress_bar_config['disable'] if hasattr(self, '_progress_bar_config') else False,
#         )
#         with self.progress_bar(total=len(timesteps)) as progress_bar:
#             for i, t in enumerate(timesteps):
#                 if self.interrupt:
#                     continue

#                 # expand the latents if we are doing classifier free guidance
#                 latent_model_input = (
#                     torch.cat([latents] * 2)
#                     if self.do_classifier_free_guidance
#                     else latents
#                 )
#                 # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
#                 timestep = t.expand(latent_model_input.shape[0])

#                 noise_pred = self.transformer(
#                     latent_model_input,
#                     timestep,
#                     encoder_hidden_states=image_embeds,
#                     attention_kwargs=attention_kwargs,
#                     return_dict=False,
#                 )[0].to(dtype)

#                 # perform guidance
#                 if self.do_classifier_free_guidance:
#                     noise_pred_uncond, noise_pred_image = noise_pred.chunk(2)
#                     noise_pred = noise_pred_uncond + self.guidance_scale * (
#                         noise_pred_image - noise_pred_uncond
#                     )

#                 # compute the previous noisy sample x_t -> x_t-1
#                 latents_dtype = latents.dtype
#                 latents = self.scheduler.step(
#                     noise_pred, t, latents, return_dict=False,
#                     sde_noise=self._sde_noise,  # my experiment code
#                 )[0]

#                 if latents.dtype != latents_dtype:
#                     if torch.backends.mps.is_available():
#                         # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
#                         latents = latents.to(latents_dtype)

#                 if callback_on_step_end is not None:
#                     callback_kwargs = {}
#                     for k in callback_on_step_end_tensor_inputs:
#                         callback_kwargs[k] = locals()[k]
#                     callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

#                     latents = callback_outputs.pop("latents", latents)
#                     image_embeds_1 = callback_outputs.pop(
#                         "image_embeds_1", image_embeds_1
#                     )
#                     negative_image_embeds_1 = callback_outputs.pop(
#                         "negative_image_embeds_1", negative_image_embeds_1
#                     )
#                     image_embeds_2 = callback_outputs.pop(
#                         "image_embeds_2", image_embeds_2
#                     )
#                     negative_image_embeds_2 = callback_outputs.pop(
#                         "negative_image_embeds_2", negative_image_embeds_2
#                     )

#                 # call the callback, if provided
#                 if i == len(timesteps) - 1 or (
#                     (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
#                 ):
#                     progress_bar.update()

#                 # my experiment code begins here
#                 # Compute reward at this step
#                 # ---- reward evaluation (every N steps) ----
#                 if reward_logging:
#                     EVAL_INTERVAL = 5  # adjust if needed (atm 10 steps printed)


#                     if (
#                         (i % EVAL_INTERVAL == 0 or i == len(timesteps) - 1)
#                         and (self.ulip_reward or self.openshape_reward)
#                     ):
#                         pc = decode_to_pointcloud(latents[0])

#                         if pc is not None:
#                             if self.ulip_reward is not None:
#                                 ulip_r = self.ulip_reward(image, pc).item()
#                                 reward_logs["ulip"].append(
#                                     {"step": int(i), "timestep": int(t.item()), "value": ulip_r}
#                                 )
#                                 print(f"[Reward][ULIP] step {i:03d}: {ulip_r:.4f}")

#                             if self.openshape_reward is not None:
#                                 os_r = self.openshape_reward(image, pc).item()
#                                 reward_logs["openshape"].append(
#                                     {"step": int(i), "timestep": int(t.item()), "value": os_r}
#                                 )
#                                 print(f"[Reward][OpenShape] step {i:03d}: {os_r:.4f}")

#                     # ------------------------------------------------
#                     # Intermediate 3D rendering (VERY EXPENSIVE)
#                     # ------------------------------------------------
                    
#                     RENDER_EVERY = 10  # adjust if needed

#                     do_render = (
#                         (i % RENDER_EVERY == 0)
#                         or (i == len(timesteps) - 1)
#                     )

#                     if do_render:
#                         self.vae.set_flash_decoder()

#                         try:
#                             geometric_func = lambda x: self.vae.decode(
#                                 latents[0].unsqueeze(0),
#                                 sampled_points=x,
#                             ).sample

#                             mesh_v_f = hierarchical_extract_geometry(
#                                 geometric_func,
#                                 device,
#                                 dtype=latents.dtype,
#                                 bounds=bounds,
#                                 dense_octree_depth=dense_octree_depth,
#                                 hierarchical_octree_depth=hierarchical_octree_depth,
#                                 max_num_expanded_coords=max_num_expanded_coords,
#                             )

#                             mesh = trimesh.Trimesh(
#                                 mesh_v_f[0].astype(np.float32),
#                                 mesh_v_f[1],
#                             )

#                             mesh_path = os.path.join(
#                                 mesh_render_dir,
#                                 f"step_{i:03d}_t{int(t.item())}.ply",
#                             )
#                             mesh.export(mesh_path)

#                             print(f"[Render] Saved intermediate mesh at step {i} → {mesh_path}")

#                         except Exception as e:
#                             print(f"[Render][WARN] Failed at step {i}: {e}")

#                     print("Finish reward logging setup...", flush=True)
#                 # my experiment code ends here


#         # 7. decoder mesh
#         self.vae.set_flash_decoder()
#         output, meshes = [], []
#         self.set_progress_bar_config(
#             desc="Decoding", 
#             ncols=125,
#             disable=self._progress_bar_config['disable'] if hasattr(self, '_progress_bar_config') else False,
#         )
#         with self.progress_bar(total=batch_size) as progress_bar:
#             for i in range(batch_size):
#                 geometric_func = lambda x: self.vae.decode(latents[i].unsqueeze(0), sampled_points=x).sample
#                 try:
#                     mesh_v_f = hierarchical_extract_geometry(
#                         geometric_func,
#                         device,
#                         dtype=latents.dtype,
#                         bounds=bounds,
#                         dense_octree_depth=dense_octree_depth,
#                         hierarchical_octree_depth=hierarchical_octree_depth,
#                         max_num_expanded_coords=max_num_expanded_coords,
#                         # verbose=True
#                     )
#                     mesh = trimesh.Trimesh(mesh_v_f[0].astype(np.float32), mesh_v_f[1])
#                 except:
#                     mesh_v_f = None
#                     mesh = None
#                 output.append(mesh_v_f)
#                 meshes.append(mesh)
#                 progress_bar.update()
       
#         # Offload all models
#         self.maybe_free_model_hooks()

#         if not return_dict:
#             return (output, meshes)

#         # my experiment code begins here
#         # Save reward logs to file
#         if reward_logging:
#             with open(reward_log_path, "w") as f:
#                 json.dump(reward_logs, f, indent=2)

#             print(f"[Reward] Saved reward logs to {reward_log_path}")
#         # my experiment code ends here

#         return PartCrafterPipelineOutput(samples=output, meshes=meshes)


# import inspect
# import math
# from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# import os
# from datetime import datetime
# import numpy as np
# import PIL
# import PIL.Image
# import torch
# import trimesh
# from diffusers.image_processor import PipelineImageInput
# from diffusers.pipelines.pipeline_utils import DiffusionPipeline
# from diffusers.schedulers import FlowMatchEulerDiscreteScheduler  
# from diffusers.utils import logging
# from diffusers.utils.torch_utils import randn_tensor
# from transformers import (
#     BitImageProcessor,
#     Dinov2Model,
# )
# from ..utils.inference_utils import hierarchical_extract_geometry

# from ..models.autoencoders import TripoSGVAEModel
# from ..models.transformers import PartCrafterDiTModel
# from .pipeline_partcrafter_output import PartCrafterPipelineOutput
# from .pipeline_utils import TransformerDiffusionMixin

# logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
# def retrieve_timesteps(
#     scheduler,
#     num_inference_steps: Optional[int] = None,
#     device: Optional[Union[str, torch.device]] = None,
#     timesteps: Optional[List[int]] = None,
#     sigmas: Optional[List[float]] = None,
#     **kwargs,
# ):
#     """
#     Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
#     custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

#     Args:
#         scheduler (`SchedulerMixin`):
#             The scheduler to get timesteps from.
#         num_inference_steps (`int`):
#             The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
#             must be `None`.
#         device (`str` or `torch.device`, *optional*):
#             The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
#         timesteps (`List[int]`, *optional*):
#             Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
#             `num_inference_steps` and `sigmas` must be `None`.
#         sigmas (`List[float]`, *optional*):
#             Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
#             `num_inference_steps` and `timesteps` must be `None`.

#     Returns:
#         `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
#         second element is the number of inference steps.
#     """
#     if timesteps is not None and sigmas is not None:
#         raise ValueError(
#             "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
#         )
#     if timesteps is not None:
#         accepts_timesteps = "timesteps" in set(
#             inspect.signature(scheduler.set_timesteps).parameters.keys()
#         )
#         if not accepts_timesteps:
#             raise ValueError(
#                 f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
#                 f" timestep schedules. Please check whether you are using the correct scheduler."
#             )
#         scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#         num_inference_steps = len(timesteps)
#     elif sigmas is not None:
#         accept_sigmas = "sigmas" in set(
#             inspect.signature(scheduler.set_timesteps).parameters.keys()
#         )
#         if not accept_sigmas:
#             raise ValueError(
#                 f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
#                 f" sigmas schedules. Please check whether you are using the correct scheduler."
#             )
#         scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#         num_inference_steps = len(timesteps)
#     else:
#         scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#     return timesteps, num_inference_steps


# class PartCrafterPipeline(DiffusionPipeline, TransformerDiffusionMixin):
#     """
#     Pipeline for image to 3D part-level object generation.       
#     """

#     def __init__(
#         self,   
#         vae: TripoSGVAEModel,
#         transformer: PartCrafterDiTModel,
#         scheduler: FlowMatchEulerDiscreteScheduler,
#         image_encoder_dinov2: Dinov2Model,
#         feature_extractor_dinov2: BitImageProcessor,
#     ):
#         super().__init__()

#         self.register_modules(
#             vae=vae,
#             transformer=transformer,
#             scheduler=scheduler,
#             image_encoder_dinov2=image_encoder_dinov2,
#             feature_extractor_dinov2=feature_extractor_dinov2,
#         )

#     @property
#     def guidance_scale(self):
#         return self._guidance_scale

#     @property
#     def do_classifier_free_guidance(self):
#         return self._guidance_scale > 1

#     @property
#     def num_timesteps(self):
#         return self._num_timesteps

#     @property
#     def attention_kwargs(self):
#         return self._attention_kwargs

#     @property
#     def interrupt(self):
#         return self._interrupt

#     @property
#     def decode_progressive(self):
#         return self._decode_progressive

#     def encode_image(self, image, device, num_images_per_prompt):
#         dtype = next(self.image_encoder_dinov2.parameters()).dtype

#         if not isinstance(image, torch.Tensor):
#             image = self.feature_extractor_dinov2(image, return_tensors="pt").pixel_values

#         image = image.to(device=device, dtype=dtype)
#         image_embeds = self.image_encoder_dinov2(image).last_hidden_state
#         image_embeds = image_embeds.repeat_interleave(num_images_per_prompt, dim=0)
#         uncond_image_embeds = torch.zeros_like(image_embeds)

#         return image_embeds, uncond_image_embeds

#     def prepare_latents(
#         self,
#         batch_size,
#         num_tokens,
#         num_channels_latents,
#         dtype,
#         device,
#         generator,
#         latents: Optional[torch.Tensor] = None,
#     ):
#         shape = (batch_size, num_tokens, num_channels_latents)

#         if isinstance(generator, list) and len(generator) != batch_size:
#             raise ValueError(
#                 f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
#                 f" size of {batch_size}. Make sure the batch size matches the length of the generators."
#             )

#         noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
#         # print("Noise", noise.max(), noise.min())
#         return noise

#     @staticmethod
#     def render_mesh_to_png(mesh, out_path, resolution=256):
#         import pyrender

#         scene = pyrender.Scene(bg_color=[255, 255, 255])
#         scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))

#         camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
#         scene.add(camera, pose=np.eye(4))

#         light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
#         scene.add(light, pose=np.eye(4))

#         r = pyrender.OffscreenRenderer(resolution, resolution)
#         color, _ = r.render(scene)
#         PIL.Image.fromarray(color).save(out_path)
#         r.delete()


#     @torch.no_grad()
#     def __call__(
#         self,
#         image: PipelineImageInput,
#         num_inference_steps: int = 50,
#         num_tokens: int = 2048,
#         timesteps: List[int] = None,
#         guidance_scale: float = 7.0,
#         num_images_per_prompt: int = 1,
#         generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
#         latents: Optional[torch.FloatTensor] = None,
#         attention_kwargs: Optional[Dict[str, Any]] = None,
#         callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
#         callback_on_step_end_tensor_inputs: List[str] = ["latents"],
#         bounds: Union[Tuple[float], List[float], float] = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
#         dense_octree_depth: int = 8, 
#         hierarchical_octree_depth: int = 9,
#         max_num_expanded_coords: int = 1e8,
#         flash_octree_depth: int = 9,
#         use_flash_decoder: bool = True,
#         return_dict: bool = True,
#         sde_noise: Optional[float] = None,   # ⭐ ADD THIS
#         save_intermediate: Optional[bool] = False, # my experiment code
#     ):

#         # print intermediate begins

#         # ================================
#         # Intermediate save config
#         # ================================
#         if save_intermediate:
#             INTERMEDIATE_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter/intermediate"
#             RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

#             intermediate_dir = os.path.join(INTERMEDIATE_ROOT, RUN_ID)
#             latent_dir = os.path.join(intermediate_dir, "latents")
#             mesh_dir = os.path.join(intermediate_dir, "meshes")
#             render_dir = os.path.join(intermediate_dir, "renders")
#             stats_dir = os.path.join(intermediate_dir, "stats")

#             os.makedirs(latent_dir, exist_ok=True)
#             os.makedirs(mesh_dir, exist_ok=True)
#             os.makedirs(render_dir, exist_ok=True)
#             os.makedirs(stats_dir, exist_ok=True)

#             print(f"[Intermediate] Saving to {intermediate_dir}", flush=True)

#         # print intemediate ends



#         # 1. Define call parameters
#         self._guidance_scale = guidance_scale
#         self._attention_kwargs = attention_kwargs
#         self._interrupt = False
#         self._sde_noise = sde_noise  # my experiment code

#         # 2. Define call parameters
#         if isinstance(image, PIL.Image.Image):
#             batch_size = 1
#         elif isinstance(image, list):
#             batch_size = len(image)
#         elif isinstance(image, torch.Tensor):
#             batch_size = image.shape[0]
#         else:
#             raise ValueError("Invalid input type for image")

#         device = self._execution_device
#         dtype = self.image_encoder_dinov2.dtype

#         # 3. Encode condition
#         image_embeds, negative_image_embeds = self.encode_image(
#             image, device, num_images_per_prompt
#         )

#         if self.do_classifier_free_guidance:
#             image_embeds = torch.cat([negative_image_embeds, image_embeds], dim=0)

#         # 4. Prepare timesteps
#         timesteps, num_inference_steps = retrieve_timesteps(
#             self.scheduler, num_inference_steps, device, timesteps
#         )
#         num_warmup_steps = max(
#             len(timesteps) - num_inference_steps * self.scheduler.order, 0
#         )
#         self._num_timesteps = len(timesteps)

#         # 5. Prepare latent variables
#         num_channels_latents = self.transformer.config.in_channels
#         latents = self.prepare_latents(
#             batch_size * num_images_per_prompt,
#             num_tokens,
#             num_channels_latents,
#             image_embeds.dtype,
#             device,
#             generator,
#             latents,
#         )


#         # print intermediate latent stats begins
#         if save_intermediate:
#             latent_stats = {
#                 "step": [],
#                 "sigma": [],
#                 "mean": [],
#                 "std": [],
#                 "rms": [],
#             }
#             SAVE_LATENT_EVERY = 5  # change to 1 for heavy debugging
#             SAVE_MESH_EVERY = 10       # mesh decoding is expensive
#             # print intermediate latent stats ends


#             # 6. Denoising loop
#             self.set_progress_bar_config(
#                 desc="Denoising", 
#                 ncols=125,
#                 disable=self._progress_bar_config['disable'] if hasattr(self, '_progress_bar_config') else False,
#             )
#             with self.progress_bar(total=len(timesteps)) as progress_bar:
#                 for i, t in enumerate(timesteps):
#                     if self.interrupt:
#                         continue

#                     # expand the latents if we are doing classifier free guidance
#                     latent_model_input = (
#                         torch.cat([latents] * 2)
#                         if self.do_classifier_free_guidance
#                         else latents
#                     )
#                     # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
#                     timestep = t.expand(latent_model_input.shape[0])

#                     noise_pred = self.transformer(
#                         latent_model_input,
#                         timestep,
#                         encoder_hidden_states=image_embeds,
#                         attention_kwargs=attention_kwargs,
#                         return_dict=False,
#                     )[0].to(dtype)

#                     # perform guidance
#                     if self.do_classifier_free_guidance:
#                         noise_pred_uncond, noise_pred_image = noise_pred.chunk(2)
#                         noise_pred = noise_pred_uncond + self.guidance_scale * (
#                             noise_pred_image - noise_pred_uncond
#                         )

#                     # print intermediate latent stats begins

#                     # ================================
#                     # LATENT STATS (before step)
#                     # ================================
#                     with torch.no_grad():
#                         rms = latents.float().pow(2).mean().sqrt().item()
#                         mean = latents.mean().item()
#                         std = latents.std().item()
#                         t_val = t.item() if torch.is_tensor(t) else float(t)
#                         # sigma_val = self.scheduler.sigmas[self.scheduler.step_index].item()

#                     print(
#                         f"[Step {i:03d}/{len(timesteps)}] "
#                         f"t={t_val:.4f} "
#                         f"mean={mean:.3e} "
#                         f"std={std:.3e} "
#                         f"rms={rms:.3e}",
#                         flush=True,
#                     )

#                     # save stats
#                     latent_stats["step"].append(i)
#                     latent_stats["sigma"].append(t_val)
#                     latent_stats["mean"].append(mean)
#                     latent_stats["std"].append(std)
#                     latent_stats["rms"].append(rms)

#                 # ================================
#                 # ODE STEP (NO SDE)
#                 # ================================
#                 # latents_dtype = latents.dtype
#                 # latents = self.scheduler.step(
#                 #     noise_pred,
#                 #     t,
#                 #     latents,
#                 #     return_dict=False,
#                 # )[0]

#                 # if latents.dtype != latents_dtype:
#                 #     if torch.backends.mps.is_available():
#                 #         latents = latents.to(latents_dtype)


#                 # print intermediate latent stats ends




#                 # compute the previous noisy sample x_t -> x_t-1
#                 latents_dtype = latents.dtype
#                 latents = self.scheduler.step(
#                     noise_pred, t, latents, return_dict=False,
#                     # sde_noise=self._sde_noise,  # my experiment code
#                 )[0]

                
#                 if latents.dtype != latents_dtype:
#                     if torch.backends.mps.is_available():
#                         # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
#                         latents = latents.to(latents_dtype)

#                 if callback_on_step_end is not None:
#                     callback_kwargs = {}
#                     for k in callback_on_step_end_tensor_inputs:
#                         callback_kwargs[k] = locals()[k]
#                     callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

#                     latents = callback_outputs.pop("latents", latents)
#                     image_embeds_1 = callback_outputs.pop(
#                         "image_embeds_1", image_embeds_1
#                     )
#                     negative_image_embeds_1 = callback_outputs.pop(
#                         "negative_image_embeds_1", negative_image_embeds_1
#                     )
#                     image_embeds_2 = callback_outputs.pop(
#                         "image_embeds_2", image_embeds_2
#                     )
#                     negative_image_embeds_2 = callback_outputs.pop(
#                         "negative_image_embeds_2", negative_image_embeds_2
#                     )

#                 # call the callback, if provided
#                 if i == len(timesteps) - 1 or (
#                     (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
#                 ):
#                     progress_bar.update()

                
#                 if save_intermediate:
#                     if i % SAVE_LATENT_EVERY == 0 or i == len(timesteps) - 1:
#                         torch.save(
#                             latents.detach().cpu(),
#                             os.path.join(latent_dir, f"latents_step_{i:03d}.pt"),
#                         )

#                 SAVE_MESH_EVERY = 10  # expensive

#                 # -------------------------------
#                 # CPU-only intermediate mesh + png (avoid CUDA OOM)
#                 # -------------------------------
#                 if save_intermediate:
#                     if i % SAVE_MESH_EVERY == 0 or i == len(timesteps) - 1:
#                         try:
#                             # 1) Move ONE sample's latent to CPU (float32 is safest on CPU)
#                             lat_cpu = latents[0].detach().float().cpu()

#                             # 2) Make sure VAE is on CPU for this block
#                             #    (cache original device to restore later)
#                             vae_was_on = next(self.vae.parameters()).device
#                             if vae_was_on.type != "cpu":
#                                 self.vae.to("cpu")

#                             # 3) Define CPU geometric function
#                             #    IMPORTANT: sampled_points will be CPU tensors
#                             def geometric_func(x):
#                                 # x: (1, N, 3) on CPU
#                                 out = self.vae.decode(lat_cpu.unsqueeze(0), sampled_points=x).sample
#                                 return out

#                             # 4) Run extraction on CPU by forcing device=torch.device("cpu")
#                             verts, faces = hierarchical_extract_geometry(
#                                 geometric_func,
#                                 device=torch.device("cpu"),
#                                 dtype=torch.float32,
#                                 bounds=bounds,
#                                 dense_octree_depth=dense_octree_depth,
#                                 hierarchical_octree_depth=hierarchical_octree_depth,
#                                 max_num_expanded_coords=max_num_expanded_coords,
#                             )

#                             mesh = trimesh.Trimesh(verts.astype(np.float32), faces)
#                             mesh_path = os.path.join(mesh_dir, f"step_{i:03d}.ply")
#                             mesh.export(mesh_path)

#                             png_path = os.path.join(render_dir, f"step_{i:03d}.png")
#                             self.render_mesh_to_png(mesh, png_path)

#                             print(f"[Intermediate][CPU] Saved mesh → {mesh_path}", flush=True)

#                         except Exception as e:
#                             print(f"[Intermediate][CPU][WARN] Mesh failed at step {i}: {e}", flush=True)

#                         finally:
#                             # 5) Restore VAE back to original device (GPU) for continuing denoising
#                             try:
#                                 if vae_was_on.type != "cpu":
#                                     self.vae.to(vae_was_on)
#                             except Exception:
#                                 pass

#                 # if i % SAVE_MESH_EVERY == 0 or i == len(timesteps) - 1:
#                 #     try:
#                 #         self.vae.set_flash_decoder()

#                 #         geometric_func = lambda x: self.vae.decode(
#                 #             latents[0].unsqueeze(0),
#                 #             sampled_points=x,
#                 #         ).sample

#                 #         verts, faces = archical_extract_geometry(
#                 #             geometric_func,
#                 #             device,
#                 #             dtype=latents.dtype,
#                 #             bounds=bounds,
#                 #             dense_octree_depth=dense_octree_depth,
#                 #             hierarchical_octree_depth=hierarchical_octree_depth,
#                 #             max_num_expanded_coords=max_num_expanded_coords,
#                 #         )

#                 #         mesh = trimesh.Trimesh(verts.astype(np.float32), faces)
#                 #         mesh_path = os.path.join(mesh_dir, f"step_{i:03d}.ply")
#                 #         mesh.export(mesh_path)
#                 #         png_path = os.path.join(render_dir, f"step_{i:03d}.png")
#                 #         self.render_mesh_to_png(mesh, png_path)

#                 #         print(f"[Intermediate] Saved mesh → {mesh_path}", flush=True)

#                 #     except Exception as e:
#                 #         print(f"[Intermediate][WARN] Mesh failed at step {i}: {e}", flush=True)

#                 # if torch.cuda.is_available():
#                 #     torch.cuda.empty_cache()

#                 # print intermediate latent saves ends


#         # print intermediate latent stats to file begins
#         if save_intermediate:
#             import json
#             import matplotlib.pyplot as plt

#             # save raw statshier
#             with open(os.path.join(stats_dir, "latent_stats.json"), "w") as f:
#                 json.dump(latent_stats, f, indent=2)

#             # plot RMS trajectory
#             plt.figure()
#             plt.plot(latent_stats["step"], latent_stats["rms"])
#             plt.xlabel("Step")
#             plt.ylabel("Latent RMS")
#             plt.title("Latent trajectory magnitude")
#             plt.grid(True)
#             plt.savefig(os.path.join(stats_dir, "latent_rms.png"))
#             plt.close()

#         # print intermediate latent stats to file ends


#         # 7. decoder mesh
#         self.vae.set_flash_decoder()
#         output, meshes = [], []
#         self.set_progress_bar_config(
#             desc="Decoding", 
#             ncols=125,
#             disable=self._progress_bar_config['disable'] if hasattr(self, '_progress_bar_config') else False,
#         )
#         with self.progress_bar(total=batch_size) as progress_bar:
#             for i in range(batch_size):
#                 geometric_func = lambda x: self.vae.decode(latents[i].unsqueeze(0), sampled_points=x).sample
#                 try:
#                     mesh_v_f = hierarchical_extract_geometry(
#                         geometric_func,
#                         device,
#                         dtype=latents.dtype,
#                         bounds=bounds,
#                         dense_octree_depth=dense_octree_depth,
#                         hierarchical_octree_depth=hierarchical_octree_depth,
#                         max_num_expanded_coords=max_num_expanded_coords,
#                         # verbose=True
#                     )
#                     mesh = trimesh.Trimesh(mesh_v_f[0].astype(np.float32), mesh_v_f[1])
#                 except:
#                     mesh_v_f = None
#                     mesh = None
#                 output.append(mesh_v_f)
#                 meshes.append(mesh)
#                 progress_bar.update()
       
#         # Offload all models
#         self.maybe_free_model_hooks()

#         if not return_dict:
#             return (output, meshes)

#         return PartCrafterPipelineOutput(samples=output, meshes=meshes)



# import inspect
# import math
# from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# import os
# from datetime import datetime
# import numpy as np
# import PIL
# import PIL.Image
# import torch
# import trimesh
# from diffusers.image_processor import PipelineImageInput
# from diffusers.pipelines.pipeline_utils import DiffusionPipeline
# from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
# from diffusers.utils import logging
# from diffusers.utils.torch_utils import randn_tensor
# from transformers import BitImageProcessor, Dinov2Model

# from ..utils.inference_utils import hierarchical_extract_geometry
# from ..models.autoencoders import TripoSGVAEModel
# from ..models.transformers import PartCrafterDiTModel
# from .pipeline_partcrafter_output import PartCrafterPipelineOutput
# from .pipeline_utils import TransformerDiffusionMixin

# logger = logging.get_logger(__name__)


# def retrieve_timesteps(
#     scheduler,
#     num_inference_steps: Optional[int] = None,
#     device: Optional[Union[str, torch.device]] = None,
#     timesteps: Optional[List[int]] = None,
#     sigmas: Optional[List[float]] = None,
#     **kwargs,
# ):
#     if timesteps is not None and sigmas is not None:
#         raise ValueError("Only one of `timesteps` or `sigmas` may be provided")

#     if timesteps is not None:
#         scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#         num_inference_steps = len(timesteps)
#     elif sigmas is not None:
#         scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
#         timesteps = scheduler.timesteps
#         num_inference_steps = len(timesteps)
#     else:
#         scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
#         timesteps = scheduler.timesteps

#     return timesteps, num_inference_steps


# class PartCrafterPipeline(DiffusionPipeline, TransformerDiffusionMixin):
#     def __init__(
#         self,
#         vae: TripoSGVAEModel,
#         transformer: PartCrafterDiTModel,
#         scheduler: FlowMatchEulerDiscreteScheduler,
#         image_encoder_dinov2: Dinov2Model,
#         feature_extractor_dinov2: BitImageProcessor,
#     ):
#         super().__init__()
#         self.register_modules(
#             vae=vae,
#             transformer=transformer,
#             scheduler=scheduler,
#             image_encoder_dinov2=image_encoder_dinov2,
#             feature_extractor_dinov2=feature_extractor_dinov2,
#         )

#     @property
#     def do_classifier_free_guidance(self):
#         return self._guidance_scale > 1

#     def encode_image(self, image, device, num_images_per_prompt):
#         dtype = next(self.image_encoder_dinov2.parameters()).dtype
#         if not isinstance(image, torch.Tensor):
#             image = self.feature_extractor_dinov2(image, return_tensors="pt").pixel_values
#         image = image.to(device=device, dtype=dtype)
#         embeds = self.image_encoder_dinov2(image).last_hidden_state
#         embeds = embeds.repeat_interleave(num_images_per_prompt, dim=0)
#         return embeds, torch.zeros_like(embeds)

#     def prepare_latents(self, batch, tokens, channels, dtype, device, generator):
#         return randn_tensor((batch, tokens, channels), generator=generator, device=device, dtype=dtype)

#     @staticmethod
#     def render_mesh_to_png(mesh, out_path, resolution=256):
#         import pyrender
#         scene = pyrender.Scene(bg_color=[255, 255, 255])
#         scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
#         cam = pyrender.PerspectiveCamera(yfov=np.pi / 3)
#         scene.add(cam, pose=np.eye(4))
#         light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
#         scene.add(light, pose=np.eye(4))
#         r = pyrender.OffscreenRenderer(resolution, resolution)
#         img, _ = r.render(scene)
#         PIL.Image.fromarray(img).save(out_path)
#         r.delete()

#     @torch.no_grad()
#     def __call__(
#         self,
#         image: PipelineImageInput,
#         num_inference_steps=50,
#         num_tokens=2048,
#         guidance_scale=7.0,
#         generator=None,
#         bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
#         dense_octree_depth=8,
#         hierarchical_octree_depth=9,
#         max_num_expanded_coords=1e8,
#         return_dict=True,
#         sde_noise: Optional[float] = None,
#     ):
#         self._guidance_scale = guidance_scale
#         self._interrupt = False
#         self._sde_noise = sde_noise

#         INTERMEDIATE_ROOT = "/scratch3/qin017/codebase/2025/PartCrafter/intermediate"
#         run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
#         base = os.path.join(INTERMEDIATE_ROOT, run_id)
#         latent_dir = os.path.join(base, "latents")
#         mesh_dir = os.path.join(base, "meshes")
#         render_dir = os.path.join(base, "renders")
#         stats_dir = os.path.join(base, "stats")
#         for d in [latent_dir, mesh_dir, render_dir, stats_dir]:
#             os.makedirs(d, exist_ok=True)

#         device = self._execution_device
#         batch_size = 1
#         image_embeds, neg_embeds = self.encode_image(image, device, 1)
#         if self.do_classifier_free_guidance:
#             image_embeds = torch.cat([neg_embeds, image_embeds])

#         timesteps, _ = retrieve_timesteps(self.scheduler, num_inference_steps, device)
#         latents = self.prepare_latents(batch_size, num_tokens,
#                                        self.transformer.config.in_channels,
#                                        image_embeds.dtype, device, generator)

#         latent_stats = {"step": [], "sigma": [], "mean": [], "std": [], "rms": []}

#         with self.progress_bar(total=len(timesteps)) as bar:
#             for i, t in enumerate(timesteps):
#                 latent_in = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
#                 timestep = t.expand(latent_in.shape[0])

#                 noise_pred = self.transformer(
#                     latent_in,
#                     timestep,
#                     encoder_hidden_states=image_embeds,
#                     return_dict=False,
#                 )[0]

#                 if self.do_classifier_free_guidance:
#                     u, c = noise_pred.chunk(2)
#                     noise_pred = u + guidance_scale * (c - u)

#                 sigma_val = self.scheduler.sigmas[self.scheduler.step_index].item()

#                 latents = self.scheduler.step(
#                     noise_pred, t, latents, return_dict=False, sde_noise=sde_noise
#                 )[0]

#                 rms = latents.float().pow(2).mean().sqrt().item()
#                 mean = latents.mean().item()
#                 std = latents.std().item()

#                 for k, v in zip(
#                     ["step", "sigma", "mean", "std", "rms"],
#                     [i, sigma_val, mean, std, rms],
#                 ):
#                     latent_stats[k].append(v)

#                 if i % 5 == 0 or i == len(timesteps) - 1:
#                     torch.save(latents.cpu(), f"{latent_dir}/latents_{i:03d}.pt")

#                 if i % 10 == 0 or i == len(timesteps) - 1:
#                     try:
#                         self.vae.set_flash_decoder()
#                         geom = lambda x: self.vae.decode(latents[0:1], sampled_points=x).sample
#                         v, f = hierarchical_extract_geometry(
#                             geom, device, latents.dtype, bounds,
#                             dense_octree_depth, hierarchical_octree_depth,
#                             max_num_expanded_coords,
#                         )
#                         mesh = trimesh.Trimesh(v.astype(np.float32), f)
#                         mesh.export(f"{mesh_dir}/step_{i:03d}.ply")
#                         self.render_mesh_to_png(mesh, f"{render_dir}/step_{i:03d}.png")
#                     except Exception as e:
#                         print(f"[WARN] render failed at step {i}: {e}")

#                 bar.update()

#         import json, matplotlib.pyplot as plt
#         with open(f"{stats_dir}/latent_stats.json", "w") as f:
#             json.dump(latent_stats, f, indent=2)

#         plt.figure()
#         plt.plot(latent_stats["step"], latent_stats["rms"])
#         plt.xlabel("step")
#         plt.ylabel("latent RMS")
#         plt.grid(True)
#         plt.savefig(f"{stats_dir}/latent_rms.png")
#         plt.close()

#         self.vae.set_flash_decoder()
#         geom = lambda x: self.vae.decode(latents[0:1], sampled_points=x).sample
#         v, f = hierarchical_extract_geometry(
#             geom, device, latents.dtype, bounds,
#             dense_octree_depth, hierarchical_octree_depth,
#             max_num_expanded_coords,
#         )
#         mesh = trimesh.Trimesh(v.astype(np.float32), f)

#         if not return_dict:
#             return mesh

#         return PartCrafterPipelineOutput(samples=[(v, f)], meshes=[mesh])



import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import PIL
import PIL.Image
import torch
import trimesh
from diffusers.image_processor import PipelineImageInput
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler  
from diffusers.utils import logging
from diffusers.utils.torch_utils import randn_tensor
from transformers import (
    BitImageProcessor,
    Dinov2Model,
)
from ..utils.inference_utils import hierarchical_extract_geometry

from ..models.autoencoders import TripoSGVAEModel
from ..models.transformers import PartCrafterDiTModel
from .pipeline_partcrafter_output import PartCrafterPipelineOutput
from .pipeline_utils import TransformerDiffusionMixin

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    """
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError(
            "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
        )
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(
            inspect.signature(scheduler.set_timesteps).parameters.keys()
        )
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(
            inspect.signature(scheduler.set_timesteps).parameters.keys()
        )
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


class PartCrafterPipeline(DiffusionPipeline, TransformerDiffusionMixin):
    """
    Pipeline for image to 3D part-level object generation.       
    """

    def __init__(
        self,   
        vae: TripoSGVAEModel,
        transformer: PartCrafterDiTModel,
        scheduler: FlowMatchEulerDiscreteScheduler,
        image_encoder_dinov2: Dinov2Model,
        feature_extractor_dinov2: BitImageProcessor,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            transformer=transformer,
            scheduler=scheduler,
            image_encoder_dinov2=image_encoder_dinov2,
            feature_extractor_dinov2=feature_extractor_dinov2,
        )

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @property
    def interrupt(self):
        return self._interrupt

    @property
    def decode_progressive(self):
        return self._decode_progressive

    def encode_image(self, image, device, num_images_per_prompt):
        dtype = next(self.image_encoder_dinov2.parameters()).dtype

        if not isinstance(image, torch.Tensor):
            image = self.feature_extractor_dinov2(image, return_tensors="pt").pixel_values

        image = image.to(device=device, dtype=dtype)
        image_embeds = self.image_encoder_dinov2(image).last_hidden_state
        image_embeds = image_embeds.repeat_interleave(num_images_per_prompt, dim=0)
        uncond_image_embeds = torch.zeros_like(image_embeds)

        return image_embeds, uncond_image_embeds

    def prepare_latents(
        self,
        batch_size,
        num_tokens,
        num_channels_latents,
        dtype,
        device,
        generator,
        latents: Optional[torch.Tensor] = None,
    ):
        shape = (batch_size, num_tokens, num_channels_latents)

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        return noise

    @torch.no_grad()
    def __call__(
        self,
        image: PipelineImageInput,
        num_inference_steps: int = 50,
        num_tokens: int = 2048,
        timesteps: List[int] = None,
        guidance_scale: float = 7.0,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        bounds: Union[Tuple[float], List[float], float] = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
        dense_octree_depth: int = 8, 
        hierarchical_octree_depth: int = 9,
        max_num_expanded_coords: int = 1e8,
        flash_octree_depth: int = 9,
        use_flash_decoder: bool = True,
        return_dict: bool = True,
    ):
        # 1. Define call parameters
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._interrupt = False

        # 2. Define call parameters
        if isinstance(image, PIL.Image.Image):
            batch_size = 1
        elif isinstance(image, list):
            batch_size = len(image)
        elif isinstance(image, torch.Tensor):
            batch_size = image.shape[0]
        else:
            raise ValueError("Invalid input type for image")

        device = self._execution_device
        dtype = self.image_encoder_dinov2.dtype

        # 3. Encode condition
        image_embeds, negative_image_embeds = self.encode_image(
            image, device, num_images_per_prompt
        )

        if self.do_classifier_free_guidance:
            image_embeds = torch.cat([negative_image_embeds, image_embeds], dim=0)

        # 4. Prepare timesteps
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, timesteps
        )
        num_warmup_steps = max(
            len(timesteps) - num_inference_steps * self.scheduler.order, 0
        )
        self._num_timesteps = len(timesteps)

        # 5. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_tokens,
            num_channels_latents,
            image_embeds.dtype,
            device,
            generator,
            latents,
        )

        # 6. Denoising loop
        self.set_progress_bar_config(
            desc="Denoising", 
            ncols=125,
            disable=self._progress_bar_config['disable'] if hasattr(self, '_progress_bar_config') else False,
        )
        with self.progress_bar(total=len(timesteps)) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                # expand the latents if we are doing classifier free guidance
                latent_model_input = (
                    torch.cat([latents] * 2)
                    if self.do_classifier_free_guidance
                    else latents
                )
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latent_model_input.shape[0])

                noise_pred = self.transformer(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=image_embeds,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                )[0].to(dtype)

                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_image = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (
                        noise_pred_image - noise_pred_uncond
                    )

                # compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                latents = self.scheduler.step(
                    noise_pred, t, latents, return_dict=False
                )[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    image_embeds_1 = callback_outputs.pop(
                        "image_embeds_1", image_embeds_1
                    )
                    negative_image_embeds_1 = callback_outputs.pop(
                        "negative_image_embeds_1", negative_image_embeds_1
                    )
                    image_embeds_2 = callback_outputs.pop(
                        "image_embeds_2", image_embeds_2
                    )
                    negative_image_embeds_2 = callback_outputs.pop(
                        "negative_image_embeds_2", negative_image_embeds_2
                    )

                # call the callback, if provided
                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()


        # 7. decoder mesh
        self.vae.set_flash_decoder()
        output, meshes = [], []
        self.set_progress_bar_config(
            desc="Decoding", 
            ncols=125,
            disable=self._progress_bar_config['disable'] if hasattr(self, '_progress_bar_config') else False,
        )
        with self.progress_bar(total=batch_size) as progress_bar:
            for i in range(batch_size):
                geometric_func = lambda x: self.vae.decode(latents[i].unsqueeze(0), sampled_points=x).sample
                try:
                    mesh_v_f = hierarchical_extract_geometry(
                        geometric_func,
                        device,
                        dtype=latents.dtype,
                        bounds=bounds,
                        dense_octree_depth=dense_octree_depth,
                        hierarchical_octree_depth=hierarchical_octree_depth,
                        max_num_expanded_coords=max_num_expanded_coords,
                        # verbose=True
                    )
                    mesh = trimesh.Trimesh(mesh_v_f[0].astype(np.float32), mesh_v_f[1])
                except:
                    mesh_v_f = None
                    mesh = None
                output.append(mesh_v_f)
                meshes.append(mesh)
                progress_bar.update()
       
        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (output, meshes)

        return PartCrafterPipelineOutput(samples=output, meshes=meshes)