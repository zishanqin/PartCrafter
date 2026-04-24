# import warnings
# warnings.filterwarnings("ignore")  # ignore all warnings
# import diffusers.utils.logging as diffusion_logging
# diffusion_logging.set_verbosity_error()  # ignore diffusers warnings

# from src.utils.typing_utils import *

# import os
# import argparse
# import logging
# import time
# import math
# import gc
# from packaging import version

# # import trimesh  # not used on d61
# from PIL import Image
# import numpy as np
# import wandb
# from tqdm import tqdm

# import torch
# import torch.nn.functional as tF
# import accelerate
# import torch.distributed as dist  # 👈 add this line
# from accelerate import Accelerator
# from accelerate.logging import get_logger as get_accelerate_logger
# from accelerate import DataLoaderConfiguration, DeepSpeedPlugin
# from diffusers.training_utils import (
#     compute_density_for_timestep_sampling,
#     compute_loss_weighting_for_sd3
# )

# from transformers import (
#     BitImageProcessor,
#     Dinov2Model,
# )
# from src.schedulers import RectifiedFlowScheduler
# from src.models.autoencoders import TripoSGVAEModel
# from src.models.transformers import PartCrafterDiTModel
# from src.pipelines.pipeline_partcrafter import PartCrafterPipeline

# from src.datasets import (
#     ObjaversePartDataset, 
#     BatchedObjaversePartDataset, 
#     MultiEpochsDataLoader, 
#     yield_forever
# )
# from src.utils.data_utils import get_colored_mesh_composition
# from src.utils.train_utils import (
#     MyEMAModel, 
#     get_configs,
#     get_optimizer,
#     get_lr_scheduler,
#     save_experiment_params,
#     save_model_architecture,
# )

# from src.my_reward.ulip_reward import ULIPReward

# # from src.utils.render_utils import (
# #     render_views_around_mesh, 
# #     render_normal_views_around_mesh, 
# #     make_grid_for_images_or_videos,
# #     export_renderings
# # )
# # from src.utils.metric_utils import compute_cd_and_f_score_in_training

# def cleanup_distributed():
#     # Call exactly once on exit; never inside the training loop.
#     if dist.is_available() and dist.is_initialized():
#         dist.destroy_process_group()

# @torch.no_grad()
# def encode_images_dinov2(
#     images: torch.Tensor,
#     feature_extractor: BitImageProcessor,
#     image_encoder: Dinov2Model,
#     device,
#     dtype,
# ) -> torch.Tensor:
#     """
#     images: torch.Tensor, shape [N,H,W,3] or [B,N,H,W,3]
#     returns: last_hidden_state, shape [N, T, D] (whatever DINOv2 returns)
#     """
#     if not isinstance(images, torch.Tensor):
#         raise TypeError(f"batch['images'] must be torch.Tensor, got {type(images)}")

#     if images.ndim == 5:
#         images = images.reshape(-1, *images.shape[-3:])
#     elif images.ndim != 4:
#         raise ValueError(f"Unexpected image shape {images.shape}, expected 4D or 5D")

#     # BitImageProcessor expects list of HWC numpy arrays
#     images_list = [img.cpu().numpy() for img in images]

#     pixel_values = feature_extractor(
#         images=images_list,
#         return_tensors="pt"
#     ).pixel_values.to(device=device, dtype=dtype)

#     return image_encoder(pixel_values).last_hidden_state


# def main():
#     PROJECT_NAME = "PartCrafter"

#     parser = argparse.ArgumentParser(
#         description="Train a diffusion model for 3D object generation",
#     )

#     parser.add_argument(
#         "--config",
#         type=str,
#         required=True,
#         help="Path to the config file"
#     )
#     parser.add_argument(
#         "--tag",
#         type=str,
#         default=None,
#         help="Tag that refers to the current experiment"
#     )
#     parser.add_argument(
#         "--output_dir",
#         type=str,
#         default="output",
#         help="Path to the output directory"
#     )
#     parser.add_argument(
#         "--resume_from_iter",
#         type=int,
#         default=None,
#         help="The iteration to load the checkpoint from"
#     )
#     parser.add_argument(
#         "--seed",
#         type=int,
#         default=0,
#         help="Seed for the PRNG"
#     )
#     parser.add_argument(
#         "--offline_wandb",
#         action="store_true",
#         help="Use offline WandB for experiment tracking"
#     )

#     parser.add_argument(
#         "--max_train_steps",
#         type=int,
#         default=None,
#         help="The max iteration step for training"
#     )
#     parser.add_argument(
#         "--max_val_steps",
#         type=int,
#         default=2,
#         help="The max iteration step for validation"
#     )
#     parser.add_argument(
#         "--num_workers",
#         type=int,
#         default=32,
#         help="The number of processed spawned by the batch provider"
#     )
#     parser.add_argument(
#         "--pin_memory",
#         action="store_true",
#         help="Pin memory for the data loader"
#     )

#     parser.add_argument(
#         "--use_ema",
#         action="store_true",
#         help="Use EMA model for training"
#     )
#     parser.add_argument(
#         "--scale_lr",
#         action="store_true",
#         help="Scale lr with total batch size (base batch size: 256)"
#     )
#     parser.add_argument(
#         "--max_grad_norm",
#         type=float,
#         default=1.,
#         help="Max gradient norm for gradient clipping"
#     )
#     parser.add_argument(
#         "--gradient_accumulation_steps",
#         type=int,
#         default=1,
#         help="Number of updates steps to accumulate before performing a backward/update pass"
#     )
#     parser.add_argument(
#         "--mixed_precision",
#         type=str,
#         default="fp16",
#         choices=["no", "fp16", "bf16"],
#         help="Type of mixed precision training"
#     )
#     parser.add_argument(
#         "--allow_tf32",
#         action="store_true",
#         help="Enable TF32 for faster training on Ampere GPUs"
#     )

#     parser.add_argument(
#         "--val_guidance_scales",
#         type=list,
#         nargs="+",
#         default=[7.0],
#         help="CFG scale used for validation"
#     )

#     parser.add_argument(
#         "--use_deepspeed",
#         action="store_true",
#         help="Use DeepSpeed for training"
#     )
#     parser.add_argument(
#         "--zero_stage",
#         type=int,
#         default=1,
#         choices=[1, 2, 3],  # https://huggingface.co/docs/accelerate/usage_guides/deepspeed
#         help="ZeRO stage type for DeepSpeed"
#     )

#     parser.add_argument(
#         "--from_scratch",
#         action="store_true",
#         help="Train from scratch"
#     )
#     parser.add_argument(
#         "--load_pretrained_model",
#         type=str,
#         default=None,
#         help="Tag of a pretrained PartCrafterDiTModel in this project"
#     )
#     parser.add_argument(
#         "--load_pretrained_model_ckpt",
#         type=int,
#         default=-1,
#         help="Iteration of the pretrained PartCrafterDiTModel checkpoint"
#     )
#     parser.add_argument(
#         "--train_without_batch",
#         action="store_true",
#         help="Use EMA model for training"
#     )

#     parser.add_argument(
#         "--stage0_validate",
#         action="store_true",
#         help="Run Stage-0 score sanity validation and exit"
#     )


#     # Parse the arguments
#     args, extras = parser.parse_known_args()
#     # Parse the config file
#     configs = get_configs(args.config, extras)  # change yaml configs by `extras`

#     # args.val_guidance_scales = [float(x[0]) if isinstance(x, list) else float(x) for x in args.val_guidance_scales]
#     # if args.max_val_steps > 0: 
#     #     # If enable validation, the max_val_steps must be a multiple of nrow
#     #     # Always keep validation batchsize 1
#     #     divider = configs["val"]["nrow"]
#     #     args.max_val_steps = max(args.max_val_steps, divider)
#     #     if args.max_val_steps % divider != 0:
#     #         args.max_val_steps = (args.max_val_steps // divider + 1) * divider

#     # Create an experiment directory using the `tag`
#     if args.tag is None:
#         args.tag = time.strftime("%Y%m%d_%H_%M_%S")
#     exp_dir = os.path.join(args.output_dir, args.tag)
#     ckpt_dir = os.path.join(exp_dir, "checkpoints")
#     # eval_dir = os.path.join(exp_dir, "evaluations")
#     os.makedirs(ckpt_dir, exist_ok=True)
#     # os.makedirs(eval_dir, exist_ok=True)

#     # Initialize the logger
#     logging.basicConfig(
#         format="%(asctime)s - %(message)s",
#         datefmt="%Y/%m/%d %H:%M:%S",
#         level=logging.INFO
#     )
#     logger = get_accelerate_logger(__name__, log_level="INFO")
#     file_handler = logging.FileHandler(os.path.join(exp_dir, "log.txt"))  # output to file
#     file_handler.setFormatter(logging.Formatter(
#         fmt="%(asctime)s - %(message)s",
#         datefmt="%Y/%m/%d %H:%M:%S"
#     ))
#     logger.logger.addHandler(file_handler)
#     logger.logger.propagate = True  # propagate to the root logger (console)


#     # Set DeepSpeed config
#     if args.use_deepspeed:
#         deepspeed_plugin = DeepSpeedPlugin(
#             gradient_accumulation_steps=args.gradient_accumulation_steps,
#             gradient_clipping=args.max_grad_norm,
#             zero_stage=int(args.zero_stage),
#             offload_optimizer_device="cpu",  # hard-coded here, TODO: make it configurable
#         )
#     else:
#         deepspeed_plugin = None

#     # Initialize the accelerator
#     accelerator = Accelerator(
#         project_dir=exp_dir,
#         gradient_accumulation_steps=args.gradient_accumulation_steps,
#         mixed_precision=args.mixed_precision,
#         split_batches=False,  # batch size per GPU
#         dataloader_config=DataLoaderConfiguration(non_blocking=args.pin_memory),
#         deepspeed_plugin=deepspeed_plugin,
#     )
#     logger.info(f"Accelerator state:\n{accelerator.state}\n")

#     # Set the random seed
#     if args.seed >= 0:
#         accelerate.utils.set_seed(args.seed)
#         logger.info(f"You have chosen to seed([{args.seed}]) the experiment [{args.tag}]\n")

#     # Enable TF32 for faster training on Ampere GPUs
#     if args.allow_tf32:
#         torch.backends.cuda.matmul.allow_tf32 = True

#     if args.train_without_batch:
#         train_dataset = ObjaversePartDataset(
#             configs=configs,
#             training=True,
#         )
#         print("ObjaversePartDataset is right.\n")
#         train_loader = MultiEpochsDataLoader(
#             train_dataset,  
#             # batch_size=configs["train"]["batch_size_per_gpu"],
#             # num_workers=args.num_workers,
#             # drop_last=True,
#             # pin_memory=args.pin_memory,
#             # collate_fn=train_dataset.collate_fn,
#         )
#         configs["train"]["batch_size_per_gpu"] = 1
#         print("WARNING: Use batchsize 1 for training\n")
#     else:
#         train_dataset = BatchedObjaversePartDataset(
#             configs=configs,
#             batch_size=configs["train"]["batch_size_per_gpu"],
#             is_main_process=accelerator.is_main_process,
#             shuffle=True,
#             training=True,
#         )
#         train_loader = MultiEpochsDataLoader(
#             train_dataset,
#             batch_size=configs["train"]["batch_size_per_gpu"],
#             num_workers=args.num_workers,
#             drop_last=True,
#             pin_memory=args.pin_memory,
#             collate_fn=train_dataset.collate_fn,
#         )

#     # val_dataset = ObjaversePartDataset(
#     #     configs=configs,
#     #     training=False,
#     # )

#     # val_loader = MultiEpochsDataLoader(
#     #     val_dataset,
#     #     batch_size=configs["val"]["batch_size_per_gpu"],
#     #     num_workers=args.num_workers,
#     #     drop_last=True,
#     #     pin_memory=args.pin_memory,
#     # )
#     # random_val_loader = MultiEpochsDataLoader(
#     #     val_dataset,
#     #     batch_size=configs["val"]["batch_size_per_gpu"],
#     #     shuffle=True,
#     #     num_workers=args.num_workers,
#     #     drop_last=True,
#     #     pin_memory=args.pin_memory,
#     # )

#     logger.info(f"Loaded [{len(train_dataset)}] training samples") # and [{len(val_dataset)}] validation samples\n")

#     # Compute the effective batch size and scale learning rate
#     total_batch_size = configs["train"]["batch_size_per_gpu"] * \
#         accelerator.num_processes * args.gradient_accumulation_steps
#     configs["train"]["total_batch_size"] = total_batch_size
#     if args.scale_lr:
#         configs["optimizer"]["lr"] *= (total_batch_size / 256)
#         configs["lr_scheduler"]["max_lr"] = configs["optimizer"]["lr"]
    
#     # Initialize the model
#     logger.info("Initializing the model...")
#     vae = TripoSGVAEModel.from_pretrained(
#         configs["model"]["pretrained_model_name_or_path"],
#         subfolder="vae"
#     )
#     feature_extractor_dinov2 = BitImageProcessor.from_pretrained(
#         configs["model"]["pretrained_model_name_or_path"],
#         subfolder="feature_extractor_dinov2"
#     )
#     image_encoder_dinov2 = Dinov2Model.from_pretrained(
#         configs["model"]["pretrained_model_name_or_path"],
#         subfolder="image_encoder_dinov2"
#     )
#     print("Loaded pretrained VAE and DINOv2 image encoder\n")

#     enable_part_embedding = configs["model"]["transformer"].get("enable_part_embedding", True)
#     enable_local_cross_attn = configs["model"]["transformer"].get("enable_local_cross_attn", True)
#     enable_global_cross_attn = configs["model"]["transformer"].get("enable_global_cross_attn", True)
#     global_attn_block_ids = configs["model"]["transformer"].get("global_attn_block_ids", None)
#     if global_attn_block_ids is not None:
#         global_attn_block_ids = list(global_attn_block_ids)
#     global_attn_block_id_range = configs["model"]["transformer"].get("global_attn_block_id_range", None)
#     if global_attn_block_id_range is not None:
#         global_attn_block_id_range = list(global_attn_block_id_range)
#     if args.from_scratch:
#         logger.info(f"Initialize PartCrafterDiTModel from scratch\n")
#         transformer = PartCrafterDiTModel.from_config(
#             os.path.join(
#                 configs["model"]["pretrained_model_name_or_path"],
#                 "transformer"
#             ), 
#             enable_part_embedding=enable_part_embedding,
#             enable_local_cross_attn=enable_local_cross_attn,
#             enable_global_cross_attn=enable_global_cross_attn,
#             global_attn_block_ids=global_attn_block_ids,
#             global_attn_block_id_range=global_attn_block_id_range,
#         )
#     elif args.load_pretrained_model is None:
#         logger.info(f"Load pretrained TripoSGDiTModel to initialize PartCrafterDiTModel from [{configs['model']['pretrained_model_name_or_path']}]\n")
#         transformer, loading_info = PartCrafterDiTModel.from_pretrained(
#             configs["model"]["pretrained_model_name_or_path"],
#             subfolder="transformer",
#             low_cpu_mem_usage=False, 
#             output_loading_info=True, 
#             enable_part_embedding=enable_part_embedding,
#             enable_local_cross_attn=enable_local_cross_attn,
#             enable_global_cross_attn=enable_global_cross_attn,
#             global_attn_block_ids=global_attn_block_ids,
#             global_attn_block_id_range=global_attn_block_id_range,
#         )
#     else:
#         logger.info(f"Load PartCrafterDiTModel EMA checkpoint from [{args.load_pretrained_model}] iteration [{args.load_pretrained_model_ckpt:06d}]\n")
#         path = os.path.join(
#             args.output_dir,
#             args.load_pretrained_model, 
#             "checkpoints", 
#             f"{args.load_pretrained_model_ckpt:06d}"
#         )
#         transformer, loading_info = PartCrafterDiTModel.from_pretrained(
#             path, 
#             subfolder="transformer_ema",
#             low_cpu_mem_usage=False, 
#             output_loading_info=True, 
#             enable_part_embedding=enable_part_embedding,
#             enable_local_cross_attn=enable_local_cross_attn,
#             enable_global_cross_attn=enable_global_cross_attn,
#             global_attn_block_ids=global_attn_block_ids,
#             global_attn_block_id_range=global_attn_block_id_range,
#         )
#     if not args.from_scratch:
#         for v in loading_info.values():
#             if v and len(v) > 0:
#                 logger.info(f"Loading info of PartCrafterDiTModel: {loading_info}\n")
#                 break

#     noise_scheduler = RectifiedFlowScheduler.from_pretrained(
#         configs["model"]["pretrained_model_name_or_path"],
#         subfolder="scheduler"
#     )

#     if args.use_ema:
#         ema_transformer = MyEMAModel(
#             transformer.parameters(),
#             model_cls=PartCrafterDiTModel,
#             model_config=transformer.config,
#             **configs["train"]["ema_kwargs"]
#         )

#     # Freeze VAE and image encoder
#     vae.requires_grad_(False)
#     image_encoder_dinov2.requires_grad_(False)
#     vae.eval()
#     image_encoder_dinov2.eval()

#     trainable_modules = configs["train"].get("trainable_modules", None)
#     if trainable_modules is None:
#         transformer.requires_grad_(True)
#     else:
#         trainable_module_names = []
#         transformer.requires_grad_(False)
#         for name, module in transformer.named_modules():
#             for module_name in tuple(trainable_modules.split(",")):
#                 if module_name in name:
#                     for params in module.parameters():
#                         params.requires_grad = True
#                     trainable_module_names.append(name)
#         logger.info(f"Trainable parameter names: {trainable_module_names}\n")

#     # transformer.enable_xformers_memory_efficient_attention()  # use `tF.scaled_dot_product_attention` instead

#     # `accelerate` 0.16.0 will have better support for customized saving
#     if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
#         # Create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
#         def save_model_hook(models, weights, output_dir):
#             if accelerator.is_main_process:
#                 if args.use_ema:
#                     ema_transformer.save_pretrained(os.path.join(output_dir, "transformer_ema"))

#                 for i, model in enumerate(models):
#                     model.save_pretrained(os.path.join(output_dir, "transformer"))

#                     # Make sure to pop weight so that corresponding model is not saved again
#                     if weights:
#                         weights.pop()

#         def load_model_hook(models, input_dir):
#             if args.use_ema:
#                 load_model = MyEMAModel.from_pretrained(os.path.join(input_dir, "transformer_ema"), PartCrafterDiTModel)
#                 ema_transformer.load_state_dict(load_model.state_dict())
#                 ema_transformer.to(accelerator.device)
#                 del load_model

#             for _ in range(len(models)):
#                 # Pop models so that they are not loaded again
#                 model = models.pop()

#                 # Load diffusers style into model
#                 load_model = PartCrafterDiTModel.from_pretrained(input_dir, subfolder="transformer")
#                 model.register_to_config(**load_model.config)

#                 model.load_state_dict(load_model.state_dict())
#                 del load_model

#         accelerator.register_save_state_pre_hook(save_model_hook)
#         accelerator.register_load_state_pre_hook(load_model_hook)

#     # if configs["train"]["grad_checkpoint"]:
#     if configs["train"]["gradient_checkpointing"]:
#         transformer.enable_gradient_checkpointing()

#     # For mixed precision training we cast all non-trainable weigths to half-precision
#     # as these weights are only used for inference, keeping weights in full precision is not required.
#     weight_dtype = torch.float32
#     if accelerator.mixed_precision == "fp16":
#         weight_dtype = torch.float16
#     elif accelerator.mixed_precision == "bf16":
#         weight_dtype = torch.bfloat16
    
#     ulip_reward = None
#     openshape_reward = None

#     # ------------------------------------------------------------------
#     # Stage-0 ULIP validation (READY TO RUN)
#     # ------------------------------------------------------------------
#     if args.stage0_validate:
#         logger.info("Running Stage-0 reward validation (ULIP)")

#         transformer.eval()
#         vae.eval()

#         ulip_reward = ULIPReward(
#             ckpt_path="/scratch3/qin017/codebase/2025/PartCrafter/src/my_reward/ULIP-2-PointBERT.pt",
#             device=accelerator.device,
#             dtype=weight_dtype,
#         )

#         batch = next(iter(train_loader))

#         # ---------------- image embeddings ----------------

#         image_embeds = encode_images_dinov2(
#             batch["images"],
#             feature_extractor_dinov2,
#             image_encoder_dinov2,
#             accelerator.device,
#             weight_dtype,
#         )


#         # ---------------- geometry ----------------
#         part_surfaces = batch["part_surfaces"]
#         if part_surfaces.ndim == 4:
#             part_surfaces = part_surfaces.squeeze(0)

#         part_surfaces = part_surfaces.to(accelerator.device, dtype=weight_dtype)
#         num_parts = batch["num_parts"].view(-1)

#         with torch.no_grad():
#             gt_latents = vae.encode(
#                 part_surfaces, **configs["model"]["vae"]
#             ).latent_dist.sample()

#         latent_shape = gt_latents.shape

#         step_settings = [4, 8, 16, 32]
#         reward_logs = {}

#         for steps in step_settings:
#             x0_hat = sample_latents_steps(
#                 transformer,
#                 noise_scheduler,
#                 image_embeds,
#                 num_parts,
#                 latent_shape,
#                 num_steps=steps,
#                 device=accelerator.device,
#                 dtype=weight_dtype,
#             )

#             pcs = sample_pointcloud_from_latents(
#                 vae,
#                 x0_hat,
#                 num_points=2048,
#             )

#             # 🔴 ULIP expects (N, C), not batched
#             ulip_score = ulip_reward(pcs[0])

#             reward_logs[steps] = ulip_score.detach().cpu().item()

#         # ---------------- logging ----------------
#         if accelerator.is_main_process:
#             for steps, val in reward_logs.items():
#                 print(f"[Stage-0][ULIP] steps={steps:02d}: {val:.4f}")

#             if wandb.run is not None:
#                 for steps, val in reward_logs.items():
#                     wandb.log(
#                         {f"stage0/ulip_steps_{steps}": val},
#                         step=0,
#                     )

#         logger.info("Stage-0 validation finished. Exiting.")
#         cleanup_distributed()
#         return




#     # Initialize the optimizer and learning rate scheduler
#     logger.info("Initializing the optimizer and learning rate scheduler...\n")
#     name_lr_mult = configs["train"].get("name_lr_mult", None)
#     lr_mult = configs["train"].get("lr_mult", 1.0)
#     params, params_lr_mult, names_lr_mult = [], [], []
#     for name, param in transformer.named_parameters():
#         if name_lr_mult is not None:
#             for k in name_lr_mult.split(","):
#                 if k in name:
#                     params_lr_mult.append(param)
#                     names_lr_mult.append(name)
#             if name not in names_lr_mult:
#                 params.append(param)
#         else:
#             params.append(param)
#     optimizer = get_optimizer(
#         params=[
#             {"params": params, "lr": configs["optimizer"]["lr"]},
#             {"params": params_lr_mult, "lr": configs["optimizer"]["lr"] * lr_mult}
#         ],
#         **configs["optimizer"]
#     )
#     if name_lr_mult is not None:
#         logger.info(f"Learning rate x [{lr_mult}] parameter names: {names_lr_mult}\n")

#     configs["lr_scheduler"]["total_steps"] = configs["train"]["epochs"] * math.ceil(
#         len(train_loader) // accelerator.num_processes / args.gradient_accumulation_steps)  # only account updated steps
#     configs["lr_scheduler"]["total_steps"] *= accelerator.num_processes  # for lr scheduler setting
#     if "num_warmup_steps" in configs["lr_scheduler"]:
#         configs["lr_scheduler"]["num_warmup_steps"] *= accelerator.num_processes  # for lr scheduler setting
#     lr_scheduler = get_lr_scheduler(optimizer=optimizer, **configs["lr_scheduler"])
#     configs["lr_scheduler"]["total_steps"] //= accelerator.num_processes  # reset for multi-gpu
#     if "num_warmup_steps" in configs["lr_scheduler"]:
#         configs["lr_scheduler"]["num_warmup_steps"] //= accelerator.num_processes  # reset for multi-gpu

#     # Prepare everything with `accelerator`
#     # transformer, optimizer, lr_scheduler, train_loader, val_loader, random_val_loader = accelerator.prepare(
#     #     transformer, optimizer, lr_scheduler, train_loader, val_loader, random_val_loader
#     # )
#     transformer, optimizer, lr_scheduler, train_loader = accelerator.prepare(
#         transformer, optimizer, lr_scheduler, train_loader
#     )
#     # Set classes explicitly for everything
#     transformer: DistributedDataParallel
#     optimizer: AcceleratedOptimizer
#     lr_scheduler: AcceleratedScheduler
#     train_loader: DataLoaderShard
#     # val_loader: DataLoaderShard
#     # random_val_loader: DataLoaderShard

#     if args.use_ema:
#         ema_transformer.to(accelerator.device)

#     # Move `vae` and `image_encoder_dinov2` to gpu and cast to `weight_dtype`
#     vae.to(accelerator.device, dtype=weight_dtype)
#     image_encoder_dinov2.to(accelerator.device, dtype=weight_dtype)

#     # Training configs after distribution and accumulation setup
#     updated_steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
#     total_updated_steps = configs["lr_scheduler"]["total_steps"]
#     if args.max_train_steps is None:
#         args.max_train_steps = total_updated_steps
#     # assert configs["train"]["epochs"] * updated_steps_per_epoch == total_updated_steps
#     if accelerator.num_processes > 1 and accelerator.is_main_process:
#         print()
#     accelerator.wait_for_everyone()
#     logger.info(f"Total batch size: [{total_batch_size}]")
#     logger.info(f"Learning rate: [{configs['optimizer']['lr']}]")
#     logger.info(f"Gradient Accumulation steps: [{args.gradient_accumulation_steps}]")
#     logger.info(f"Total epochs: [{configs['train']['epochs']}]")
#     logger.info(f"Total steps: [{total_updated_steps}]")
#     logger.info(f"Steps for updating per epoch: [{updated_steps_per_epoch}]")
#     # logger.info(f"Steps for validation: [{len(val_loader)}]\n")

#     # (Optional) Load checkpoint
#     global_update_step = 0
#     if args.resume_from_iter is not None:
#         if args.resume_from_iter < 0:
#             args.resume_from_iter = int(sorted(os.listdir(ckpt_dir))[-1])
#         logger.info(f"Load checkpoint from iteration [{args.resume_from_iter}]\n")
#         # Load everything
#         if version.parse(torch.__version__) >= version.parse("2.4.0"):
#             torch.serialization.add_safe_globals([
#                 int, list, dict, 
#                 defaultdict,
#                 Any,
#                 DictConfig, ListConfig, Metadata, ContainerMetadata, AnyNode
#             ]) # avoid deserialization error when loading optimizer state
#         accelerator.load_state(os.path.join(ckpt_dir, f"{args.resume_from_iter:06d}"))  # torch < 2.4.0 here for `weights_only=False`
#         global_update_step = int(args.resume_from_iter)

#     # Save all experimental parameters and model architecture of this run to a file (args and configs)
#     if accelerator.is_main_process:
#         exp_params = save_experiment_params(args, configs, exp_dir)
#         save_model_architecture(accelerator.unwrap_model(transformer), exp_dir)

#     # WandB logger
#     os.environ["WANDB__SERVICE_WAIT"] = "300"
#     os.environ["WANDB__SERVICE_WAIT_MAX"] = "600"
#     os.environ.pop("HTTP_PROXY", None)
#     os.environ.pop("HTTPS_PROXY", None)

#     if accelerator.is_main_process:
#         if args.offline_wandb:
#             os.environ["WANDB_MODE"] = "offline"
#         # wandb.init(
#         #     project=PROJECT_NAME, name=args.tag,
#         #     config=exp_params, dir=exp_dir,
#         #     resume="allow"    # safe and recommended for multi-GPU

#         #     # resume=True
#         # )

#         from wandb.sdk.wandb_settings import Settings as WBSettings

#         # Replace the wandb.init(...) section with:
#         if accelerator.is_main_process:
#             wandb.init(
#                 project=PROJECT_NAME,
#                 name=args.tag,
#                 config=exp_params,
#                 # dir=os.environ["WANDB_DIR"],
#                 dir=os.environ.get(
#                     "WANDB_DIR",
#                     "/scratch3/qin017/codebase/2025/PartCrafter/output/wandb"
#                 ),
#                 resume="allow",
#                 settings=WBSettings(init_timeout=300)  # ✅ Increased timeout + online-safe
#             )

#         # Wandb artifact for logging experiment information
#         arti_exp_info = wandb.Artifact(args.tag, type="exp_info")
#         arti_exp_info.add_file(os.path.join(exp_dir, "params.yaml"))
#         arti_exp_info.add_file(os.path.join(exp_dir, "model.txt"))
#         arti_exp_info.add_file(os.path.join(exp_dir, "log.txt"))  # only save the log before training
#         wandb.log_artifact(arti_exp_info)

#     def get_sigmas(timesteps: Tensor, n_dim: int, dtype=torch.float32):
#         sigmas = noise_scheduler.sigmas.to(dtype=dtype, device=accelerator.device)
#         schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
#         timesteps = timesteps.to(accelerator.device)

#         step_indices = [(schedule_timesteps == t).nonzero()[0].item() for t in timesteps]

#         sigma = sigmas[step_indices].flatten()
#         while len(sigma.shape) < n_dim:
#             sigma = sigma.unsqueeze(-1)
#         return sigma

#     # Start training
#     if accelerator.is_main_process:
#         print()
#     logger.info(f"Start training into {exp_dir}\n")
#     logger.logger.propagate = False  # not propagate to the root logger (console)
#     progress_bar = tqdm(
#         range(total_updated_steps),
#         initial=global_update_step,
#         desc="Training",
#         ncols=125,
#         disable=not accelerator.is_main_process
#     )
#     torch.autograd.set_detect_anomaly(True)
#     for batch in yield_forever(train_loader):

#         if global_update_step == args.max_train_steps:
#             progress_bar.close()
#             logger.logger.propagate = True  # propagate to the root logger (console)
#             if accelerator.is_main_process:
#                 wandb.finish()
            
#             # 👇 add this block
#             if dist.is_available() and dist.is_initialized():
#                 dist.destroy_process_group()

#             logger.info("Training finished!\n")
#             return

#         transformer.train()

#         with accelerator.accumulate(transformer):
            
#             # images = batch["images"] # [N, H, W, 3]
#             # with torch.no_grad():
#             #     images = feature_extractor_dinov2(images=images, return_tensors="pt").pixel_values

#             images = batch["images"]   # could be [B, N, H, W, 3] or [N, H, W, 3]

#             # --- FIX for BitImageProcessor: flatten + convert to numpy list ---
#             if isinstance(images, torch.Tensor):
#                 if images.ndim == 5:
#                     # flatten (B, N, H, W, 3) → (B*N, H, W, 3)
#                     B, N, H, W, C = images.shape
#                     images = images.reshape(B * N, H, W, C)
#                 elif images.ndim != 4:
#                     raise ValueError(f"Unexpected image shape {images.shape}, expected 4D or 5D")

#                 # convert to list of numpy HWC
#                 images_list = [img.cpu().numpy() for img in images]
#             else:
#                 raise ValueError("batch['images'] must be a torch.Tensor")

#             with torch.no_grad():
#                 pixel_values = feature_extractor_dinov2(
#                     images=images_list,
#                     return_tensors="pt"
#                 ).pixel_values

#             # move to device
#             images = pixel_values.to(device=accelerator.device, dtype=weight_dtype)

#             # DINOv2 image embeddings
#             with torch.no_grad():
#                 image_embeds = image_encoder_dinov2(images).last_hidden_state

#             negative_image_embeds = torch.zeros_like(image_embeds)

            
#             images = images.to(device=accelerator.device, dtype=weight_dtype)
#             with torch.no_grad():
#                 image_embeds = image_encoder_dinov2(images).last_hidden_state
#             negative_image_embeds = torch.zeros_like(image_embeds)

#             part_surfaces = batch["part_surfaces"] # [N, P, 6]
#             part_surfaces = part_surfaces.to(device=accelerator.device, dtype=weight_dtype)

#             print(f"part_surfaces.shape before fix: {part_surfaces.shape}\n")
#             # --- FIX: squeeze batch dim if present, and ensure 3D for VAE ---
#             if part_surfaces.ndim == 4:
#                 # assume [B, N, P, 6] with B=1 when using train_without_batch
#                 part_surfaces = part_surfaces.squeeze(0)  # -> [N, P, 6]
#             elif part_surfaces.ndim != 3:
#                 raise ValueError(f"Unexpected part_surfaces shape {part_surfaces.shape}, expected 3D")



#             # print("VAE input dtype:", part_surfaces.dtype)
#             # print("VAE input shape:", part_surfaces.shape)

#             num_parts = batch["num_parts"] # [M, ] The shape of num_parts is not fixed
#             num_parts = batch["num_parts"].view(-1)   # ensures shape [M]

#             num_objects = num_parts.shape[0] # M
#             # print("Debug line 742")
#             with torch.no_grad():
#                 latents = vae.encode(
#                     part_surfaces, 
#                     **configs["model"]["vae"]
#                 ).latent_dist.sample()
#             # print("Debug line 748")
#             noise = torch.randn_like(latents)
#             # For weighting schemes where we sample timesteps non-uniformly
#             u = compute_density_for_timestep_sampling(
#                 weighting_scheme=configs["train"]["weighting_scheme"],
#                 batch_size=num_objects,
#                 logit_mean=configs["train"]["logit_mean"],
#                 logit_std=configs["train"]["logit_std"],
#                 mode_scale=configs["train"]["mode_scale"],
#             )
#             # print("Debug line 758")
#             indices = (u * noise_scheduler.config.num_train_timesteps).long()
#             timesteps = noise_scheduler.timesteps[indices].to(accelerator.device) # [M, ]
#             print("How many timesteps:", timesteps.shape)
#             # Repeat the timesteps for each part
#             timesteps = timesteps.repeat_interleave(num_parts) # [N, ]

#             sigmas = get_sigmas(timesteps, len(latents.shape), weight_dtype)
#             latent_model_input = noisy_latents = (1. - sigmas) * latents + sigmas * noise

#             if configs["train"]["cfg_dropout_prob"] > 0:
#                 # We use the same dropout mask for the same part
#                 dropout_mask = torch.rand(num_objects, device=accelerator.device) < configs["train"]["cfg_dropout_prob"] # [M, ]
#                 dropout_mask = dropout_mask.repeat_interleave(num_parts) # [N, ]
#                 if dropout_mask.any():
#                     image_embeds[dropout_mask] = negative_image_embeds[dropout_mask]

#             model_pred = transformer(
#                 hidden_states=latent_model_input,
#                 timestep=timesteps,
#                 encoder_hidden_states=image_embeds, 
#                 attention_kwargs={"num_parts": num_parts}
#             ).sample

#             if configs["train"]["training_objective"] == "x0":  # Section 5 of https://arxiv.org/abs/2206.00364
#                 model_pred = model_pred * (-sigmas) + noisy_latents  # predicted x_0
#                 target = latents
#             elif configs["train"]["training_objective"] == 'v':  # flow matching
#                 target = noise - latents
#             elif configs["train"]["training_objective"] == '-v':  # reverse flow matching
#                 # The training objective for TripoSG is the reverse of the flow matching objective. 
#                 # It uses "different directions", i.e., the negative velocity. 
#                 # This is probably a mistake in engineering, not very harmful. 
#                 # In TripoSG's rectified flow scheduler, prev_sample = sample + (sigma - sigma_next) * model_output
#                 # See TripoSG's scheduler https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/schedulers/scheduling_rectified_flow.py#L296
#                 # While in diffusers's flow matching scheduler, prev_sample = sample + (sigma_next - sigma) * model_output
#                 # See https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py#L454
#                 target = latents - noise
#             else:
#                 raise ValueError(f"Unknown training objective [{configs['train']['training_objective']}]")

#             # For these weighting schemes use a uniform timestep sampling, so post-weight the loss
#             weighting = compute_loss_weighting_for_sd3(
#                 configs["train"]["weighting_scheme"],
#                 sigmas
#             )

#             loss = weighting * tF.mse_loss(model_pred.float(), target.float(), reduction="none")
#             loss = loss.mean(dim=list(range(1, len(loss.shape))))
#             # print("Debug line 806", flush=True)
#             if not torch.isfinite(loss).all():
#                 print("Non-finite loss detected!", loss.detach())
#                 raise RuntimeError("loss is NaN/Inf")
#             if not torch.isfinite(model_pred).all():
#                 raise RuntimeError("model_pred NaN/Inf")
#             if not torch.isfinite(target).all():
#                 raise RuntimeError("target NaN/Inf")

#             # Backpropagate
#             accelerator.backward(loss.mean())
#             if accelerator.sync_gradients:
#                 accelerator.clip_grad_norm_(transformer.parameters(), args.max_grad_norm)
#             # print("Debug line 811", flush=True)
#             optimizer.step()
#             # print("Debug line 813")
#             lr_scheduler.step()
#             # print("Debug line 815")
#             optimizer.zero_grad()
#             # print("Debug line 817")

#         # Checks if the accelerator has performed an optimization step behind the scenes
#         if accelerator.sync_gradients:
#             # Gather the losses across all processes for logging (if we use distributed training)
#             loss = accelerator.gather(loss.detach()).mean()

#             logs = {
#                 "loss": loss.item(),
#                 "lr": lr_scheduler.get_last_lr()[0]
#             }
#             if args.use_ema:
#                 ema_transformer.step(transformer.parameters())
#                 logs.update({"ema": ema_transformer.cur_decay_value})

#             progress_bar.set_postfix(**logs)
#             progress_bar.update(1)
#             global_update_step += 1

#             logger.info(
#                 f"[{global_update_step:06d} / {total_updated_steps:06d}] " +
#                 f"loss: {logs['loss']:.4f}, lr: {logs['lr']:.2e}" +
#                 f", ema: {logs['ema']:.4f}" if args.use_ema else ""
#             )

#             # Log the training progress
#             if (
#                 global_update_step % configs["train"]["log_freq"] == 0 
#                 or global_update_step == 1
#                 or global_update_step % updated_steps_per_epoch == 0 # last step of an epoch
#             ):  
#                 if accelerator.is_main_process:
#                     wandb.log({
#                         "training/loss": logs["loss"],
#                         "training/lr": logs["lr"],
#                     }, step=global_update_step)
#                     if args.use_ema:
#                         wandb.log({
#                             "training/ema": logs["ema"]
#                         }, step=global_update_step)

#             # Save checkpoint
#             if (
#                 global_update_step % configs["train"]["save_freq"] == 0  # 1. every `save_freq` steps
#                 or global_update_step % (configs["train"]["save_freq_epoch"] * updated_steps_per_epoch) == 0  # 2. every `save_freq_epoch` epochs
#                 or global_update_step == total_updated_steps # 3. last step of an epoch
#                 # or global_update_step == 1 # 4. first step
#             ): 

#                 gc.collect()
#                 if accelerator.distributed_type == accelerate.utils.DistributedType.DEEPSPEED:
#                     # DeepSpeed requires saving weights on every device; saving weights only on the main process would cause issues
#                     accelerator.save_state(os.path.join(ckpt_dir, f"{global_update_step:06d}"))
#                 elif accelerator.is_main_process:
#                     accelerator.save_state(os.path.join(ckpt_dir, f"{global_update_step:06d}"))
#                 accelerator.wait_for_everyone()  # ensure all processes have finished saving
#                 gc.collect()
            
#             # 👇 add this block
#                 if dist.is_available() and dist.is_initialized():
#                     dist.destroy_process_group()

#             # # Evaluate on the validation set
#             # if args.max_val_steps > 0 and (
#             #     (global_update_step % configs["train"]["early_eval_freq"] == 0 and global_update_step < configs["train"]["early_eval"])  # 1. more frequently at the beginning
#             #     or global_update_step % configs["train"]["eval_freq"] == 0  # 2. every `eval_freq` steps
#             #     or global_update_step % (configs["train"]["eval_freq_epoch"] * updated_steps_per_epoch) == 0  # 3. every `eval_freq_epoch` epochs
#             #     or global_update_step == total_updated_steps # 4. last step of an epoch
#             #     or global_update_step == 1 # 5. first step
#             # ):  

#             #     # Use EMA parameters for evaluation
#             #     if args.use_ema:
#             #         # Store the Transformer parameters temporarily and load the EMA parameters to perform inference
#             #         ema_transformer.store(transformer.parameters())
#             #         ema_transformer.copy_to(transformer.parameters())

#             #     transformer.eval()

#             #     log_validation(
#             #         val_loader, random_val_loader,
#             #         feature_extractor_dinov2, image_encoder_dinov2,
#             #         vae, transformer,
#             #         global_update_step, eval_dir,
#             #         accelerator, logger,
#             #         args, configs
#             #     )

#             #     if args.use_ema:
#             #         # Switch back to the original Transformer parameters
#             #         ema_transformer.restore(transformer.parameters())

#             #     torch.cuda.empty_cache()
#             #     gc.collect()

# @torch.no_grad()
# def sample_pointcloud_from_latents(
#     vae,
#     latents,
#     num_points=2048,
#     bounds=(-1, -1, -1, 1, 1, 1),
# ):
#     device = latents.device
#     dtype = latents.dtype

#     pts = torch.empty((1, num_points * 4, 3), device=device, dtype=dtype)
#     pts[..., 0].uniform_(bounds[0], bounds[3])
#     pts[..., 1].uniform_(bounds[1], bounds[4])
#     pts[..., 2].uniform_(bounds[2], bounds[5])

#     occ = vae.decode(latents, sampled_points=pts).sample
#     if occ.ndim == 3 and occ.shape[-1] == 1:
#         occ = occ[..., 0]

#     prob = torch.sigmoid(occ)
#     pcs = []
#     for i in range(latents.shape[0]):
#         valid = pts[0][prob[i] > 0.5]
#         if valid.shape[0] < num_points:
#             idx = torch.randperm(pts.shape[1])[:num_points]
#             pcs.append(pts[0, idx])
#         else:
#             idx = torch.randperm(valid.shape[0])[:num_points]
#             pcs.append(valid[idx])

#     return torch.stack(pcs, dim=0)


# @torch.no_grad()
# def sample_latents_steps(
#     transformer,
#     scheduler,
#     image_embeds,
#     num_parts,
#     latent_shape,
#     num_steps,
#     device,
#     dtype,
# ):
#     latents = torch.randn(latent_shape, device=device, dtype=dtype)
#     # timesteps = scheduler.timesteps[:num_steps].to(device)
#     timesteps = scheduler.timesteps
#     indices = torch.linspace(
#         0, len(timesteps) - 1, num_steps
#     ).long()
#     timesteps = timesteps[indices].to(device)

#     for t in timesteps:
#         t_batch = t.expand(latents.shape[0])
#         model_pred = transformer(
#             hidden_states=latents,
#             timestep=t_batch,
#             encoder_hidden_states=image_embeds,
#             attention_kwargs={"num_parts": num_parts},
#         ).sample

#         latents = scheduler.step(
#             model_pred, t, latents, return_dict=False
#         )[0]

#     return latents



# @torch.no_grad()
# def log_validation(
#     dataloader, random_dataloader,
#     feature_extractor_dinov2, image_encoder_dinov2,
#     vae, transformer, 
#     global_step, eval_dir,
#     accelerator, logger,  
#     args, configs
# ):  

#     val_noise_scheduler = RectifiedFlowScheduler.from_pretrained(
#         configs["model"]["pretrained_model_name_or_path"],
#         subfolder="scheduler"
#     )

#     ulip_reward = ULIPReward(
#         ckpt_path="/scratch3/qin017/codebase/2025/PartCrafter/src/my_reward/ULIP-2-PointBERT.pt",
#         device=accelerator.device,
#         dtype=torch.float16,  # or bf16 / float32
#     )
    


#     pipeline = PartCrafterPipeline(
#         vae=vae,
#         transformer=accelerator.unwrap_model(transformer),
#         scheduler=val_noise_scheduler,
#         feature_extractor_dinov2=feature_extractor_dinov2,
#         image_encoder_dinov2=image_encoder_dinov2,
#         ulip_reward=ulip_reward,
#     )

#     pipeline.set_progress_bar_config(disable=True)
#     # pipeline.enable_xformers_memory_efficient_attention()

#     if args.seed >= 0:
#         generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)
#     else:
#         generator = None
        

#     val_progress_bar = tqdm(
#         range(len(dataloader)) if args.max_val_steps is None else range(args.max_val_steps),
#         desc=f"Validation [{global_step:06d}]",
#         ncols=125,
#         disable=not accelerator.is_main_process
#     )

#     medias_dictlist, metrics_dictlist = defaultdict(list), defaultdict(list)

#     val_dataloder, random_val_dataloader = yield_forever(dataloader), yield_forever(random_dataloader)
#     val_step = 0
#     while val_step < args.max_val_steps:

#         if val_step < args.max_val_steps // 2:
#             # fix the first half
#             batch = next(val_dataloder)
#         else:
#             # randomly sample the next batch
#             batch = next(random_val_dataloader)

#         images = batch["images"]
#         if len(images.shape) == 5:
#             images = images[0] # (1, N, H, W, 3) -> (N, H, W, 3)
#         images = [Image.fromarray(image) for image in images.cpu().numpy()]
#         part_surfaces = batch["part_surfaces"].cpu().numpy()
#         if len(part_surfaces.shape) == 4:
#             part_surfaces = part_surfaces[0] # (1, N, P, 6) -> (N, P, 6)

#         N = len(images)

#         val_progress_bar.set_postfix(
#             {"num_parts": N}
#         )

#         with torch.autocast("cuda", torch.float16):
#             for guidance_scale in sorted(args.val_guidance_scales):
#                 pred_part_meshes = pipeline(
#                     images, 
#                     num_inference_steps=configs['val']['num_inference_steps'],
#                     num_tokens=configs['model']['vae']['num_tokens'],
#                     guidance_scale=guidance_scale, 
#                     attention_kwargs={"num_parts": N},
#                     generator=generator,
#                     max_num_expanded_coords=configs['val']['max_num_expanded_coords'],
#                     use_flash_decoder=configs['val']['use_flash_decoder'],
#                 ).meshes

#                 # Save the generated meshes
#                 if accelerator.is_main_process:
#                     local_eval_dir = os.path.join(eval_dir, f"{global_step:06d}", f"guidance_scale_{guidance_scale:.1f}")
#                     os.makedirs(local_eval_dir, exist_ok=True)
#                     rendered_images_list, rendered_normals_list = [], []
#                     # 1. save the gt image
#                     images[0].save(os.path.join(local_eval_dir, f"{val_step:04d}.png"))
#                     # 2. save the generated part meshes
#                     for n in range(N):
#                         if pred_part_meshes[n] is None:
#                             # If the generated mesh is None (decoing error), use a dummy mesh
#                             pred_part_meshes[n] = trimesh.Trimesh(vertices=[[0, 0, 0]], faces=[[0, 0, 0]])
#                         pred_part_meshes[n].export(os.path.join(local_eval_dir, f"{val_step:04d}_{n:02d}.glb"))
#                     # 3. render the generated mesh and save the rendered images
#                     pred_mesh = get_colored_mesh_composition(pred_part_meshes)
#                     rendered_images: List[Image.Image] = render_views_around_mesh(
#                         pred_mesh, 
#                         num_views=configs['val']['rendering']['num_views'],
#                         radius=configs['val']['rendering']['radius'],
#                     )
#                     rendered_normals: List[Image.Image] = render_normal_views_around_mesh(
#                         pred_mesh,
#                         num_views=configs['val']['rendering']['num_views'],
#                         radius=configs['val']['rendering']['radius'],
#                     )
#                     export_renderings(
#                         rendered_images,
#                         os.path.join(local_eval_dir, f"{val_step:04d}.gif"),
#                         fps=configs['val']['rendering']['fps']
#                     )
#                     export_renderings(
#                         rendered_normals,
#                         os.path.join(local_eval_dir, f"{val_step:04d}_normals.gif"),
#                         fps=configs['val']['rendering']['fps']
#                     )
#                     rendered_images_list.append(rendered_images)
#                     rendered_normals_list.append(rendered_normals)

#                     medias_dictlist[f"guidance_scale_{guidance_scale:.1f}/gt_image"] += [images[0]] # List[Image.Image] TODO: support batch size > 1
#                     medias_dictlist[f"guidance_scale_{guidance_scale:.1f}/pred_rendered_images"] += rendered_images_list # List[List[Image.Image]]
#                     medias_dictlist[f"guidance_scale_{guidance_scale:.1f}/pred_rendered_normals"] += rendered_normals_list # List[List[Image.Image]]

#                 ################################ Compute generation metrics ################################

#                 parts_chamfer_distances, parts_f_scores = [], []

#                 for n in range(N):
#                     # gt_part_surface = part_surfaces[n]
#                     # pred_part_mesh = pred_part_meshes[n]
#                     # if pred_part_mesh is None:
#                     #     # If the generated mesh is None (decoing error), use a dummy mesh
#                     #     pred_part_mesh = trimesh.Trimesh(vertices=[[0, 0, 0]], faces=[[0, 0, 0]])
#                     # part_cd, part_f = compute_cd_and_f_score_in_training(
#                     #     gt_part_surface, pred_part_mesh,
#                     #     num_samples=configs['val']['metric']['cd_num_samples'],
#                     #     threshold=configs['val']['metric']['f1_score_threshold'],
#                     #     metric=configs['val']['metric']['cd_metric']
#                     # )
#                     # # avoid nan
#                     # part_cd = configs['val']['metric']['default_cd'] if np.isnan(part_cd) else part_cd
#                     # part_f = configs['val']['metric']['default_f1'] if np.isnan(part_f) else part_f
#                     # parts_chamfer_distances.append(part_cd)
#                     # parts_f_scores.append(part_f)

#                     # TODO: Fix this
#                     # Disable chamfer distance and F1 score for now
#                     parts_chamfer_distances.append(0.0)
#                     parts_f_scores.append(0.0)

#                 parts_chamfer_distances = torch.tensor(parts_chamfer_distances, device=accelerator.device)
#                 parts_f_scores = torch.tensor(parts_f_scores, device=accelerator.device)

#                 metrics_dictlist[f"parts_chamfer_distance_cfg{guidance_scale:.1f}"].append(parts_chamfer_distances.mean())
#                 metrics_dictlist[f"parts_f_score_cfg{guidance_scale:.1f}"].append(parts_f_scores.mean())
            
#         # Only log the last (biggest) cfg metrics in the progress bar
#         val_logs = {
#             "parts_chamfer_distance": parts_chamfer_distances.mean().item(),
#             "parts_f_score": parts_f_scores.mean().item(),
#         }
#         val_progress_bar.set_postfix(**val_logs)
#         logger.info(
#             f"Validation [{val_step:02d}/{args.max_val_steps:02d}] " +
#             f"parts_chamfer_distance: {val_logs['parts_chamfer_distance']:.4f}, parts_f_score: {val_logs['parts_f_score']:.4f}"
#         )
#         logger.info(
#             f"parts_chamfer_distances: {[f'{x:.4f}' for x in parts_chamfer_distances.tolist()]}"
#         )
#         logger.info(
#             f"parts_f_scores: {[f'{x:.4f}' for x in parts_f_scores.tolist()]}"
#         )
#         val_step += 1
#         val_progress_bar.update(1)

#     val_progress_bar.close()

#     if accelerator.is_main_process:
#         for key, value in medias_dictlist.items():
#             if isinstance(value[0], Image.Image): # assuming gt_image
#                 image_grid = make_grid_for_images_or_videos(
#                     value, 
#                     nrow=configs['val']['nrow'],
#                     return_type='pil', 
#                 )
#                 image_grid.save(os.path.join(eval_dir, f"{global_step:06d}", f"{key}.png"))
#                 wandb.log({f"validation/{key}": wandb.Image(image_grid)}, step=global_step)
#             else: # assuming pred_rendered_images or pred_rendered_normals
#                 image_grids = make_grid_for_images_or_videos(
#                     value, 
#                     nrow=configs['val']['nrow'],
#                     return_type='ndarray',
#                 )
#                 wandb.log({
#                     f"validation/{key}": wandb.Video(
#                         image_grids, 
#                         fps=configs['val']['rendering']['fps'], 
#                         format="gif"
#                 )}, step=global_step)
#                 image_grids = [Image.fromarray(image_grid.transpose(1, 2, 0)) for image_grid in image_grids]
#                 export_renderings(
#                     image_grids, 
#                     os.path.join(eval_dir, f"{global_step:06d}", f"{key}.gif"), 
#                     fps=configs['val']['rendering']['fps']
#                 )

#         for k, v in metrics_dictlist.items():
#             wandb.log({f"validation/{k}": torch.tensor(v).mean().item()}, step=global_step)

# if __name__ == "__main__":
#     main()

import warnings
warnings.filterwarnings("ignore")

import os
import argparse
import logging
import time
import math
import gc
from packaging import version
from collections import defaultdict

import torch
import torch.nn.functional as F
import torch.distributed as dist
import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate import DataLoaderConfiguration, DeepSpeedPlugin

from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)

from transformers import BitImageProcessor, Dinov2Model
from tqdm import tqdm
import wandb

from src.schedulers import RectifiedFlowScheduler
from src.models.autoencoders import TripoSGVAEModel
from src.models.transformers import PartCrafterDiTModel
from src.datasets import (
    ObjaversePartDataset,
    BatchedObjaversePartDataset,
    MultiEpochsDataLoader,
    yield_forever,
)
from src.utils.train_utils import (
    MyEMAModel,
    get_configs,
    get_optimizer,
    get_lr_scheduler,
    save_experiment_params,
    save_model_architecture,
)
from src.my_reward.ulip_reward import ULIPReward


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def encode_images_dinov2(images, processor, encoder, device, dtype):
    if images.ndim == 5:
        images = images.reshape(-1, *images.shape[-3:])
    imgs = [img.cpu().numpy() for img in images]
    pixel_values = processor(images=imgs, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device=device, dtype=dtype)
    return encoder(pixel_values).last_hidden_state


# @torch.no_grad()
# def sample_latents_steps(
#     transformer, scheduler, image_embeds, num_parts,
#     latent_shape, num_steps, device, dtype
# ):
#     latents = torch.randn(latent_shape, device=device, dtype=dtype)
#     timesteps = scheduler.timesteps
#     idx = torch.linspace(0, len(timesteps) - 1, num_steps).long()
#     timesteps = timesteps[idx].to(device)

#     for t in timesteps:
#         t_batch = t.expand(latents.shape[0]).to(device)
#         pred = transformer(
#             hidden_states=latents,
#             timestep=t_batch,
#             encoder_hidden_states=image_embeds,
#             attention_kwargs={"num_parts": num_parts},
#         ).sample
#         latents = scheduler.step(pred, t, latents, return_dict=False)[0]

#     return latents

# @torch.no_grad()
# def sample_latents_steps(
#     transformer, scheduler, image_embeds, num_parts,
#     latent_shape, num_steps, device, dtype
# ):
@torch.no_grad()
def sample_latents_steps(
    transformer,
    scheduler,
    *,
    image_embeds,
    num_parts,
    latent_shape,
    num_steps,
    device,
    dtype,
):

    latents = torch.randn(latent_shape, device=device, dtype=dtype)

    timesteps = scheduler.timesteps # CPU
    idx = torch.linspace(
        0, len(timesteps) - 1, num_steps,
        # device=device
    ).long() # CPU

    timesteps = timesteps[idx].to(device) # move to GPU after indexing

    for t in timesteps:
        t_batch = t.expand(latents.shape[0])
        pred = transformer(
            hidden_states=latents,
            timestep=t_batch,
            encoder_hidden_states=image_embeds,
            attention_kwargs={"num_parts": num_parts},
        ).sample
        latents = scheduler.step(pred, t, latents, return_dict=False)[0]

    return latents



# @torch.no_grad()
# def sample_pointcloud_from_latents(vae, latents, num_points=2048):
#     device, dtype = latents.device, latents.dtype
#     pts = torch.empty((1, num_points * 4, 3), device=device, dtype=dtype)
#     pts.uniform_(-1, 1)
#     occ = vae.decode(latents, sampled_points=pts).sample.squeeze(-1)
#     prob = torch.sigmoid(occ)

#     pcs = []
#     for i in range(latents.shape[0]):
#         valid = pts[0][prob[i] > 0.5]
#         if valid.shape[0] < num_points:
#             idx = torch.randperm(pts.shape[1])[:num_points]
#             pcs.append(pts[0, idx])
#         else:
#             idx = torch.randperm(valid.shape[0])[:num_points]
#             pcs.append(valid[idx])
#     return torch.stack(pcs, dim=0)

@torch.no_grad()
def sample_pointcloud_from_latents(vae, latents, num_points=2048):
    device, dtype = latents.device, latents.dtype

    # ✅ do NOT multiply by 4
    pts = torch.empty((1, num_points, 3), device=device, dtype=dtype)
    pts.uniform_(-1, 1)

    print("sampled_points:", pts.shape)  # should be (1, 2048, 3)

    occ = vae.decode(latents, sampled_points=pts).sample
    if occ.ndim == 3 and occ.shape[-1] == 1:
        occ = occ[..., 0]

    prob = torch.sigmoid(occ)

    pcs = []
    for i in range(latents.shape[0]):
        valid = pts[0][prob[i] > 0.5]
        if valid.shape[0] < num_points:
            idx = torch.randperm(pts.shape[1], device=device)[:num_points]
            pcs.append(pts[0, idx])
        else:
            idx = torch.randperm(valid.shape[0], device=device)[:num_points]
            pcs.append(valid[idx])

    return torch.stack(pcs, dim=0)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--stage0_validate", action="store_true")
    parser.add_argument("--mixed_precision", default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args, extras = parser.parse_known_args()

    configs = get_configs(args.config, extras)

    if args.tag is None:
        args.tag = time.strftime("%Y%m%d_%H_%M_%S")
    exp_dir = os.path.join(args.output_dir, args.tag)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    logger = get_logger(__name__)

    accelerator = Accelerator(
        project_dir=exp_dir,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(non_blocking=True),
    )

    if args.seed >= 0:
        accelerate.utils.set_seed(args.seed)

    # ------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------
    train_dataset = BatchedObjaversePartDataset(
        configs=configs,
        batch_size=configs["train"]["batch_size_per_gpu"],
        shuffle=True,
        training=True,
        is_main_process=accelerator.is_main_process,
    )
    train_loader = MultiEpochsDataLoader(
        train_dataset,
        batch_size=configs["train"]["batch_size_per_gpu"],
        num_workers=32,
        drop_last=True,
        collate_fn=train_dataset.collate_fn,
    )

    # ------------------------------------------------------------
    # Models
    # ------------------------------------------------------------
    vae = TripoSGVAEModel.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"], subfolder="vae"
    )
    processor = BitImageProcessor.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"], subfolder="feature_extractor_dinov2"
    )
    image_encoder = Dinov2Model.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"], subfolder="image_encoder_dinov2"
    )
    transformer = PartCrafterDiTModel.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"],
        subfolder="transformer",
        low_cpu_mem_usage=False,   # 🔑 forces real tensors
        enable_part_embedding=False,
    )
    transformer.enable_part_embedding = False

    noise_scheduler = RectifiedFlowScheduler.from_pretrained(
        configs["model"]["pretrained_model_name_or_path"], subfolder="scheduler"
    )

    vae.eval().requires_grad_(False)
    image_encoder.eval().requires_grad_(False)

    weight_dtype = (
        torch.float16 if accelerator.mixed_precision == "fp16"
        else torch.bfloat16 if accelerator.mixed_precision == "bf16"
        else torch.float32
    )

    vae.to(accelerator.device, dtype=weight_dtype)
    image_encoder.to(accelerator.device, dtype=weight_dtype)

    # ------------------------------------------------------------
    # Stage-0 ULIP validation
    # ------------------------------------------------------------

    if args.stage0_validate:
        logger.info("Running Stage-0 ULIP validation")

        transformer.eval()
        vae.eval()
        # ✅ THIS LINE IS MISSING
        transformer.to(accelerator.device, dtype=weight_dtype)

        ulip = ULIPReward(
            ckpt_path="/scratch3/qin017/codebase/2025/PartCrafter/src/my_reward/ULIP-2-PointBERT.pt",
            device=accelerator.device,
            dtype=weight_dtype,
        )

        batch = next(iter(train_loader))

        # ---------- images (for ULIP, raw!) ----------
        images = batch["images"]
        if images.ndim == 5:
            images = images[0, 0]  # (N, H, 3)
        elif images.ndim == 4:
            images = images[0]  # (H, W, 3)


         # ---------- diffusion conditioning ----------
        image_embeds = encode_images_dinov2(
            batch["images"],
            processor,
            image_encoder,
            accelerator.device,
            weight_dtype,
        )

        # ---------- geometry ----------
        part_surfaces = batch["part_surfaces"]
        if part_surfaces.ndim == 4:
            part_surfaces = part_surfaces.squeeze(0)

        part_surfaces = part_surfaces.to(
            accelerator.device, dtype=weight_dtype
        )

        num_parts = batch["num_parts"].view(-1)
        num_parts = num_parts[:1]      # Stage-0: one object

        # ---------- encode to latents ----------
        with torch.no_grad():
            latents = vae.encode(
                part_surfaces, **configs["model"]["vae"]
            ).latent_dist.sample()

        # ---------- diffusion sampling ----------
        for steps in [4, 8, 16, 32]:
            print(f"Sampling with {steps} steps...")

            x0 = sample_latents_steps(
                transformer,
                noise_scheduler,
                image_embeds=image_embeds[:1],  # match batch=1
                num_parts=num_parts,
                latent_shape=latents[:1].shape,
                num_steps=steps,
                device=accelerator.device,
                dtype=weight_dtype,
            )

            # ---------- decode to point cloud ----------
            pcs = sample_pointcloud_from_latents(
                vae,
                x0,
                num_points=128,
            )
            # pcs.shape == (1, 128, 3)

            # ---------- ULIP reward ----------
            score = ulip(pcs[0], images)   # pcs[0]: (128, 3)

            score_val = score.detach().float().item()
            print(f"[Stage-0][ULIP] steps={steps:02d}: {score_val:.4f}")


        

        # # ---------- diffusion conditioning ----------
        # image_embeds = encode_images_dinov2(
        #     batch["images"], processor, image_encoder,
        #     accelerator.device, weight_dtype,
        # )

        # # ---------- geometry ----------
        # part_surfaces = batch["part_surfaces"]
        # if part_surfaces.ndim == 4:
        #     part_surfaces = part_surfaces.squeeze(0)
        # part_surfaces = part_surfaces.to(accelerator.device, dtype=weight_dtype)

        # num_parts = batch["num_parts"].view(-1)
        # num_parts = num_parts[:1]  # Stage-0: single object sanity check

        # with torch.no_grad():
        #     latents = vae.encode(
        #         part_surfaces, **configs["model"]["vae"]
        #     ).latent_dist.sample()
        # latent_shape = latents.shape
        # print("latent_shape:", latent_shape)

        # for steps in [4, 8, 16, 32]:
        #     print(f"Sampling with {steps} steps...")
        #     x0 = sample_latents_steps(
        #         transformer,
        #         noise_scheduler,
        #         image_embeds=image_embeds,
        #         num_parts=num_parts,
        #         latent_shape=latents.shape,
        #         num_steps=steps,
        #         device=accelerator.device,
        #         dtype=weight_dtype,
        #     )



        #     pcs = sample_pointcloud_from_latents(vae, x0, num_points=128)

        #     # ✅ ULIP PC ↔ Image reward
        #     score = ulip(pcs[0], images)

        #     score_val = score.detach().float().mean().item()
        #     print(f"[Stage-0][ULIP] steps={steps:02d}: {score_val:.4f}")

        cleanup_distributed()
        return

    # ------------------------------------------------------------
    # Training (unchanged objective)
    # ------------------------------------------------------------
    # optimizer = get_optimizer(transformer.parameters(), **configs["optimizer"])
    optimizer = get_optimizer(
        params=transformer.parameters(),
        **configs["optimizer"],
    )

    # ---- FIX: inject total_steps for LR scheduler ----
    if "total_steps" not in configs["lr_scheduler"]:
        if "max_steps" in configs["train"]:
            configs["lr_scheduler"]["total_steps"] = configs["train"]["max_steps"]
        else:
            steps_per_epoch = len(train_loader) // configs["train"]["update_every"]
            configs["lr_scheduler"]["total_steps"] = (
                steps_per_epoch * configs["train"]["epochs"]
            )



    lr_scheduler = get_lr_scheduler(optimizer=optimizer, **configs["lr_scheduler"])

    transformer, optimizer, lr_scheduler, train_loader = accelerator.prepare(
        transformer, optimizer, lr_scheduler, train_loader
    )

    logger.info("Training started")

    for step, batch in enumerate(yield_forever(train_loader)):
        transformer.train()

        with accelerator.accumulate(transformer):
            image_embeds = encode_images_dinov2(
                batch["images"], processor, image_encoder,
                accelerator.device, weight_dtype,
            )
            neg_embeds = torch.zeros_like(image_embeds)

            part_surfaces = batch["part_surfaces"]
            if part_surfaces.ndim == 4:
                part_surfaces = part_surfaces.squeeze(0)
            part_surfaces = part_surfaces.to(accelerator.device, dtype=weight_dtype)

            num_parts = batch["num_parts"].view(-1)
            num_objects = num_parts.shape[0]

            with torch.no_grad():
                latents = vae.encode(part_surfaces, **configs["model"]["vae"]).latent_dist.sample()

            noise = torch.randn_like(latents)
            u = compute_density_for_timestep_sampling(
                configs["train"]["weighting_scheme"],
                num_objects,
                configs["train"]["logit_mean"],
                configs["train"]["logit_std"],
                configs["train"]["mode_scale"],
            )

            idx = (u * noise_scheduler.config.num_train_timesteps).long()
            timesteps = noise_scheduler.timesteps[idx].to(accelerator.device)
            timesteps = timesteps.repeat_interleave(num_parts)

            sigmas = noise_scheduler.sigmas.to(accelerator.device)[idx]
            sigmas = sigmas.repeat_interleave(num_parts).view(-1, 1, 1)

            noisy = (1 - sigmas) * latents + sigmas * noise

            pred = transformer(
                hidden_states=noisy,
                timestep=timesteps,
                encoder_hidden_states=image_embeds,
                attention_kwargs={"num_parts": num_parts},
            ).sample

            target = noise - latents
            weight = compute_loss_weighting_for_sd3(
                configs["train"]["weighting_scheme"], sigmas
            )
            loss = (weight * F.mse_loss(pred, target, reduction="none")).mean()

            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        if accelerator.is_main_process and step % 50 == 0:
            logger.info(f"step {step:06d} | loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
