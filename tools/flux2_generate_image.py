# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import os
from contextlib import nullcontext

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

DEFAULT_QWEN_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}"
)


def load_reference_module():
    module_path = os.path.join(os.path.dirname(__file__), "flux2_fp8_reference.py")
    spec = importlib.util.spec_from_file_location("flux2_ref", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TransformerWrapper(torch.nn.Module):
    """Wraps the raw PyTorch Flux2 transformer for use with the Diffusers pipeline."""

    def __init__(self, inner, config, offload_after_forward=False):
        super().__init__()
        self.inner = inner
        self.config = config
        self.offload_after_forward = offload_after_forward

    @property
    def dtype(self):
        for param in self.parameters():
            return param.dtype
        return torch.bfloat16

    def cache_context(self, _tag):
        return nullcontext()

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        img_ids,
        txt_ids,
        guidance=None,
        joint_attention_kwargs=None,
        return_dict=True,
        **_kwargs,
    ):
        _ = joint_attention_kwargs
        target_device = hidden_states.device
        param_device = next(self.inner.parameters()).device
        if param_device != target_device:
            self.inner = self.inner.to(target_device)
        output = self.inner(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
        )
        if self.offload_after_forward and target_device.type == "cuda":
            self.inner = self.inner.to("cpu")
            torch.cuda.empty_cache()
        if return_dict:
            return {"sample": output}
        return (output,)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate image using raw PyTorch Flux2 FP8 transformer")
    parser.add_argument("--base-model", default="models/flux-2/black-forest-labs_FLUX.2-klein-4B")
    parser.add_argument("--qwen3-model", default="models/qwen3/4b",
                        help="Path to Qwen3 text encoder + tokenizer directory")
    parser.add_argument(
        "--fp8-weights",
        default="models/flux-2/black-forest-labs_FLUX.2-klein-4B/flux-2-klein-4b-fp8-patched.safetensors",
    )
    parser.add_argument("--prompt", default="A macro shot of a sapphire crystal lens with etched circuits, neon lighting")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument("--vae-slicing", action="store_true")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--offload-text-encoder", action="store_true")
    parser.add_argument("--skip-decode", action="store_true", help="Skip VAE decode, only save latents")
    parser.add_argument("--output", default="flux2_raw_fp8.png")
    return parser.parse_args()


def build_prompt_embeds(text_encoder, tokenizer, prompt, device, max_sequence_length, hidden_states_layers=(9, 18, 27)):
    prompt_list = [prompt] if isinstance(prompt, str) else prompt
    all_input_ids = []
    all_attention_masks = []
    for single_prompt in prompt_list:
        messages = [{"role": "user", "content": single_prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = tokenizer(
            text, return_tensors="pt", padding="max_length",
            truncation=True, max_length=max_sequence_length,
        )
        all_input_ids.append(inputs["input_ids"])
        all_attention_masks.append(inputs["attention_mask"])

    input_ids = torch.cat(all_input_ids, dim=0).to(device)
    attention_mask = torch.cat(all_attention_masks, dim=0).to(device)

    output = text_encoder(
        input_ids=input_ids, attention_mask=attention_mask,
        output_hidden_states=True, use_cache=False,
    )
    out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
    out = out.to(dtype=text_encoder.dtype, device=device)
    batch_size, num_channels, seq_len, hidden_dim = out.shape
    return out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)


def main():
    args = parse_args()
    device = torch.device(args.device)
    build_device = torch.device("cpu") if args.cpu_offload else device

    ref = load_reference_module()
    config_path = os.path.join(args.base_model, "transformer", "config.json")
    store = ref.TensorStore(args.fp8_weights, cache_device=False)
    config = ref.load_config(config_path, store)

    print(f"Loading FP8 weights from: {args.fp8_weights}")
    transformer = ref.build_transformer_from_mlkl(store, config, dtype=torch.bfloat16, dequant_fp8=False)
    transformer = transformer.to(build_device)
    transformer = TransformerWrapper(transformer, config, offload_after_forward=args.cpu_offload).to(build_device)

    tokenizer = Qwen2TokenizerFast.from_pretrained(
        args.qwen3_model, subfolder="tokenizer", local_files_only=True, fix_mistral_regex=True,
    )
    if not tokenizer.chat_template:
        tokenizer.chat_template = DEFAULT_QWEN_CHAT_TEMPLATE
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        args.qwen3_model, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True,
    ).to(build_device)
    vae = AutoencoderKLFlux2.from_pretrained(
        args.base_model, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True,
    ).to(build_device)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.base_model, subfolder="scheduler", local_files_only=True,
    )

    pipe = Flux2KleinPipeline(
        scheduler=scheduler, vae=vae, text_encoder=text_encoder,
        tokenizer=tokenizer, transformer=transformer, is_distilled=True,
    )
    if args.vae_tiling:
        pipe.vae.enable_tiling()
    if args.vae_slicing:
        pipe.vae.enable_slicing()
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)

    import time
    t_start = time.perf_counter()

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    embed_device = next(text_encoder.parameters()).device
    prompt_embeds = build_prompt_embeds(
        text_encoder=text_encoder, tokenizer=tokenizer,
        prompt=args.prompt, device=embed_device, max_sequence_length=args.max_seq_len,
    ).to(device)
    negative_prompt_embeds = None
    if args.guidance_scale and args.guidance_scale > 0.0:
        negative_prompt_embeds = build_prompt_embeds(
            text_encoder=text_encoder, tokenizer=tokenizer,
            prompt="", device=embed_device, max_sequence_length=args.max_seq_len,
        ).to(device)

    if args.offload_text_encoder or args.cpu_offload:
        text_encoder.to("cpu")
        if pipe.text_encoder is not None:
            pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()

    with torch.inference_mode():
        result = pipe(
            prompt=None, prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
            height=args.height, width=args.width,
            max_sequence_length=args.max_seq_len, generator=generator, output_type="latent",
        )
    latents = result.images if hasattr(result, "images") else result[0]

    if args.skip_decode:
        print("Skipping VAE decode.")
        return

    if hasattr(pipe.vae, "_hf_hook") and hasattr(pipe.vae._hf_hook, "execution_device"):
        vae_device = pipe.vae._hf_hook.execution_device
    else:
        vae_device = next(pipe.vae.parameters()).device
    latents = latents.to(dtype=pipe.vae.dtype, device=vae_device)
    with torch.inference_mode():
        decoded = pipe.vae.decode(latents, return_dict=False)[0]
    image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]

    t_end = time.perf_counter()
    print(f"Wall clock: {(t_end - t_start)*1000:.1f} ms (tokenize + encode + denoise + VAE)")

    image.save(args.output)
    print(f"Saved image to {args.output}")


if __name__ == "__main__":
    main()
