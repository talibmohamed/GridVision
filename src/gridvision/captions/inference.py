"""Pixel-only local model adapters and synchronized CUDA measurements."""

import os
import time

from gridvision.captions.assets import local_asset
from gridvision.captions.settings import QWEN_PROMPT


def generation_options(settings):
    return {"do_sample": False, "num_beams": 1, "max_new_tokens": settings.max_new_tokens}


class Adapter:
    def __init__(self, config, name):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_MODULES_CACHE"] = str(config.project_root / ".cache/hf-modules")
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
            BlipForConditionalGeneration,
            BlipProcessor,
        )

        if config.device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Caption benchmark requires real CUDA execution")
        snapshot, self.asset = local_asset(config, name)
        started = time.perf_counter()
        self.name, self.settings = name, config.captioning
        self.prompt = "" if name == "blip-base" else config.captioning.task
        common = {"local_files_only": True, "torch_dtype": torch.float16}
        if name == "blip-base":
            self.processor = BlipProcessor.from_pretrained(snapshot, local_files_only=True)
            self.model = BlipForConditionalGeneration.from_pretrained(snapshot, **common)
        elif name.startswith("florence"):
            self.processor = AutoProcessor.from_pretrained(
                snapshot, local_files_only=True, trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                snapshot, trust_remote_code=True, attn_implementation="eager", **common
            )
        elif name == "qwen-3b":
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.prompt = QWEN_PROMPT
            self.processor = AutoProcessor.from_pretrained(
                snapshot, local_files_only=True, min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28
            )
            self.processor.tokenizer.padding_side = "left"
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                snapshot, attn_implementation="sdpa", **common
            )
        else:
            raise ValueError(f"Unknown caption model: {name}")
        self.model = self.model.to("cuda").eval()
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started

    def profile(self):
        return {
            "model": self.name,
            "revision": self.asset["revision"],
            "repository": self.asset["repository"],
            "code_revision": self.asset["code_revision"],
            "prompt": self.prompt,
            "generation": generation_options(self.settings),
            "precision": "float16",
            "attention": "eager" if self.name.startswith("florence") else "sdpa/default",
            "processor": self.processor.image_processor.to_dict(),
            "model_generation_config": self.model.generation_config.to_dict(),
            "parameter_count": sum(p.numel() for p in self.model.parameters()),
        }

    def generate(self, images):
        """Only RGB pixels enter this method; no record, path, class or ID argument."""
        import torch

        for image in images:
            if image.mode != "RGB" or image.info or getattr(image, "filename", None):
                raise ValueError("Adapter requires metadata-free RGB pixels")
        torch.cuda.synchronize()
        started = time.perf_counter()
        if self.name == "blip-base":
            inputs = self.processor(images=images, return_tensors="pt")
        elif self.name.startswith("florence"):
            inputs = self.processor(
                images=images, text=[self.prompt] * len(images), return_tensors="pt", padding=True
            )
        else:
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": self.prompt}],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                images=images, text=[text] * len(images), return_tensors="pt", padding=True
            )
        inputs = {
            k: v.to(device="cuda", dtype=torch.float16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        torch.cuda.synchronize()
        generation_started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **generation_options(self.settings))
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter() - generation_started
        if self.name == "qwen-3b":
            outputs = outputs[:, inputs["input_ids"].shape[1] :]
        texts = self.processor.batch_decode(
            outputs, skip_special_tokens=not self.name.startswith("florence")
        )
        captions = [
            self.processor.post_process_generation(text, task=self.prompt, image_size=image.size)[
                self.prompt
            ]
            if self.name.startswith("florence")
            else text.strip()
            for text, image in zip(texts, images, strict=True)
        ]
        return (
            captions,
            texts,
            {
                "generation_seconds": generation_seconds,
                "adapter_seconds": time.perf_counter() - started,
                "output_tokens": [
                    int((row != self.processor.tokenizer.pad_token_id).sum()) for row in outputs
                ],
                "pixel_tensor_shape": list(inputs["pixel_values"].shape),
            },
        )
