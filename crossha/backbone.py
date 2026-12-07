"""Local frozen Qwen2-VL inference. Images and assistant replies travel together."""
from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLConfig, Qwen2VLForConditionalGeneration


@dataclass
class Turn:
    image: Image.Image
    reply: str


def encode_turn(processor, instruction, image, history, prefix):
    messages, images = [], []
    # OpenHA attaches the prompt to the oldest retained user frame.
    for index, turn in enumerate([*history, Turn(image, "")]):
        prompt = prefix + "\n" + instruction if index == 0 else ""
        content = [{"type": "text", "text": prompt}, {"type": "image"}]
        messages.append({"role": "user", "content": content})
        images.append(turn.image.convert("RGB"))
        if index < len(history):
            messages.append({"role": "assistant", "content": turn.reply})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=images, return_tensors="pt")


class FrozenPolicy:
    def __init__(self, model, processor, prefix, max_tokens=128):
        self.model = model.eval().requires_grad_(False)
        self.processor = processor
        self.prefix = prefix
        self.max_tokens = max_tokens

    @classmethod
    def load(cls, path, prefix, device="cpu", max_tokens=128):
        processor = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
        config_data, _ = Qwen2VLConfig.get_config_dict(path, local_files_only=True)
        # OpenHA exports the decoder fields twice. The pinned Transformers
        # version only builds a typed decoder config from top-level fields.
        if "text_config" not in Qwen2VLConfig.sub_configs:
            decoder = config_data.pop("text_config", None)
            if isinstance(decoder, dict):
                config_data = {**decoder, **config_data}
        config = Qwen2VLConfig.from_dict(config_data)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            path, config=config, local_files_only=True, torch_dtype="auto", attn_implementation="eager"
        ).to(device)
        return cls(model, processor, prefix, max_tokens)

    @torch.inference_mode()
    def decide(self, instruction, image, history):
        batch = encode_turn(self.processor, instruction, image, history, self.prefix)
        batch = batch.to(self.model.device)
        tokens = self.model.generate(**batch, do_sample=False, max_new_tokens=self.max_tokens)
        new_tokens = tokens[0, batch.input_ids.shape[1]:]
        tokenizer = self.processor.tokenizer
        stop = self.model.generation_config.eos_token_id
        stop_ids = set(stop if isinstance(stop, list) else [stop])
        stop_ids.add(tokenizer.pad_token_id)
        ids = new_tokens.tolist()
        while ids and ids[-1] in stop_ids:
            ids.pop()
        # Grounding delimiters and reserved action tokens carry action semantics.
        return tokenizer.decode(ids, skip_special_tokens=False).strip()
