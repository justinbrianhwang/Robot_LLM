"""Local VLM policy: Qwen2.5-VL-7B sees an RGB frame + instruction and emits a
structured, discrete action (zero-shot, no fine-tuning).

The action space is intentionally ABSTRACTED (high-level primitives), not raw
23-DoF torques -- a text/vision LLM cannot zero-shot continuous high-DoF control,
so the loop maps these primitives to a Cartesian end-effector controller + grasp.
"""

import json
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

PRIMITIVES = [
    "move_left", "move_right", "move_forward", "move_back",
    "move_up", "move_down", "grasp", "release", "done",
]

SYSTEM = (
    "You are a control policy for a Franka robot arm with a dexterous LEAP hand. "
    "You see a camera image of the scene. Choose ONE next action to accomplish the task. "
    "Respond with ONLY a JSON object: "
    '{"primitive": <one of ' + ", ".join(PRIMITIVES) + '>, "reason": <short string>}. '
    "Directions are in the camera/world frame. Use 'grasp' to close the fingers on an "
    "object once the hand is at it, 'release' to open, and 'done' when the task is complete."
)


class VLMPolicy:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=device,
        )
        self.model.eval()

    @torch.no_grad()
    def predict_action(self, rgb: np.ndarray, instruction: str) -> dict:
        """rgb: (H,W,3) uint8 array. Returns {'primitive':..., 'reason':...}."""
        image = Image.fromarray(rgb)
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Task: {instruction}\nWhat is the next action?"},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self.device)

        generated = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        trimmed = generated[:, inputs.input_ids.shape[1]:]
        out = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return self._parse(out)

    GROUND_SYS = (
        "You are a precise visual grounding system. Given an image, locate the requested "
        "object and output ONLY JSON: {\"x\": <fraction 0..1 of image width>, "
        "\"y\": <fraction 0..1 of image height>} for the object's CENTER. "
        "x increases to the right, y increases downward."
    )

    @torch.no_grad()
    def locate_target(self, rgb: np.ndarray, what: str = "the red cube"):
        """Return (fx, fy) normalized [0,1] pixel of the object's center, or None."""
        image = Image.fromarray(rgb)
        messages = [
            {"role": "system", "content": self.GROUND_SYS},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"Where is {what}? Output JSON only."},
            ]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.device)
        generated = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        trimmed = generated[:, inputs.input_ids.shape[1]:]
        out = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        h, w = rgb.shape[0], rgb.shape[1]

        # Qwen2.5-VL grounding returns bbox_2d=[x1,y1,x2,y2] in input-image pixels
        bb = re.search(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)', out)
        if bb:
            x1, y1, x2, y2 = (float(bb.group(i)) for i in range(1, 5))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            return (min(max(cx / w, 0.0), 1.0), min(max(cy / h, 0.0), 1.0))

        # fallback: explicit point {"x":..,"y":..} (pixels or fractions)
        pt = re.search(r'"x"\s*:\s*([\d.]+).*?"y"\s*:\s*([\d.]+)', out, re.DOTALL)
        if pt:
            px, py = float(pt.group(1)), float(pt.group(2))
            if px > 1.0 or py > 1.0:  # absolute pixels
                px, py = px / w, py / h
            return (min(max(px, 0.0), 1.0), min(max(py, 0.0), 1.0))
        return None

    @torch.no_grad()
    def locate_bbox(self, rgb: np.ndarray, what: str = "the red ball"):
        """Return the object's bounding box as normalized (x1,y1,x2,y2), or None.
        The bottom-center of the box is the object's table-contact point, which
        unprojects to its true ground xy far more accurately than the center at
        an oblique camera angle."""
        image = Image.fromarray(rgb)
        messages = [
            {"role": "system", "content": self.GROUND_SYS},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"Where is {what}? Output JSON only."},
            ]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.device)
        generated = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        out = self.processor.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                          skip_special_tokens=True)[0]
        h, w = rgb.shape[0], rgb.shape[1]
        bb = re.search(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)', out)
        if bb:
            x1, y1, x2, y2 = (float(bb.group(i)) for i in range(1, 5))
            return (x1 / w, y1 / h, x2 / w, y2 / h)
        return None

    @staticmethod
    def _parse(text: str) -> dict:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        action = {"primitive": "done", "reason": "parse_failed", "raw": text}
        if m:
            try:
                obj = json.loads(m.group(0))
                prim = str(obj.get("primitive", "done")).strip()
                if prim not in PRIMITIVES:
                    prim = "done"
                action = {"primitive": prim, "reason": str(obj.get("reason", "")), "raw": text}
            except json.JSONDecodeError:
                pass
        return action


if __name__ == "__main__":
    # quick self-test on a blank image (after weights are downloaded)
    policy = VLMPolicy()
    dummy = np.full((480, 640, 3), 128, dtype=np.uint8)
    print(policy.predict_action(dummy, "pick up the red cube"))
