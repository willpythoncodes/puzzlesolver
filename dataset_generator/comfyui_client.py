"""ComfyUI REST client for generating source images.

Submits text-to-image workflows to a running ComfyUI server,
polls for completion, and downloads the generated image.
"""

from __future__ import annotations

import io
import json
import random
import time
import urllib.request
import urllib.error
from typing import Optional

import cv2
import numpy as np


class ComfyUIClient:
    """REST client for ComfyUI image generation API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8188",
        timeout: int = 600,
        poll_interval: float = 2.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.poll_interval = poll_interval

    def test_connection(self) -> dict:
        """Test connection to ComfyUI. Returns system stats or raises."""
        url = f"{self.base_url}/system_stats"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 768,
        height: int = 560,
        seed: int = -1,
        steps: int = 25,
        cfg: float = 7.0,
        checkpoint: str = "DreamShaper_8_pruned.safetensors",
    ) -> np.ndarray:
        """Generate an image via ComfyUI and return it as a BGR numpy array.

        Args:
            prompt: Positive text prompt.
            negative_prompt: Negative text prompt.
            width: Image width (must be multiple of 8).
            height: Image height (must be multiple of 8).
            seed: Random seed (-1 for random).
            steps: Number of sampling steps.
            cfg: Classifier-free guidance scale.
            checkpoint: Model checkpoint filename.

        Returns:
            BGR numpy array of the generated image.
        """
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)

        # Round to nearest 8
        width = (width // 8) * 8
        height = (height // 8) * 8

        workflow = self._build_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            cfg=cfg,
            checkpoint=checkpoint,
        )

        prompt_id = self._submit_prompt(workflow)
        output_info = self._wait_for_result(prompt_id)
        image_bgr = self._download_image(output_info)
        return image_bgr

    def _build_workflow(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
        steps: int,
        cfg: float,
        checkpoint: str,
    ) -> dict:
        """Build the ComfyUI workflow JSON."""
        return {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": checkpoint},
            },
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["1", 1]},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": negative_prompt, "clip": ["1", 1]},
            },
            "4": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "5": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": ["4", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler_ancestral",
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            "6": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
            },
            "7": {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["6", 0],
                    "filename_prefix": "puzzle_dataset",
                },
            },
        }

    def _submit_prompt(self, workflow: dict) -> str:
        """Submit a workflow to ComfyUI and return the prompt ID."""
        payload = json.dumps({"prompt": workflow}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/prompt",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
        return result["prompt_id"]

    def _wait_for_result(self, prompt_id: str) -> dict:
        """Poll ComfyUI until the generation is complete.

        Returns the output info dict with filename, subfolder, type.
        """
        url = f"{self.base_url}/history/{prompt_id}"
        t0 = time.time()

        while time.time() - t0 < self.timeout:
            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    history = json.loads(resp.read())

                if prompt_id in history:
                    entry = history[prompt_id]
                    if entry.get("status", {}).get("completed", False) or \
                       "outputs" in entry:
                        outputs = entry.get("outputs", {})
                        # Find the SaveImage node output
                        for node_id, node_output in outputs.items():
                            if "images" in node_output:
                                return node_output["images"][0]
                        raise RuntimeError(
                            f"No image output found in completed prompt {prompt_id}"
                        )
            except urllib.error.URLError:
                pass

            time.sleep(self.poll_interval)

        raise TimeoutError(
            f"ComfyUI generation timed out after {self.timeout}s"
        )

    def _download_image(self, image_info: dict) -> np.ndarray:
        """Download a generated image from ComfyUI and return as BGR array."""
        filename = image_info["filename"]
        subfolder = image_info.get("subfolder", "")
        img_type = image_info.get("type", "output")

        params = urllib.parse.urlencode({
            "filename": filename,
            "subfolder": subfolder,
            "type": img_type,
        })
        url = f"{self.base_url}/view?{params}"

        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            img_bytes = resp.read()

        # Decode PNG/JPEG bytes to numpy array
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to decode image from {filename}")
        return image
