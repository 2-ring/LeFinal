"""One structured question to Astra about camera images: prompt + images in, a JSON object out."""

from __future__ import annotations

import base64
import json
from functools import cache

import cv2
import numpy as np

from autotune.paths import openai_api_key

MODEL = "gpt-6.2-astra"


@cache
def _client():
    from openai import OpenAI
    return OpenAI(api_key=openai_api_key())


def image_part(image, detail: str = "high") -> dict:
    jpeg = image if isinstance(image, (bytes, bytearray)) else cv2.imencode(".jpg", image)[1].tobytes()
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}",
            "detail": detail}


def ask_json(prompt: str, images: dict[str, np.ndarray | bytes], *, effort: str = "low", model: str = MODEL,
             detail: str = "high") -> dict:
    """Ask with labelled images; returns the parsed JSON object (raises ValueError if it is not one)."""
    content = [{"type": "input_text", "text": prompt}]
    for name, image in images.items():
        content += [{"type": "input_text", "text": f"Camera: {name}"}, image_part(image, detail)]
    response = _client().responses.create(model=model, reasoning={"effort": effort}, store=False,
                                          text={"format": {"type": "json_object"}},
                                          input=[{"role": "user", "content": content}])
    data = json.loads(response.output_text)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {response.output_text[:200]}")
    return data
