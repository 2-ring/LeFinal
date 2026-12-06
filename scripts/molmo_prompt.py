"""Count valid input tokens for the pinned two-camera SO-101 deployment."""

from functools import lru_cache

import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from lerobot.policies.molmoact2.processor_molmoact2 import (
    _build_discrete_state_string,
    _build_robot_text,
    _load_local_molmoact2_processor,
    _normalize_question_text,
)

LIMIT = 576
MODEL = "allenai/MolmoAct2-SO100_101"
REVISION = "152569fe57914d97be91055800035f54e250d009"


class MolmoPromptBudget:
    def __init__(self):
        files = ["config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json"]
        try:
            path = snapshot_download(MODEL, revision=REVISION, allow_patterns=files, local_files_only=True)
        except LocalEntryNotFoundError:
            path = snapshot_download(MODEL, revision=REVISION, allow_patterns=files)
        processor = _load_local_molmoact2_processor(path)
        self.tokenizer = processor.tokenizer
        # Each of the six discretized joints occupies exactly one special token.
        self.state = _build_discrete_state_string(np.zeros(6), 256)
        # For this contract image expansion depends only on the two image shapes.
        # Measure its contribution, including BOS, once outside the control loop.
        sample = self.prompt("pick up")
        view = np.zeros((224, 224, 3), dtype=np.uint8)
        packed = processor(text=[sample], images=[view, view], return_tensors="pt",
                           padding=True, pad_to_multiple_of=8)
        self.image_and_bos_tokens = int(packed["attention_mask"].sum()) - len(self.tokenizer.encode(sample))

    def prompt(self, instruction):
        normalized = _normalize_question_text(instruction)
        if "<|" in normalized:
            raise ValueError("Molmo instruction contains a reserved model token delimiter")
        return _build_robot_text(task=normalized, discrete_state_string=self.state,
                                 setup_type="single so100/so101 robotic arm in molmoact2",
                                 control_mode="absolute joint pose", add_setup_tokens=True,
                                 add_control_tokens=True, num_images=2)

    def count(self, instruction):
        return self.image_and_bos_tokens + len(self.tokenizer.encode(self.prompt(instruction)))


@lru_cache(maxsize=1)
def prompt_budget():
    return MolmoPromptBudget()
