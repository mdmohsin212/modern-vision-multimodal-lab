import os
import re
import json
from contextlib import asynccontextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from peft import PeftModel
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from transformers import (
    AutoProcessor, BitsAndBytesConfig, GenerationConfig,
    Qwen3VLForConditionalGeneration
)

ROOT = Path(os.getenv("MLLM_ROOT", "/content/drive/MyDrive/MLLM"))
PILOT = ROOT / "section_d/outputs/sft_pilot_v1"
RECIPE = Path(os.getenv("RECIPE_PATH", str(PILOT / "recipe.json")))
ADAPTER = Path(os.getenv("ADAPTER_PATH", str(PILOT / "llm_lora/best_adapter")))

DEVICE = torch.device("cuda:0")
MIB = 1024**2
MAX_FILE_BYTES = 5 * MIB
MAX_PIXELS = 8_000_000
MAX_CONTEXT = 2048
MAX_OUTPUT = 128
VISUAL_BUDGET = {"vqa": 128, "receipt": 768}
MIMES = {"JPEG": "image/jpeg", "PNG": "image/png"}
