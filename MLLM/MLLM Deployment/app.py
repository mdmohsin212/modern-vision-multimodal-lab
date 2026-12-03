import os
import re
import json
import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from threading import Lock, Event, Thread
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from peft import PeftModel
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from fastapi.responses import StreamingResponse
from transformers import (
    AutoProcessor, BitsAndBytesConfig, GenerationConfig, Qwen3VLForConditionalGeneration, 
    TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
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

class BodyLimit:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit
    
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        seen = 0
        async def bounded_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.limit:
                    raise HTTPException(413, "Request body exceeds 6 MiB.")
            return message

        await self.app(scope, bounded_receive, send)


class ReceiptFields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    company: str | None
    date: str | None
    total: str | None


@asynccontextmanager
async def lifespan(app):
    if not torch.cuda.is_available():
        raise RuntimeError("Start this service in a GPU runtime.")
    
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
    model_id, revision = recipe["model_id"], recipe["revision"]
    state = app.state
    state.doc_prompt = recipe["task"]["prompt"]
    state.gpu_slot = Lock()
    state.processor = AutoProcessor.from_pretrained(
        model_id, revision=revision, use_fast=False
    )
    
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False
        ),
    )
    state.model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False).eval()
    del base
    try:
        yield
    finally:
        del state.model
        torch.cuda.empty_cache()


app = FastAPI(title="Section F — Qwen Image API", lifespan=lifespan)
app.add_middleware(BodyLimit, limit=6 * MIB)

def decode_upload(file):
    if file.content_type not in MIMES.values():
        raise HTTPException(415, "Upload a JPEG or PNG.")

    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "Image exceeds 5 MiB.")

    try:
        with Image.open(BytesIO(data)) as image:
            if MIMES.get(image.format) != file.content_type:
                raise HTTPException(415, "Image format does not match Content-Type.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 8 million decoded pixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(415, "Upload a single-frame image.")
            return image.convert("RGB")
        
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image is too large to decode.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Invalid image.") from exc


def parse_receipt(answer):
    text = answer.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    try:
        fields = ReceiptFields.model_validate_json(fence[1] if fence else text)
    except ValidationError as exc:
        raise HTTPException(502, "Model returned invalid receipt JSON.") from exc
    return fields.model_dump(), fence is not None


@torch.inference_mode()
def generate_one(state, image, prompt, mode, max_new_tokens, **generation_extras):
    if not state.gpu_slot.acquire(blocking=False):
        raise HTTPException(503, "GPU is busy. Retry shortly.")

    try:
        model, processor = state.model, state.processor
        img_proc = processor.image_processor
        px_per_token = (img_proc.patch_size * img_proc.merge_size) ** 2
        budget = VISUAL_BUDGET[mode]

        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}]
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            batch = processor(
                text=[text], images=[image], return_tensors="pt",
                add_special_tokens=False,
                images_kwargs={"size": {
                    "shortest_edge": 64 * px_per_token,
                    "longest_edge": budget * px_per_token
                }}
            )
        except ValueError as exc:
            raise HTTPException(422, "Image or prompt cannot be processed.") from exc

        input_tokens = batch["input_ids"].shape[1]
        visual_tokens = (batch["input_ids"] == model.config.image_token_id).sum().item()

        if visual_tokens > budget:
            raise HTTPException(422, "Visual token budget exceeded.")
        context_limit = min(MAX_CONTEXT, model.config.text_config.max_position_embeddings)
        
        if input_tokens + max_new_tokens > context_limit:
            raise HTTPException(422, "Input plus output budget exceeds context limit.")

        config = GenerationConfig(
            do_sample=False, use_cache=True, max_new_tokens=max_new_tokens,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id
        )
        batch = batch.to(DEVICE)
        
        adapter_context = model.disable_adapter() if mode == "vqa" else nullcontext()
        with adapter_context:
            output = model.generate(
                **batch,
                generation_config=config,
                use_model_defaults=False,
                **generation_extras
            )
            ids = output[0, input_tokens:].tolist()

        answer = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        return answer, {
            "input_tokens": input_tokens,
            "visual_tokens": visual_tokens,
            "output_tokens": len(ids)
        }
    finally:
        state.gpu_slot.release()


def handle_request(state, upload, prompt, mode, max_new_tokens):
    image = decode_upload(upload)
    question = state.doc_prompt if mode == "receipt" else prompt
    answer, usage = generate_one(state, image, question, mode, max_new_tokens)
    result = {"mode": mode, "usage": usage}

    if mode == "receipt":
        fields, cleaned = parse_receipt(answer)
        return {**result, "fields": fields, "used_fence_cleanup": cleaned}

    return {**result, "answer": answer}


@app.get("/health")
def health():
    return {"ready": True, "device": "cuda:0", "loading": "nf4"}


@app.post("/predict")
async def predict(
    request: Request,
    image: Annotated[UploadFile, File()],
    mode: Annotated[Literal["vqa", "receipt"], Form()] = "vqa",
    prompt: Annotated[str, Form(max_length=800)] = "",
    max_new_tokens: Annotated[int, Form(ge=1, le=MAX_OUTPUT)] = MAX_OUTPUT
):
    form = await request.form()
    files = [key for key, value in form.multi_items()
             if isinstance(value, StarletteUploadFile)]
    if files != ["image"]:
        raise HTTPException(422, "Send exactly one image field.")

    prompt = prompt.strip()
    if mode == "vqa" and not prompt:
        raise HTTPException(422, "VQA mode requires a prompt.")
    if mode == "receipt" and prompt:
        raise HTTPException(422, "Receipt mode uses the preset extraction prompt.")

    return await run_in_threadpool(handle_request, request.app.state, image, prompt, mode, max_new_tokens)


class StopStream(StoppingCriteria):
    def __init__(self, cancel, seconds):
        self.cancel = cancel
        self.deadline = time.monotonic() + seconds
        self.reason = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.cancel.is_set():
            self.reason = "disconnect"
        elif time.monotonic() >= self.deadline:
            self.reason = "timeout"

        if self.reason:
            print("stream_stop:", self.reason, flush=True)

        return torch.full((input_ids.shape[0],), bool(self.reason), dtype=torch.bool, device=input_ids.device)


@app.post("/predict/stream")
async def predict_stream(
    request: Request,
    image: Annotated[UploadFile, File()],
    prompt: Annotated[str, Form(min_length=1, max_length=800)],
    mode: Annotated[Literal["vqa"], Form()] = "vqa",
    max_new_tokens: Annotated[int, Form(ge=1, le=MAX_OUTPUT)] = 64,
    deadline_s: Annotated[float, Form(ge=0.001, le=60)] = 30
):
    form = await request.form()
    files = [k for k, v in form.multi_items()
             if isinstance(v, StarletteUploadFile)]
    if files != ["image"] or not prompt.strip():
        raise HTTPException(422, "Send one image and a nonempty VQA prompt.")

    picture = await run_in_threadpool(decode_upload, image)
    state = request.app.state
    loop, events = asyncio.get_running_loop(), asyncio.Queue()
    cancel = Event()
    stop = StopStream(cancel, deadline_s)

    def post(kind, **data):
        loop.call_soon_threadsafe(events.put_nowait, {"type": kind, **data})

    class Words(TextIteratorStreamer):
        def on_finalized_text(self, text, stream_end=False):
            if text:
                post("text", text=text)

    def worker():
        try:
            words = Words(state.processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
            _, usage = generate_one(
                state, picture, prompt.strip(), mode, max_new_tokens,
                streamer=words, stopping_criteria=StoppingCriteriaList([stop])
            )
            
            if stop.reason == "timeout":
                post("error", code=504, detail="Generation timed out.")
            elif not cancel.is_set():
                post("done", usage=usage)
        except HTTPException as exc:
            post("error", code=exc.status_code, detail=exc.detail)
        except Exception:
            logging.exception("Stream generation failed")
            post("error", code=500, detail="Generation failed.")
        finally:
            picture.close()

    Thread(target=worker, daemon=True).start()
    try:
        while True:
            if await request.is_disconnected():
                raise HTTPException(499, "Client disconnected.")
            try:
                first = await asyncio.wait_for(events.get(), timeout=0.1)
                break
            except asyncio.TimeoutError:
                continue
        if first["type"] == "error":
            raise HTTPException(first["code"], first["detail"])
    except BaseException:
        cancel.set()
        raise

    async def lines():
        event = first
        while True:
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if event["type"] != "text":
                return
            event = await events.get()

    class Response(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                cancel.set()

    return Response(lines(), media_type="application/x-ndjson")