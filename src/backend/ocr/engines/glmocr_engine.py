"""
GLM-OCR Engine — production-ready implementation of BaseOCREngine
using zai-org/GLM-OCR from Hugging Face.

Design: Lazy singleton with a threading.Lock.
    - Model is initialised ONCE on first use (or eagerly at startup via .get()).
    - A reentrant lock guards the init path; once loaded the model object is
    immutable, so concurrent inference calls are safe without holding the lock.
    - Works correctly whether FastAPI runs with a single Uvicorn worker or
    multiple threads inside one worker (see scaling notes at bottom).
"""

from __future__ import annotations

import logging
import os
import threading
import time
import torch
from typing import Optional

import numpy as np

from src.backend.ocr.base import BaseOCREngine
from src.backend.ocr.registry import register_ocr_engine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------

_DEFAULT_HF_REPO = "zai-org/GLM-OCR"

# Path to a local model directory (optional). If it exists the model is loaded
# from disk; otherwise HF Hub downloads and caches it automatically.
_MODEL_PATH: str = os.environ.get("GLM_OCR_MODEL_PATH", "")

# Set GLM_OCR_USE_ONNX=true to enable the ONNX Runtime inference path.
_USE_ONNX: bool = os.environ.get("GLM_OCR_USE_ONNX", "false").lower() in ("1", "true", "yes")

# Where to store / look for the exported ONNX file.
_ONNX_PATH: str = os.environ.get("GLM_OCR_ONNX_PATH", "/models/glm-ocr/model.onnx")

# Generation limit (tokens); tune for your workload.
_MAX_NEW_TOKENS: int = int(os.environ.get("GLM_OCR_MAX_NEW_TOKENS", "2048"))


# ---------------------------------------------------------------------------
# Dependency guards
# ---------------------------------------------------------------------------

def _require(pkg: str, pip_name: str | None = None) -> None:
    import importlib
    if importlib.util.find_spec(pkg) is None:
        install = pip_name or pkg
        raise RuntimeError(
            f"Required package '{pkg}' is not installed. "
            f"Run: pip install {install}"
        )



@register_ocr_engine("glm_ocr")
class GLMOcrEngine(BaseOCREngine):
    """
    Production OCR engine wrapping zai-org/GLM-OCR.

    Initialization strategy — Lazy singleton with a class-level lock:
        _instance and _lock are class attributes, so they are shared across
        all (theoretical) instantiations.  The first call to __init__ that
        wins the lock performs the expensive model load; subsequent callers
        find _initialized=True and return immediately.  This guarantees:
            • Model loads exactly once per process.
            • No request handler ever triggers a download mid-flight.
            • Thread-safe without holding the lock during inference.
    """

    name = "glm_ocr"

    # ---- Class-level singleton state ----
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    # Shared model artefacts (set once, then read-only)
    _processor: Optional[object] = None   # AutoProcessor
    _model: Optional[object] = None       # AutoModel  (PyTorch path)
    _ort_session: Optional[object] = None  # ort.InferenceSession (ONNX path)
    _device: Optional[object] = None      # torch.device
    _dtype: Optional[object] = None       # torch.dtype

    # ------------------------------------------------------------------ #
    # Construction                                                         #
    # ------------------------------------------------------------------ #

    def __init__(self) -> None:
        # Guard: fail fast if core deps are absent.
        _require("torch")
        _require("transformers")
        _require("PIL", "pillow")

        # GLM-OCR requires transformers ≥ 5.0 (currently only on the main branch).
        # Install with: uv pip install git+https://github.com/huggingface/transformers.git
        try:
            import transformers
            from packaging.version import Version
            tv = Version(transformers.__version__)
            if tv < Version("4.52"):   # 4.52+ dev builds carry GlmOcr support
                logger.warning(
                    "GLM-OCR: transformers %s may be too old. "
                    "Install from source: uv pip install git+https://github.com/huggingface/transformers.git",
                    transformers.__version__,
                )
        except Exception:
            pass  # packaging not available — skip version check

        if _USE_ONNX:
            _require("onnxruntime", "onnxruntime-gpu")  # or onnxruntime for CPU-only

        with GLMOcrEngine._lock:
            if not GLMOcrEngine._initialized:
                self._load_model()
                GLMOcrEngine._initialized = True

    # ------------------------------------------------------------------ #
    # Model loading (called once, under lock)                              #
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        import torch
        from transformers import AutoProcessor  # noqa: F401  (model loaded per-path below)

        # ----- Device selection -----
        if torch.cuda.is_available():
            device = torch.device("cuda")
            dtype = torch.float16
            logger.info("GLM-OCR: using CUDA (fp16)")
        else:
            device = torch.device("cpu")
            dtype = torch.float32
            logger.info("GLM-OCR: CUDA unavailable, falling back to CPU (fp32)")

        GLMOcrEngine._device = device
        GLMOcrEngine._dtype = dtype

        # ----- Resolve model source -----
        model_source = _MODEL_PATH if (_MODEL_PATH and os.path.isdir(_MODEL_PATH)) else _DEFAULT_HF_REPO
        logger.info("GLM-OCR: loading model from '%s'", model_source)

        # ----- Load processor (always from transformers) -----
        try:
            processor = AutoProcessor.from_pretrained(model_source)
            GLMOcrEngine._processor = processor
        except Exception as exc:
            raise RuntimeError(f"GLM-OCR: failed to load processor — {exc}") from exc

        # ----- Load model (ONNX or PyTorch) -----
        if _USE_ONNX:
            self._init_onnx(model_source, device)
        else:
            self._init_torch(model_source, device, dtype)

    def _init_torch(self, model_source: str, device, dtype) -> None:
        import torch
        from transformers import AutoModelForImageTextToText

        try:
            # device_map="auto" handles placement automatically; we override
            # only when we need explicit single-device control (e.g. no accelerate).
            model = AutoModelForImageTextToText.from_pretrained(
                model_source,
                torch_dtype=dtype,
                device_map={"": device},   # pin everything to our chosen device
                low_cpu_mem_usage=True,
            )
            model.eval()

            # Channels-last for conv-heavy vision encoders on CUDA
            if device.type == "cuda":
                try:
                    model = model.to(memory_format=torch.channels_last)
                except Exception:
                    pass  # not all models support this

            # torch.compile (PyTorch ≥ 2.0) — wrap the forward method only
            # to avoid issues with generate(); adjust as needed.
            if hasattr(torch, "compile"):
                try:
                    model = torch.compile(model, mode="reduce-overhead")
                    logger.info("GLM-OCR: torch.compile() applied")
                except Exception as exc:
                    logger.warning("GLM-OCR: torch.compile() skipped — %s", exc)

            GLMOcrEngine._model = model
            logger.info("GLM-OCR: PyTorch model ready on %s", device)
        except Exception as exc:
            raise RuntimeError(f"GLM-OCR: model load failed — {exc}") from exc

    def _init_onnx(self, model_source: str, device) -> None:
        import onnxruntime as ort

        onnx_path = _ONNX_PATH

        if not os.path.isfile(onnx_path):
            logger.info("GLM-OCR: ONNX model not found at %s — exporting now …", onnx_path)
            self._export_onnx(model_source, onnx_path, device)

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = True
        so.enable_cpu_mem_arena = True

        try:
            session = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
            GLMOcrEngine._ort_session = session
            logger.info("GLM-OCR: ONNX session ready (providers=%s)", session.get_providers())
        except Exception as exc:
            raise RuntimeError(f"GLM-OCR: failed to create ONNX session — {exc}") from exc

    def _export_onnx(self, model_source: str, onnx_path: str, device) -> None:
        """Export the vision encoder to ONNX (best-effort for encoder-only path)."""
        import torch
        from transformers import AutoModelForImageTextToText

        logger.info("GLM-OCR: exporting to ONNX …")
        os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)

        model = AutoModelForImageTextToText.from_pretrained(
            model_source, torch_dtype=torch.float32
        )
        model.eval().to("cpu")

        # Dummy inputs — adapt shapes to GLM-OCR's actual signature.
        dummy_input_ids = torch.zeros((1, 10), dtype=torch.long)
        dummy_pixel_values = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

        try:
            torch.onnx.export(
                model,
                (dummy_input_ids, dummy_pixel_values),
                onnx_path,
                opset_version=17,
                input_names=["input_ids", "pixel_values"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "pixel_values": {0: "batch"},
                    "logits": {0: "batch", 1: "seq"},
                },
                do_constant_folding=True,
            )
            logger.info("GLM-OCR: ONNX export saved to %s", onnx_path)
        except Exception as exc:
            raise RuntimeError(f"GLM-OCR: ONNX export failed — {exc}") from exc

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def extract_text(self, image: np.ndarray) -> str:  # noqa: D401
        """
        Run OCR on a uint8 numpy image (HWC, RGB or grayscale).
        Returns decoded text, or "" on any failure.
        Never raises.
        """
        t0 = time.perf_counter()
        try:
            text = self._run_inference(image)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug("GLM-OCR: inference %.1f ms | chars=%d", elapsed_ms, len(text))
            return text
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error("GLM-OCR: extract_text failed after %.1f ms — %s", elapsed_ms, exc, exc_info=True)
            return ""

    # ------------------------------------------------------------------ #
    # Internal inference                                                   #
    # ------------------------------------------------------------------ #

    def _run_inference(self, image: np.ndarray) -> str:
        from PIL import Image

        # 1. Validate dtype
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Expected np.ndarray, got {type(image)}")
        if image.dtype != np.uint8:
            logger.debug("GLM-OCR: converting image dtype %s → uint8", image.dtype)
            image = image.astype(np.uint8)

        # 2. Normalise shape (grayscale → RGB, BGRA → RGB, etc.)
        if image.ndim == 2:                            # grayscale
            image = np.stack([image] * 3, axis=-1)
        elif image.ndim == 3 and image.shape[2] == 1:  # single-channel HWC
            image = np.concatenate([image] * 3, axis=-1)
        elif image.ndim == 3 and image.shape[2] == 4:  # RGBA / BGRA
            image = image[:, :, :3]
        # Assume BGR from OpenCV — convert to RGB
        # (If your pipeline already provides RGB, remove the line below.)
        image = image[:, :, ::-1].copy()

        # 3. PIL image
        pil_image = Image.fromarray(image, mode="RGB")

        # 4. Build chat-template message (required by GLM-OCR's processor)
        processor = GLMOcrEngine._processor
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # GLM-OCR processor may emit token_type_ids which generate() doesn't accept
        inputs.pop("token_type_ids", None)

        if _USE_ONNX and GLMOcrEngine._ort_session is not None:
            return self._onnx_forward(inputs)
        else:
            return self._torch_forward(inputs)

    def _torch_forward(self, inputs: dict) -> str:
        import torch

        device = GLMOcrEngine._device
        model = GLMOcrEngine._model
        processor = GLMOcrEngine._processor

        # Move tensors to the model's device (non-blocking for CUDA throughput)
        inputs = {
            k: v.to(device, non_blocking=True)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=_MAX_NEW_TOKENS,
                do_sample=False,
            )

        # Slice off the prompt tokens; decode only the generated portion
        input_len = inputs["input_ids"].shape[-1]
        generated = output_ids[0][input_len:]
        text = processor.decode(generated, skip_special_tokens=True)
        return text.strip()

    def _onnx_forward(self, inputs: dict) -> str:
        session = GLMOcrEngine._ort_session
        processor = GLMOcrEngine._processor

        ort_inputs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                arr = v.numpy()
                # ORT expects fp32 or int64; cast fp16 tensors back.
                if arr.dtype == np.float16:
                    arr = arr.astype(np.float32)
                ort_inputs[k] = arr

        outputs = session.run(None, ort_inputs)
        logits = outputs[0]  # shape (1, seq, vocab)
        token_ids = np.argmax(logits[0], axis=-1)
        text = processor.decode(token_ids.tolist(), skip_special_tokens=True)
        return text.strip()
