# -*- coding: utf-8 -*-
"""Carregamento do modelo TFLite e pré-processamento — partilhado pela app e pelo script de verificação,
para garantir que a imagem é tratada na app exatamente como na verificação no conjunto de teste."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter

MODEL_DIR = Path(__file__).parent / "model"


def load_model(model_dir=MODEL_DIR):
    info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
    interpreter = Interpreter(model_path=str(model_dir / "ecosort.tflite"))
    interpreter.allocate_tensors()
    return interpreter, info


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    """Igual ao treino: orientação EXIF, RGB, redimensionamento direto para size×size (bilinear),
    valores 0–255 (a normalização está dentro do modelo)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32)[None, ...]


def predict(interpreter, x: np.ndarray) -> np.ndarray:
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()
    return interpreter.get_tensor(out["index"])[0]
