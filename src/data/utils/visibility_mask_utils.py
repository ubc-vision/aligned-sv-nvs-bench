#!/usr/bin/env python3

import logging
from pathlib import Path
from typing import List, Optional
import torch
import argparse

logger = logging.getLogger(__name__)

try:
    torch.serialization.add_safe_globals([argparse.Namespace])
except:
    pass

# https://huggingface.co/pablovela5620/DUSt3R_ViTLarge_BaseDecoder_512_dpt/resolve/main/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
import os as _os
DEFAULT_DUST3R_CHECKPOINT = _os.environ.get(
    "DUST3R_CHECKPOINT",
    str(Path(__file__).resolve().parents[3] / "assets" / "raw" / "checkpoints" / "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"),
)


def load_model(model_path: Optional[str] = None, device: Optional[torch.device] = None) -> torch.nn.Module:
    """
    Load DUSt3R model with default checkpoint if none provided.
    
    Args:
        model_path: Path to DUSt3R model checkpoint. If None, uses default.
        device: Device to load model on. If None, auto-detects CUDA availability.
    
    Returns:
        Loaded DUSt3R model
    """
    if model_path is None:
        model_path = DEFAULT_DUST3R_CHECKPOINT
        logger.info(f"Using default DUSt3R checkpoint: {model_path}")
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Loading DUSt3R model from: {model_path}")

    try:
        from dust3r.model import AsymmetricCroCo3DStereo, load_model as _dust3r_load_local
        if _os.path.isfile(model_path):
            # Trusted local DUSt3R checkpoint. HF from_pretrained rejects a local
            # .pth path, and dust3r's own loader calls torch.load, which defaults to
            # weights_only=True in torch>=2.6 and trips on the argparse.Namespace in
            # the checkpoint. Force weights_only=False around the trusted local load.
            _orig_load = torch.load
            torch.load = lambda *a, **k: _orig_load(*a, **{**k, "weights_only": False})
            try:
                model = _dust3r_load_local(model_path, device)
            finally:
                torch.load = _orig_load
        else:
            model = AsymmetricCroCo3DStereo.from_pretrained(model_path).to(device)
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Failed to load DUSt3R model: {e}")
        raise
