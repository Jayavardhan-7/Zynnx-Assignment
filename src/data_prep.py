"""
src/data_prep.py
---------------------------------
Download & preprocess the AI4Bharat IndicTTS-Hindi dataset for
fine-tuning Sesame CSM-1B with Unsloth + LoRA.

Pipeline:
    1. Load SPRINGLab/IndicTTS-Hindi from the HF Hub
    2. Normalize Hindi (Devanagari) transcripts
    3. Resample audio to the model's target sample rate (24 kHz)
    4. Quality-filter clips (duration / empty text / silence)
    5. Format into CSM's chat/turn structure
    6. Train/validation split
    7. Save to disk (Arrow) for the training script to consume
"""

import re
import os
import argparse
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from datasets import load_dataset, Audio, DatasetDict

# Optional but recommended for robust Indic normalization.
# pip install indic-nlp-library
try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    _HAS_INDIC = True
    print("DONE")
except Exception:
    _HAS_INDIC = False
    print("fail")