# Fine-Tuning Sesame CSM-1B for Hindi Text-to-Speech

This project takes Sesame's [CSM-1B](https://huggingface.co/sesame/csm-1b) speech model — which can't really speak Hindi out of the box — and teaches it to, using LoRA fine-tuning on the [IndicTTS-Hindi](https://huggingface.co/datasets/SPRINGLab/IndicTTS-Hindi) dataset. Everything runs on a single free Google Colab GPU, using only open-source tools.

The goal was simple to state and surprisingly tricky to pull off: give the model five customer-service style Hindi sentences and have it read them back in clear, natural Hindi — something the base model simply can't do.

---

## What this repo shows

- **Before:** the base CSM-1B produces garbled, non-Hindi audio for Hindi text.
- **After:** the LoRA fine-tuned model speaks the same sentences intelligibly in Hindi.

Both versions are generated from the *exact same code path* — the only difference is whether the LoRA adapter is switched on — so the comparison is honest.

### The five test sentences

```
1. नमस्ते, आपका ऑर्डर सफलतापूर्वक भेज दिया गया है।
2. आपका रिफंड अगले पाँच कार्य दिवसों में आपके खाते में जमा कर दिया जाएगा।
3. क्या मैं आपकी किसी और सहायता कर सकता हूँ?
4. धन्यवाद! आपका दिन शुभ हो।
5. कृपया अपना ऑर्डर नंबर बताइए।
```

You can listen to the generated audio in `csm1b-hindi-lora/samples/` — `base/` for the original model and `finetuned/` for mine.

---

## Results

Training ran for a full 3 epochs. The loss came down steadily and the validation loss tracked the training loss the whole way, which told me the model was actually learning rather than overfitting:

| Step | Train loss | Val loss |
|-----:|:----------:|:--------:|
| 500  | 6.31 | 6.28 |
| 1500 | 5.25 | 5.20 |
| 3000 | 4.91 | 4.88 |
| 4500 | 4.70 | 4.80 |
| 6500 | 4.67 | 4.75 |

To measure quality objectively I used an **ASR round-trip**: synthesize each sentence, transcribe the audio back to text with Whisper (Hindi), and compare it to the original. Lower error = more intelligible speech. These numbers are averaged across all five test sentences:

| Metric | Base CSM-1B | Fine-tuned (LoRA) |
|---|:---:|:---:|
| Character Error Rate (CER) ↓ | 4.74 | **0.26** |
| Word Error Rate (WER) ↓ | 5.38 | **0.65** |
| Character accuracy ↑ | 5% | **74%** |
| Word accuracy ↑ | 0% | **35%** |
| Hindi-script purity ↑ | 96% | **100%** |
| Duration plausibility ↑ | 0.51 | **0.96** |

A few things stand out. The base model's CER is *above 1* — that's not a typo: Whisper transcribes the base output as long strings of unrelated characters, because it isn't producing Hindi speech at all. The fine-tuned model brings that down to **0.26**, lifts word accuracy from essentially **0% to ~35%**, and makes every sample **100% Devanagari**. The duration-plausibility score (is the clip a believable length for the text?) also jumps from 0.51 to 0.96, meaning the fine-tuned model stopped rambling or cutting off early.

The full per-sentence breakdown is in `csm1b-hindi-lora/results/metrics.csv`, and the visual comparisons — bar chart, radar chart, and side-by-side mel-spectrograms — are in the same `results/` folder. The spectrograms make the difference obvious at a glance: the base model is mostly noise, the fine-tuned one has clean speech structure.

---

## How it works

The pipeline (all inside `Fine_Tuning.ipynb`) has five stages:

1. **Data prep** — load IndicTTS-Hindi, normalize the Hindi text (Unicode NFC + the IndicNLP normalizer so identical characters don't split into different tokens), resample audio to 24 kHz, and filter out clips that are too long, too short, or silent. That leaves ~8,800 training and ~180 validation clips.
2. **Model + LoRA** — load CSM-1B with Unsloth's `FastModel`, then attach LoRA adapters (rank 16) to the attention and MLP layers. This trains under 1% of the parameters (~14.5M out of 1.6B), which keeps it fast and the adapter tiny (~55 MB).
3. **Training** — a standard Hugging Face `Trainer` with 8-bit Adam, fp16, and gradient accumulation to fit the free T4. Checkpoints are saved to Google Drive every 500 steps, so training can resume if the Colab session drops.
4. **Inference** — generate speech with sampling (temperature + top-k/top-p). CSM has a backbone and a depth decoder, so each gets its own sampling temperature; this is what produces natural audio instead of robotic noise.
5. **Evaluation** — the ASR round-trip described above, plus the visualizations.

---

## Getting started

This project runs in Google Colab with a GPU runtime (a free T4 is enough).

### Train and evaluate: `Fine_Tuning.ipynb`

Open `Fine_Tuning.ipynb` in Colab and run the cells top to bottom. It installs everything, mounts Drive, prepares the data, fine-tunes the model, generates the sample audio, and runs the evaluation.

The install is done in two steps on purpose — CSM needs a specific set of library versions that otherwise conflict:

```bash
pip install unsloth unsloth_zoo "datasets<4.0" indic-nlp-library jiwer soundfile librosa
pip install --no-deps --force-reinstall "transformers==4.52.3" "tokenizers==0.21.1" "huggingface_hub==0.36.2"
```

(`datasets<4.0` avoids an audio-decoder crash on Colab; the second line pins the three libraries that fight each other.)

> After the first cell installs the packages, **restart the runtime** once, then continue running the rest.

### Generate speech from the trained model: `results.ipynb`

If you just want to hear the fine-tuned model, open `results.ipynb`. It mounts Drive, loads the saved LoRA adapter, and generates audio for any sentences you put in the `INPUTS` list. The generated WAVs are saved and played inline.

```python
INPUTS = [
    "नमस्ते, आपका ऑर्डर सफलतापूर्वक भेज दिया गया है।",
    # add your own Hindi sentences here
]
```

---

## Repo structure

```
Fine tuning/
├── Fine_Tuning.ipynb        # end-to-end: data prep, training, inference, evaluation
├── results.ipynb            # load the fine-tuned model and generate speech for any sentences
├── README.md
└── csm1b-hindi-lora/        # the trained model + its outputs
    ├── adapter_config.json           # LoRA adapter config
    ├── adapter_model.safetensors     # ~55 MB trained LoRA weights
    ├── tokenizer / preprocessor / chat_template.jinja ...   # processor files
    ├── samples/
    │   ├── base/        # base_1..5.wav  (control — original model)
    │   └── finetuned/   # ft_1..5.wav    (result — fine-tuned model)
    └── results/         # metrics.csv + comparison charts
```

The fine-tuned model is just the LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`, ~55 MB) plus the processor files — the notebooks load these and apply them on top of the base CSM-1B.

---

## Key choices, and why

- **LoRA instead of full fine-tuning** — teaching a new language would normally need a lot of compute, but LoRA lets me adapt the model by training a tiny fraction of the weights. The resulting adapter is only ~55 MB, which also made it easy to move between Colab sessions.
- **Full precision, not 4-bit** — CSM's audio codebook heads are sensitive to quantization, and 4-bit introduced audible artifacts, so I kept the model in fp16.
- **Sampling with dual temperature** — greedy decoding gave robotic gibberish. Sampling, with a separate (lower) temperature for the depth decoder, is what made the speech sound natural.
- **Checkpoint to Drive + resume** — free Colab sessions die after a couple of hours, so periodic checkpoints and `resume_from_checkpoint` were essential to finish all three epochs (I actually completed training across two sessions).

---

## Challenges I ran into

Being honest, most of the time on this went into fighting the environment, not the model:

- **Dependency hell.** CSM needs an exact combination of `transformers`, `tokenizers`, and `huggingface_hub`, and the installers kept pulling incompatible versions. The two-step install with `--no-deps` was the fix.
- **An audio-decoder crash** (`libtorchcodec` / `libavutil.so.60`) that turned out to be a `datasets` 4.x change — pinning `datasets<4.0` solved it.
- **Download timeouts** on the ~8 GB dataset that persisted across accounts and networks — a regional routing issue, not a Hugging Face outage. Raising the HF timeout settings fixed it.
- **Colab sessions dying mid-training**, which is what pushed me to build the checkpoint-and-resume workflow.
- **A missing pad token** in CSM's tokenizer that crashed model loading, handled with a small guard that injects a valid one.
- **Samples getting saved to local Colab storage instead of Drive**, so they vanished on restart — now everything writes to Drive.
- **Loading the adapter from a shared Drive shortcut**, which a recursive file search couldn't traverse — pointing directly at the folder path fixed it.

Each of these was a small lesson in how much of real ML work is plumbing.

---

## Tech stack

- **Model:** Sesame CSM-1B (`unsloth/csm-1b`)
- **Fine-tuning:** Unsloth + LoRA (PEFT)
- **Dataset:** SPRINGLab/IndicTTS-Hindi
- **Evaluation:** OpenAI Whisper (ASR) + jiwer (CER/WER)
- **Environment:** Google Colab (free T4 GPU)

## Acknowledgements

Thanks to Sesame for open-sourcing CSM, to the Unsloth team for making fine-tuning on a free GPU actually feasible, and to SPRINGLab for the IndicTTS-Hindi dataset.
