# Clean-adapter training run — exported record

Exported 2026-11-28 from Sebastian's Drive notebook `Untitled8.ipynb` (Colab, T4), created 2026-06-29, last saved 2026-06-30. Code cells and text outputs verbatim. Download progress bars dropped. Trainer progress tables converted from HTML to text.

## Cell 0

```python
!pip -q install "transformers>=4.44" "peft>=0.11" "datasets>=2.19" "accelerate>=0.30"
```

## Cell 1

```python
!pip uninstall -y torchao
```

Output:

```
Found existing installation: torchao 0.10.0
Uninstalling torchao-0.10.0:
  Successfully uninstalled torchao-0.10.0
```

## Cell 2

```python
from huggingface_hub import login
try:
    from google.colab import userdata
    login(token=userdata.get("HF_TOKEN"))
except Exception:
    login()
```

## Cell 3

```python
from google.colab import drive
drive.mount("/content/drive")
```

Output:

```
Mounted at /content/drive
```

## Cell 4

```python
from pathlib import Path
import torch

MODEL_NAME = "meta-llama/Llama-3.2-3B"

# --- paths: adjust DRIVE_ROOT to wherever you put the repo data ---
DRIVE_ROOT = Path("/content/")
# clean chunked text per philosopher. Expected: a JSON file that is
# either a list[str] of chunks, or list[dict] with a "text" field.
CHUNKED_DIR = DRIVE_ROOT
ADAPTER_OUT = DRIVE_ROOT / "models"           # adapters saved here
ADAPTER_OUT.mkdir(parents=True, exist_ok=True)

# clean chunked filenames per author (edit to match what you uploaded)
AUTHOR_FILES = {
    "marcus":    "meditations.json",
    "seneca":    "moral_letters.json",
    "epictetus": "enchiridion.json",
}

# --- LoRA recipe: IDENTICAL to Exp 4. Do not change for this run. ---
LORA_R = 8
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "v_proj"]

# --- training args ---
EPOCHS = 3
LR = 2e-4
MAX_LEN = 512
BATCH = 2                 # T4-safe with grad checkpointing; drop to 1 if OOM
GRAD_ACCUM = 8            # effective batch = BATCH * GRAD_ACCUM = 16
SEED = 0
```

## Cell 5

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token   # same as ModelLoader

def load_base():
    """Fresh base model each author so adapters never stack."""
    m = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="cuda",
    )
    m.config.use_cache = False               # required for grad checkpointing
    return m

```

Output:

```
config.json:   0%|          | 0.00/844 [00:00<?, ?B/s]
tokenizer_config.json:   0%|          | 0.00/50.5k [00:00<?, ?B/s]
tokenizer.json:   0%|          | 0.00/9.09M [00:00<?, ?B/s]
special_tokens_map.json:   0%|          | 0.00/301 [00:00<?, ?B/s]
```

## Cell 6

```python
import json
from datasets import Dataset

def load_chunks(path: Path) -> list[str]:
    """Load Stoic training text from .json (array) OR .jsonl (one obj/line).

    Returns a list of plain Stoic-text strings. If a row is a dict, the
    first matching key in TEXT_FIELDS wins — edit/reorder if your schema
    differs. 'stoic' is listed before neutral-ish keys on purpose: if a row
    carries both halves, we take the Stoic side (LoRA = Stoic text only).
    """
    TEXT_FIELDS = ("text", "stoic", "stoic_text", "content", "completion", "output")

    def extract(obj):
        if isinstance(obj, str):
            return obj
        if isinstance(obj, dict):
            for k in TEXT_FIELDS:
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    return v
        return None

    raw = path.read_text()
    if path.suffix == ".jsonl":
        rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    else:
        data = json.loads(raw)
        rows = data["chunks"] if isinstance(data, dict) and "chunks" in data else data

    chunks = [t for t in (extract(r) for r in rows) if t and t.strip()]
    if not chunks:
        raise ValueError(
            f"No text extracted from {path.name}. Inspect one row and add its "
            f"key to TEXT_FIELDS (currently {TEXT_FIELDS})."
        )
    print(f"  loaded {len(chunks)} text rows from {path.name}")
    return chunks

def build_dataset(chunks: list[str]) -> Dataset:
    def tok(batch):
        out = tokenizer(
            batch["text"], truncation=True, max_length=MAX_LEN, padding="max_length",
        )
        out["labels"] = [ids.copy() for ids in out["input_ids"]]
        return out
    ds = Dataset.from_dict({"text": chunks})
    return ds.map(tok, batched=True, remove_columns=["text"])
```

## Cell 7

```python
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments, Trainer, set_seed

def train_author(author: str, chunks_file: str) -> Path:
    set_seed(SEED)
    print(f"\n=== {author}: {chunks_file} ===")

    chunks = load_chunks(CHUNKED_DIR / chunks_file)
    print(f"  {len(chunks)} clean chunks")
    ds = build_dataset(chunks)

    model = load_base()
    model.enable_input_require_grads()        # needed: grad ckpt + PEFT
    model.gradient_checkpointing_enable()
    peft_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    out_dir = ADAPTER_OUT / f"lora_{author}_clean"
    args = TrainingArguments(
        output_dir=str(out_dir / "_ckpt"),
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        fp16=True,
        logging_steps=10,
        save_strategy="no",                   # we save the adapter manually below
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds)
    trainer.train()

    model.save_pretrained(str(out_dir))       # saves ONLY the adapter (small)
    tokenizer.save_pretrained(str(out_dir))
    print(f"  saved -> {out_dir}")

    del model, trainer
    torch.cuda.empty_cache()
    return out_dir
```

## Cell 8

```python
adapter_dirs = {}
for author, fname in AUTHOR_FILES.items():
    adapter_dirs[author] = train_author(author, fname)

print("\nDone. Adapters:")
for a, d in adapter_dirs.items():
    print(f"  {a}: {d}")
```

Output:

```
=== marcus: meditations.json ===
  loaded 437 text rows from meditations.json
  437 clean chunks
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
trainable params: 2,293,760 || all params: 3,215,043,584 || trainable%: 0.0713
[trainer] [84/84 14:37, Epoch 3/3] Step Training Loss 10 5.251254 20 0.931417 30 0.984413 40 0.963123 50 0.841765 60 0.824301 70 0.859133 80 0.886432
saved -> /content/models/lora_marcus_clean

=== seneca: moral_letters.json ===
  loaded 540 text rows from moral_letters.json
  540 clean chunks
trainable params: 2,293,760 || all params: 3,215,043,584 || trainable%: 0.0713
[trainer] [102/102 18:42, Epoch 3/3] Step Training Loss 10 4.488414 20 1.432326 30 1.169352 40 1.244966 50 1.252086 60 1.230540 70 1.235221 80 1.281946 90 1.126948 100 1.299916
saved -> /content/models/lora_seneca_clean

=== epictetus: enchiridion.json ===
  loaded 123 text rows from enchiridion.json
  123 clean chunks
trainable params: 2,293,760 || all params: 3,215,043,584 || trainable%: 0.0713
[trainer] [24/24 04:04, Epoch 3/3] Step Training Loss 10 5.208834 20 0.446337
saved -> /content/models/lora_epictetus_clean

Done. Adapters:
  marcus: /content/models/lora_marcus_clean
  seneca: /content/models/lora_seneca_clean
  epictetus: /content/models/lora_epictetus_clean
```

## Cell 9

```python
from peft import PeftModel

def quick_gen(author: str, prompt="Some things are within our power, and some"):
    base = load_base()
    peft_model = PeftModel.from_pretrained(base, str(adapter_dirs[author]))

    # --- diagnostics: did a trained adapter actually load? ---
    import os
    print(f"[{author}] dir contents: {os.listdir(adapter_dirs[author])}")
    sd = peft_model.state_dict()
    lora_keys = [k for k in sd if "lora_" in k]
    if lora_keys:
        norm = sd[lora_keys[0]].float().norm().item()
        print(f"[{author}] {len(lora_keys)} lora tensors, sample norm={norm:.4f}")
    else:
        print(f"[{author}] NO lora tensors found — adapter empty/not loaded")

    merged = peft_model.merge_and_unload()
    merged.config.use_cache = True            # re-enable for generation
    ids = tokenizer(prompt, return_tensors="pt").to("cuda")
    out = merged.generate(**ids, max_new_tokens=40, do_sample=False,
                          repetition_penalty=1.3, no_repeat_ngram_size=3)
    print(f"[{author}] {tokenizer.decode(out[0], skip_special_tokens=True)}\n")
    del base, peft_model, merged
    torch.cuda.empty_cache()

for a in AUTHOR_FILES:
    quick_gen(a)
```

Output:

```
[marcus] dir contents: ['tokenizer_config.json', 'tokenizer.json', 'README.md', 'adapter_config.json', '_ckpt', 'adapter_model.safetensors']
[marcus] 112 lora tensors, sample norm=1.6638
[transformers] Setting `pad_token_id` to `eos_token_id`:128001 for open-end generation.
[marcus] Some things are within our power, and some not. It is in our control to pursue what we desire; but it is
[transformers] Setting `pad_token_id` to `eos_token_id`:128001 for open-end generation.
[seneca] dir contents: ['tokenizer_config.json', 'tokenizer.json', 'README.md', 'adapter_config.json', '_ckpt', 'adapter_model.safetensors']
[seneca] 112 lora tensors, sample norm=1.6734
[seneca] Some things are within our power, and some without it; but the
difference is not in their nature. The one may be done by us or no,
and so we have a choice of them: as to take away life from another;
[transformers] Setting `pad_token_id` to `eos_token_id`:128001 for open-end generation.
[epictetus] dir contents: ['tokenizer_config.json', 'tokenizer.json', 'README.md', 'adapter_config.json', '_ckpt', 'adapter_model.safetensors']
[epictetus] 112 lora tensors, sample norm=1.6368
[epictetus] Some things are within our power, and some aren’t. We can choose to be happy or not; we cannot control the weather.
We have a choice in how much of ourselves we give away for free – but it’s up to us whether
```

## Cell 11

```python
import shutil, zipfile
from pathlib import Path
from google.colab import files

ZIP_PATH = Path("/content/lora_clean_adapters.zip")

# files we actually need per adapter dir
KEEP = {"adapter_model.safetensors", "adapter_config.json",
        "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json"}

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for author, d in adapter_dirs.items():
        d = Path(d)
        for f in d.iterdir():
            if f.is_file() and f.name in KEEP:
                # store as lora_<author>_clean/<filename>
                z.write(f, arcname=f"{d.name}/{f.name}")

# sanity: list what went in + size
with zipfile.ZipFile(ZIP_PATH) as z:
    for n in z.namelist():
        print(n)
print(f"\n{ZIP_PATH.stat().st_size/1e6:.1f} MB")

files.download(str(ZIP_PATH))
```

Output:

```
lora_marcus_clean/tokenizer_config.json
lora_marcus_clean/tokenizer.json
lora_marcus_clean/adapter_config.json
lora_marcus_clean/adapter_model.safetensors
lora_seneca_clean/tokenizer_config.json
lora_seneca_clean/tokenizer.json
lora_seneca_clean/adapter_config.json
lora_seneca_clean/adapter_model.safetensors
lora_epictetus_clean/tokenizer_config.json
lora_epictetus_clean/tokenizer.json
lora_epictetus_clean/adapter_config.json
lora_epictetus_clean/adapter_model.safetensors

33.3 MB
<IPython.core.display.Javascript object>
<IPython.core.display.Javascript object>
```
