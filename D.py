"""
================================================
T5 Legal Simplifier — PyTorch Version
Optimized for NVIDIA RTX 4060 (Windows)

Why PyTorch?
  TensorFlow 2.17 does NOT support GPU on Windows.
  PyTorch has full native Windows GPU support.

Datasets:
  1. EE21/ToS-Summaries  (HuggingFace, auto-download)
  2. Kaggle ToSDR Corpus  (local path, all 9491 files)

Expected training time on RTX 4060: ~45-75 minutes
================================================
"""

# ================================================
# SECTION 1: IMPORTS & CONFIGURATION
# ================================================
import os
import re
import glob
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset as TorchDataset, DataLoader
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from rouge_score import rouge_scorer

# ── DEVICE SETUP ────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("    T5 Legal Simplifier — PyTorch + RTX 4060")
print("=" * 60)
print(f"    PyTorch     : {torch.__version__}")
print(f"    Device      : {device}")
if torch.cuda.is_available():
    print(f"    GPU         : {torch.cuda.get_device_name(0)}")
    print(f"    VRAM        : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("    ⚠️  GPU NOT FOUND — check CUDA installation")
    print("    Run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
print("=" * 60)

# ── USER SETTINGS ────────────────────────────────

MODEL_CHECKPOINT = "t5-small"

# Full absolute path to your Kaggle dataset
KAGGLE_DATASET_PATH = r"C:\Users\nikhi\Downloads\final\T5\legal_ai_project\datasets\kaggle_tos"

# None = use ALL ~198K samples
MAX_KAGGLE_SAMPLES = None

# RTX 4060 has 8GB VRAM — batch 32 fits comfortably
# If you get CUDA out of memory, reduce to 16
BATCH_SIZE        = 8
EPOCHS            = 3
LEARNING_RATE     = 3e-4
MAX_INPUT_LENGTH  = 128
MAX_TARGET_LENGTH = 64
WARMUP_RATIO      = 0.1
WEIGHT_DECAY      = 0.01

# Early stopping patience
EARLY_STOP_PATIENCE = 3

PREFIX = "simplify legal clause: "

SAVE_DIR = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier_pytorch"
os.makedirs(SAVE_DIR, exist_ok=True)

# ─────────────────────────────────────────────────


# ================================================
# SECTION 2: LOAD EE21 DATASET
# ================================================
print("\n[STEP 1/7] Loading EE21/ToS-Summaries...")

raw_ee21 = load_dataset("EE21/ToS-Summaries", split="train")
print(f"           Raw size : {len(raw_ee21)} samples")

df_ee21 = pd.DataFrame({
    "input_text"  : [str(x).strip() for x in raw_ee21["plain_text"]],
    "target_text" : [str(x).strip() for x in raw_ee21["summary"]],
    "source"      : "ee21"
})

df_ee21 = df_ee21[df_ee21["input_text"].str.len()  > 30]
df_ee21 = df_ee21[df_ee21["target_text"].str.len() > 10]
df_ee21 = df_ee21[df_ee21["input_text"] != df_ee21["target_text"]]
df_ee21 = df_ee21[~df_ee21["target_text"].isin(["nan", "None", ""])]
df_ee21 = df_ee21[~df_ee21["input_text"].isin(["nan", "None", ""])]
df_ee21 = df_ee21.drop_duplicates(subset=["input_text"]).reset_index(drop=True)

print(f"           After filter : {len(df_ee21)} samples")
print(f"           Sample INPUT : {df_ee21.iloc[0]['input_text'][:100]}")
print(f"           Sample TARGET: {df_ee21.iloc[0]['target_text'][:100]}")


# ================================================
# SECTION 3: LOAD KAGGLE DATASET
# ================================================
print(f"\n[STEP 2/7] Loading Kaggle ToSDR corpus...")
print(f"           Path: {KAGGLE_DATASET_PATH}")

if not os.path.exists(KAGGLE_DATASET_PATH):
    print(f"\n  ❌ FOLDER NOT FOUND: {KAGGLE_DATASET_PATH}")
    print("  Continuing with EE21 only.\n")
    df_kaggle = pd.DataFrame(columns=["input_text", "target_text", "source"])
else:
    txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH, "**/*.txt"), recursive=True)
    if not txt_files:
        txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH, "*.txt"))

    print(f"           TXT files found: {len(txt_files)}")

    def clean_text(text):
        text = re.sub(r'&amp;',  '&',  text)
        text = re.sub(r'&lt;',   '<',  text)
        text = re.sub(r'&gt;',   '>',  text)
        text = re.sub(r'â€™|â€œ|â€|â', "'", text)
        text = re.sub(r'\xa0',   ' ',  text)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ',  text)
        return text.strip()

    def chunk_document(text, min_len=80, max_len=500):
        paragraphs = re.split(r'\n\n+', text)
        chunks = []
        for p in paragraphs:
            p = p.strip()
            if len(p) < min_len:
                continue
            if p.isupper() and len(p) < 150:
                continue
            if p.count('\n') > 10:
                continue
            if len(p) <= max_len:
                chunks.append(p)
            else:
                sentences = re.split(r'(?<=[.!?])\s+', p)
                buf = ""
                for s in sentences:
                    if len(buf) + len(s) <= max_len:
                        buf += " " + s
                    else:
                        if len(buf.strip()) >= min_len:
                            chunks.append(buf.strip())
                        buf = s
                if len(buf.strip()) >= min_len:
                    chunks.append(buf.strip())
        return chunks

    def make_pseudo_target(chunk):
        sentences = re.split(r'(?<=[.!?])\s+', chunk)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        if not sentences:
            return chunk[:200]
        if len(sentences) >= 2:
            combined = sentences[0] + ' ' + sentences[1]
            if len(combined) <= 250:
                return combined
        first = sentences[0]
        if len(first) > 200:
            first = first[:200].rsplit(' ', 1)[0] + '...'
        return first

    LEGAL_FLAGS = {
        r'arbitrat':                                        'Disputes go to arbitration not court.',
        r'class action':                                    'You cannot join class action lawsuits.',
        r'terminat|suspend':                                'Your account can be terminated.',
        r'(?<!not )sell.*personal|personal.*(?<!not )sell': 'This service may sell your data.',
        r'not sell.*personal|personal.*not sell':           'This service does not sell your data.',
        r'third.party|third party':                         'Your data is shared with third parties.',
        r'\bliabilit|\bliable\b':                           'The service limits its liability.',
        r'governing law|jurisdiction':                      'Legal disputes go to a specific court.',
        r'modify.*terms|change.*terms|update.*terms':       'Terms can be changed at any time.',
    }

    def enrich_target(chunk, base_target):
        chunk_lower = chunk.lower()
        flags = []
        for pattern, flag in LEGAL_FLAGS.items():
            if re.search(pattern, chunk_lower):
                flags.append(flag)
        if flags:
            prefix = ' '.join(flags[:2])
            combined = prefix + ' ' + base_target
            if len(combined) > 300:
                combined = combined[:300].rsplit(' ', 1)[0] + '...'
            return combined
        return base_target

    kaggle_rows = []
    print("           Processing files...", end="", flush=True)

    for i, f in enumerate(txt_files):
        try:
            with open(f, 'r', encoding='utf-8', errors='ignore') as fh:
                text = clean_text(fh.read())
                for chunk in chunk_document(text):
                    base_target = make_pseudo_target(chunk)
                    target = enrich_target(chunk, base_target)
                    kaggle_rows.append({
                        "input_text"  : chunk,
                        "target_text" : target,
                        "source"      : "kaggle"
                    })
        except Exception:
            pass
        if (i + 1) % 1000 == 0:
            print(f" {i+1}", end="", flush=True)

    print(f" {len(txt_files)} Done!")

    df_kaggle = pd.DataFrame(kaggle_rows)
    df_kaggle = df_kaggle[df_kaggle["input_text"].str.len()  > 80]
    df_kaggle = df_kaggle[df_kaggle["target_text"].str.len() > 20]
    df_kaggle = df_kaggle[
        df_kaggle["input_text"] != df_kaggle["target_text"]
    ].drop_duplicates(subset=["input_text"]).reset_index(drop=True)

    print(f"           Total chunks : {len(df_kaggle):,}")

    if MAX_KAGGLE_SAMPLES is not None and len(df_kaggle) > MAX_KAGGLE_SAMPLES:
        df_kaggle = df_kaggle.sample(n=MAX_KAGGLE_SAMPLES, random_state=42).reset_index(drop=True)
        print(f"           Sampled to  : {len(df_kaggle):,}")
    else:
        print(f"           Using ALL   : {len(df_kaggle):,} ✅")


# ================================================
# SECTION 4: COMBINE
# ================================================
print(f"\n[STEP 3/7] Combining datasets...")

df_combined = pd.concat(
    [df_ee21, df_kaggle], ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"           EE21    : {len(df_ee21):,}")
print(f"           Kaggle  : {len(df_kaggle):,}")
print(f"           Total   : {len(df_combined):,}")


# ================================================
# SECTION 5: SPLITS
# ================================================
print(f"\n[STEP 4/7] Creating splits...")

ee21_hf     = Dataset.from_pandas(df_ee21[["input_text", "target_text"]])
ee21_split1 = ee21_hf.train_test_split(test_size=0.2, seed=42)
ee21_split2 = ee21_split1["test"].train_test_split(test_size=0.5, seed=42)

ee21_train = ee21_split1["train"].to_pandas()
ee21_val   = ee21_split2["train"].to_pandas()
ee21_test  = ee21_split2["test"].to_pandas()

df_train = pd.concat(
    [ee21_train, df_kaggle[["input_text", "target_text"]]],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

df_val  = ee21_val.reset_index(drop=True)
df_test = ee21_test.reset_index(drop=True)

print(f"           Train : {len(df_train):,}  (EE21 + all Kaggle)")
print(f"           Val   : {len(df_val):,}  (EE21 gold only)")
print(f"           Test  : {len(df_test):,}  (EE21 gold only)")


# ================================================
# SECTION 6: TOKENIZATION & DATASET
# ================================================
print(f"\n[STEP 5/7] Tokenizing...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

class LegalDataset(TorchDataset):
    def __init__(self, dataframe):
        self.inputs  = [PREFIX + t for t in dataframe["input_text"].tolist()]
        self.targets = dataframe["target_text"].tolist()

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        model_inputs = tokenizer(
            self.inputs[idx],
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        labels = tokenizer(
            self.targets[idx],
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        label_ids = labels["input_ids"].squeeze()
        # -100 = ignore padding in loss
        label_ids[label_ids == tokenizer.pad_token_id] = -100

        return {
            "input_ids"      : model_inputs["input_ids"].squeeze(),
            "attention_mask" : model_inputs["attention_mask"].squeeze(),
            "labels"         : label_ids
        }

train_dataset = LegalDataset(df_train)
val_dataset   = LegalDataset(df_val)
test_dataset  = LegalDataset(df_test)

# num_workers=4 for faster data loading on GPU
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

print(f"           Done ✅  vocab: {tokenizer.vocab_size:,}")
print(f"           Train batches : {len(train_loader):,}")
print(f"           Val   batches : {len(val_loader):,}")


# ================================================
# SECTION 7: LOAD MODEL
# ================================================
print(f"\n[STEP 6/7] Loading t5-small...")

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)
model = model.to(device)

params = sum(p.numel() for p in model.parameters())
print(f"           Parameters : {params:,}")
print(f"           Size       : {(params*4)/1024/1024:.0f} MB")
print(f"           Device     : {next(model.parameters()).device}")


# ================================================
# SECTION 8: OPTIMIZER & SCHEDULER
# ================================================
num_train_steps  = len(train_loader) * EPOCHS
num_warmup_steps = int(num_train_steps * WARMUP_RATIO)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=num_warmup_steps,
    num_training_steps=num_train_steps
)

print(f"\n[STEP 7/7] Optimizer ready")
print(f"           Training steps : {num_train_steps:,}")
print(f"           Warmup steps   : {num_warmup_steps:,}")


# ================================================
# SECTION 9: TRAINING LOOP
# ================================================
print(f"\n{'='*60}")
print(f"  TRAINING STARTED")
print(f"  Model      : t5-small")
print(f"  Device     : {device}")
if torch.cuda.is_available():
    print(f"  GPU        : {torch.cuda.get_device_name(0)}")
print(f"  Epochs     : {EPOCHS} (patience={EARLY_STOP_PATIENCE})")
print(f"  Batch size : {BATCH_SIZE}")
print(f"  Train size : {len(df_train):,}")
print(f"  Steps/ep   : {len(train_loader):,}")
print(f"{'='*60}\n")

best_val_loss    = float("inf")
patience_counter = 0
history          = {"train_loss": [], "val_loss": []}
best_model_path  = os.path.join(SAVE_DIR, "best_model")

for epoch in range(1, EPOCHS + 1):
    # ── TRAIN ──────────────────────────────────
    model.train()
    train_loss = 0.0
    for step, batch in enumerate(train_loader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss
        loss.backward()

        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        train_loss += loss.item()

        # Progress every 500 steps
        if (step + 1) % 500 == 0:
            avg = train_loss / (step + 1)
            print(f"  Epoch {epoch} | Step {step+1:,}/{len(train_loader):,} | Loss: {avg:.4f}", flush=True)

    avg_train_loss = train_loss / len(train_loader)

    # ── VALIDATE ───────────────────────────────
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            val_loss += outputs.loss.item()

    avg_val_loss = val_loss / len(val_loader)
    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)

    improved = avg_val_loss < best_val_loss
    if improved:
        best_val_loss = avg_val_loss
        patience_counter = 0
        model.save_pretrained(best_model_path)
        tokenizer.save_pretrained(best_model_path)
        flag = " ← best ✅ saved"
    else:
        patience_counter += 1
        flag = f" (patience {patience_counter}/{EARLY_STOP_PATIENCE})"

    print(f"\n  Epoch {epoch}/{EPOCHS} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}{flag}\n")

    if patience_counter >= EARLY_STOP_PATIENCE:
        print(f"  Early stopping triggered after {epoch} epochs.")
        break

# Save training log
log_df = pd.DataFrame(history)
log_df.to_csv(os.path.join(SAVE_DIR, "training_log.csv"), index=False)

print(f"\n{'='*60}")
print(f"  TRAINING COMPLETE")
print(f"  Best val loss : {best_val_loss:.4f}")
print(f"  Epochs run    : {len(history['train_loss'])}")
print(f"{'='*60}")

print(f"\n  Epoch Summary:")
print(f"  {'Epoch':<8} {'Train Loss':<14} {'Val Loss'}")
print(f"  {'-'*36}")
for i, (tl, vl) in enumerate(zip(history["train_loss"], history["val_loss"]), 1):
    print(f"  {i:<8} {tl:<14.4f} {vl:.4f}{'  ← best' if vl == best_val_loss else ''}")


# ================================================
# SECTION 10: LOAD BEST MODEL & EVALUATE
# ================================================
print(f"\n{'='*60}")
print("  LOADING BEST MODEL FOR EVALUATION")
print(f"{'='*60}\n")

model = AutoModelForSeq2SeqLM.from_pretrained(best_model_path).to(device)
model.eval()

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
r1_scores, r2_scores, rL_scores = [], [], []

print(f"  Evaluating {len(df_test)} test samples...\n")

for i, row in df_test.iterrows():
    tokens = tokenizer(
        PREFIX + row["input_text"],
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            max_new_tokens=MAX_TARGET_LENGTH,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=1.0
        )

    prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    reference  = row["target_text"]

    scores = scorer.score(reference, prediction)
    r1_scores.append(scores["rouge1"].fmeasure)
    r2_scores.append(scores["rouge2"].fmeasure)
    rL_scores.append(scores["rougeL"].fmeasure)

    if i < 5:
        print(f"  [{i+1}] INPUT     : {row['input_text'][:70]}...")
        print(f"       PREDICTED : {prediction}")
        print(f"       REFERENCE : {reference[:100]}...")
        print(f"       ROUGE-L   : {scores['rougeL'].fmeasure:.3f}\n")

avg_r1 = np.mean(r1_scores)
avg_r2 = np.mean(r2_scores)
avg_rL = np.mean(rL_scores)

print(f"\n  {'='*40}")
print(f"  ROUGE SCORES ({len(df_test)} test samples)")
print(f"  {'='*40}")
print(f"  ROUGE-1 : {avg_r1:.4f}  {'✅ Good' if avg_r1 > 0.35 else '⚠️  Needs improvement'}")
print(f"  ROUGE-2 : {avg_r2:.4f}  {'✅ Good' if avg_r2 > 0.15 else '⚠️  Needs improvement'}")
print(f"  ROUGE-L : {avg_rL:.4f}  {'✅ Good' if avg_rL > 0.30 else '⚠️  Needs improvement'}")
print(f"  {'='*40}")

with open(os.path.join(SAVE_DIR, "evaluation_results.json"), "w") as f:
    json.dump({
        "rouge1": float(avg_r1), "rouge2": float(avg_r2), "rougeL": float(avg_rL),
        "test_samples": len(df_test), "train_samples": len(df_train),
        "epochs_run": len(history["train_loss"]),
        "best_val_loss": float(best_val_loss)
    }, f, indent=2)


# ================================================
# SECTION 11: QUALITATIVE TEST
# ================================================
print(f"\n{'='*60}")
print("  QUALITATIVE TEST — Real Legal Clauses")
print(f"{'='*60}\n")

test_clauses = [
    "By using this service you agree to resolve all disputes through binding arbitration and waive your right to participate in any class action lawsuit.",
    "We reserve the right to collect store and share your personal data including browsing history location data and purchase records with third-party advertising partners for targeted marketing purposes.",
    "The company reserves the right to terminate suspend or restrict your account access at any time without prior notice and without any liability or obligation to you whatsoever.",
    "We may update or modify these terms and conditions at any time at our sole discretion. Your continued use of this service after such changes constitutes your acceptance of the new terms.",
    "In no event shall the company its directors employees or agents be liable for any direct indirect consequential or punitive damages arising from your use of this service even if advised of the possibility of such damages.",
    "This agreement shall be governed by and construed in accordance with the laws of the State of Delaware. You consent to the exclusive jurisdiction of courts located in Wilmington Delaware for any disputes."
]

for i, clause in enumerate(test_clauses, 1):
    tokens = tokenizer(
        PREFIX + clause,
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            max_new_tokens=MAX_TARGET_LENGTH,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=1.0
        )

    result = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"  [{i}] INPUT  : {clause[:80]}...")
    print(f"       OUTPUT : {result}\n")


# ================================================
# SECTION 12: SAVE FINAL MODEL
# ================================================
print(f"{'='*60}")
print("  SAVING FINAL MODEL")
print(f"{'='*60}\n")

final_dir = os.path.join(SAVE_DIR, "final_model")
model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)

print(f"  Best model : {best_model_path}")
print(f"  Final model: {final_dir}\n  Files:")
for fname in sorted(os.listdir(final_dir)):
    fpath = os.path.join(final_dir, fname)
    if os.path.isfile(fpath):
        print(f"    {fname:<45} {os.path.getsize(fpath)/1024/1024:.1f} MB")


# ================================================
# FINAL SUMMARY
# ================================================
print(f"\n{'='*60}")
print("  COMPLETE SUMMARY")
print(f"{'='*60}")
print(f"  Device            : {device}")
if torch.cuda.is_available():
    print(f"  GPU               : {torch.cuda.get_device_name(0)}")
print(f"  EE21 samples      : {len(df_ee21):,}")
print(f"  Kaggle samples    : {len(df_kaggle):,}")
print(f"  Total train       : {len(df_train):,}")
print(f"  Epochs completed  : {len(history['train_loss'])}")
print(f"  Best val loss     : {best_val_loss:.4f}")
print(f"  ROUGE-1           : {avg_r1:.4f}")
print(f"  ROUGE-2           : {avg_r2:.4f}")
print(f"  ROUGE-L           : {avg_rL:.4f}")
print(f"  Saved to          : {SAVE_DIR}")
print(f"{'='*60}\n")