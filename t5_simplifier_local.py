"""
================================================
T5 Legal Simplifier — Optimized Version
Know Before You Sign

Fixes in this version:
  - Absolute Kaggle path (no more folder not found)
  - GPU memory growth enabled
  - Full Kaggle dataset (all 9491 files)
  - Larger batch size for GPU
  - More epochs with better early stopping
  - Higher input length (256) for more legal context
  - Better pseudo-label generation for Kaggle data
  - no_repeat_ngram to stop repetitive outputs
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
import tensorflow as tf

# ── GPU SETUP — must happen before any other TF calls ──
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"  ✅ GPU enabled: {len(gpus)} device(s) found")
        for g in gpus:
            print(f"     {g}")
    except RuntimeError as e:
        print(f"  ⚠️ GPU setup error: {e}")
else:
    print("  ⚠️ No GPU found — running on CPU")

from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    TFAutoModelForSeq2SeqLM,
    create_optimizer
)
from rouge_score import rouge_scorer

print("=" * 60)
print("    T5 Legal Simplifier — Optimized Version")
print("=" * 60)
print(f"    TensorFlow  : {tf.__version__}")
print(f"    GPU found   : {bool(gpus)}")
print("=" * 60)

# ── USER SETTINGS ───────────────────────────────────────

MODEL_CHECKPOINT = "t5-small"

# FIXED: Absolute path — always works regardless of run directory
KAGGLE_DATASET_PATH = r"C:\Users\nikhi\Downloads\final\T5\legal_ai_project\datasets\kaggle_tos"

# Use ALL Kaggle files — None means no limit
MAX_KAGGLE_SAMPLES = 10000

# GPU-friendly batch size — reduce to 8 if you get out-of-memory error
BATCH_SIZE = 8

EPOCHS            = 4       # early stopping will cut short if needed
LEARNING_RATE     = 3e-4
MAX_INPUT_LENGTH  = 256     # more legal context than original 128
MAX_TARGET_LENGTH = 64      # fuller summaries than original 32

PREFIX   = "simplify legal clause: "
SAVE_DIR   = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier"
TFLITE_DIR = r"C:\Users\nikhi\Downloads\final\T5\tflite_models"
os.makedirs(SAVE_DIR,   exist_ok=True)
os.makedirs(TFLITE_DIR, exist_ok=True)

# ────────────────────────────────────────────────────────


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
df_ee21 = df_ee21[~df_ee21["target_text"].isin(["nan","None",""])]
df_ee21 = df_ee21[~df_ee21["input_text"].isin(["nan","None",""])]
df_ee21 = df_ee21.drop_duplicates(subset=["input_text"]).reset_index(drop=True)

print(f"           After filter: {len(df_ee21)} samples")
print(f"           Sample INPUT : {df_ee21.iloc[0]['input_text'][:100]}")
print(f"           Sample TARGET: {df_ee21.iloc[0]['target_text'][:100]}")


# ================================================
# SECTION 3: LOAD KAGGLE DATASET (FULL)
# ================================================
print(f"\n[STEP 2/7] Loading Kaggle ToSDR corpus...")
print(f"           Path: {KAGGLE_DATASET_PATH}")

if not os.path.exists(KAGGLE_DATASET_PATH):
    print(f"\n  ❌ FOLDER NOT FOUND: {KAGGLE_DATASET_PATH}")
    print("  Edit KAGGLE_DATASET_PATH above to match your folder.")
    print("  Continuing with EE21 only — results will be poor.\n")
    df_kaggle = pd.DataFrame(columns=["input_text","target_text","source"])
else:
    txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH, "**/*.txt"), recursive=True)
    if not txt_files:
        txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH, "*.txt"))

    print(f"           TXT files found: {len(txt_files)}")

    if len(txt_files) == 0:
        print("  ❌ No .txt files found. Check folder structure.")
        df_kaggle = pd.DataFrame(columns=["input_text","target_text","source"])
    else:
        def clean_text(text):
            text = re.sub(r'&amp;', '&', text)
            text = re.sub(r'&lt;', '<', text)
            text = re.sub(r'&gt;', '>', text)
            text = re.sub(r'â€™|â€œ|â€|â', "'", text)
            text = re.sub(r'\xa0', ' ', text)
            text = re.sub(r'<[^>]+>', ' ', text)
            text = re.sub(r'\n{3,}', '\n\n', text)
            text = re.sub(r'[ \t]+', ' ', text)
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

        # Better pseudo-target: uses first 2 sentences for richer signal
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

        # Legal keyword enrichment — prepend plain-English flag to targets
        LEGAL_FLAGS = {
            r'arbitrat':                          'Disputes go to arbitration not court.',
            r'class action':                      'You cannot join class action lawsuits.',
            r'terminat|suspend':                  'Your account can be terminated.',
            r'(?<!not )sell.*personal|personal.*(?<!not )sell': 'This service may sell your data.',
            r'not sell.*personal|personal.*not sell':           'This service does not sell your data.',
            r'third.party|third party':           'Your data is shared with third parties.',
            r'\bliabilit|\bliable\b':             'The service limits its liability.',
            r'governing law|jurisdiction':        'Legal disputes go to a specific court.',
            r'modify.*terms|change.*terms|update.*terms': 'Terms can be changed at any time.',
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

        print(f"           Total chunks extracted : {len(df_kaggle):,}")

        if MAX_KAGGLE_SAMPLES is not None and len(df_kaggle) > MAX_KAGGLE_SAMPLES:
            df_kaggle = df_kaggle.sample(n=MAX_KAGGLE_SAMPLES, random_state=42).reset_index(drop=True)
            print(f"           Sampled to            : {len(df_kaggle):,}")
        else:
            print(f"           Using ALL             : {len(df_kaggle):,} samples ✅")


# ================================================
# SECTION 4: COMBINE
# ================================================
print(f"\n[STEP 3/7] Combining datasets...")

df_combined = pd.concat([df_ee21, df_kaggle], ignore_index=True
    ).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"           EE21 samples   : {len(df_ee21):,}")
print(f"           Kaggle samples : {len(df_kaggle):,}")
print(f"           Combined total : {len(df_combined):,}")
for source, count in df_combined["source"].value_counts().items():
    print(f"           {source:<12} : {count:,} ({100*count/len(df_combined):.1f}%)")


# ================================================
# SECTION 5: SPLITS
# ================================================
print(f"\n[STEP 4/7] Creating splits...")

ee21_hf     = Dataset.from_pandas(df_ee21[["input_text","target_text"]])
ee21_split1 = ee21_hf.train_test_split(test_size=0.2, seed=42)
ee21_split2 = ee21_split1["test"].train_test_split(test_size=0.5, seed=42)

ee21_train = ee21_split1["train"].to_pandas()
ee21_val   = ee21_split2["train"].to_pandas()
ee21_test  = ee21_split2["test"].to_pandas()

df_train = pd.concat(
    [ee21_train, df_kaggle[["input_text","target_text"]]],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

df_val  = ee21_val.reset_index(drop=True)
df_test = ee21_test.reset_index(drop=True)

print(f"           Train : {len(df_train):,} samples (EE21 + all Kaggle)")
print(f"           Val   : {len(df_val):,} samples (EE21 gold only)")
print(f"           Test  : {len(df_test):,} samples (EE21 gold only)")


# ================================================
# SECTION 6: TOKENIZATION
# ================================================
print(f"\n[STEP 5/7] Tokenizing...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

def preprocess(examples):
    inputs = [PREFIX + t for t in examples["input_text"]]
    model_inputs = tokenizer(
        inputs, max_length=MAX_INPUT_LENGTH, truncation=True, padding="max_length"
    )
    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=MAX_TARGET_LENGTH, truncation=True, padding="max_length"
    )
    model_inputs["labels"] = [
        [(-100 if t == tokenizer.pad_token_id else t) for t in label]
        for label in labels["input_ids"]
    ]
    return model_inputs

hf_train = Dataset.from_pandas(df_train)
hf_val   = Dataset.from_pandas(df_val)
hf_test  = Dataset.from_pandas(df_test)

tokenized_train = hf_train.map(preprocess, batched=True, remove_columns=["input_text","target_text"])
tokenized_val   = hf_val.map(preprocess,   batched=True, remove_columns=["input_text","target_text"])
tokenized_test  = hf_test.map(preprocess,  batched=True, remove_columns=["input_text","target_text"])

print(f"           Done ✅  vocab: {tokenizer.vocab_size:,}")


# ================================================
# SECTION 7: TF DATASETS
# ================================================
print(f"\n[STEP 6/7] Building TF datasets...")

def to_tf_dataset(hf_ds, shuffle=False):
    return hf_ds.to_tf_dataset(
        columns=["input_ids","attention_mask","labels"],
        shuffle=shuffle, batch_size=BATCH_SIZE
    )

tf_train = to_tf_dataset(tokenized_train, shuffle=True)
tf_val   = to_tf_dataset(tokenized_val,   shuffle=False)
tf_test  = to_tf_dataset(tokenized_test,  shuffle=False)

print(f"           Train batches : {len(tf_train):,}")
print(f"           Val   batches : {len(tf_val):,}")
print(f"           Test  batches : {len(tf_test):,}")


# ================================================
# SECTION 8: MODEL & COMPILE
# ================================================
print(f"\n[STEP 7/7] Loading t5-small...")

model = TFAutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)

num_train_steps  = len(tf_train) * EPOCHS
num_warmup_steps = num_train_steps // 10

optimizer, _ = create_optimizer(
    init_lr=LEARNING_RATE,
    num_train_steps=num_train_steps,
    num_warmup_steps=num_warmup_steps,
    weight_decay_rate=0.01
)

model.compile(optimizer=optimizer)

params = model.count_params()
print(f"           Parameters     : {params:,}")
print(f"           Size           : {(params*4)/1024/1024:.0f} MB")
print(f"           Training steps : {num_train_steps:,}")


# ================================================
# SECTION 9: TRAIN
# ================================================
print(f"\n{'='*60}")
print(f"  TRAINING STARTED")
print(f"  Epochs     : {EPOCHS} (patience=3 early stop)")
print(f"  Batch size : {BATCH_SIZE}")
print(f"  Train size : {len(df_train):,}")
print(f"  Steps/ep   : {len(tf_train):,}")
print(f"{'='*60}\n")

history = model.fit(
    tf_train,
    validation_data=tf_val,
    epochs=EPOCHS,
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(SAVE_DIR, "best_checkpoint"),
            save_weights_only=True, save_best_only=True,
            monitor="val_loss", mode="min", verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min",
            patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(SAVE_DIR, "training_log.csv"), append=False
        ),
    ]
)

best_vl = min(history.history["val_loss"])
print(f"\n{'='*60}")
print(f"  TRAINING COMPLETE  |  Best val loss: {best_vl:.4f}")
print(f"{'='*60}")
print(f"\n  {'Epoch':<8} {'Train Loss':<14} {'Val Loss'}")
print(f"  {'-'*36}")
for i, (tl, vl) in enumerate(zip(history.history["loss"], history.history["val_loss"]), 1):
    print(f"  {i:<8} {tl:<14.4f} {vl:.4f}{'  ← best' if vl == best_vl else ''}")


# ================================================
# SECTION 10: EVALUATE
# ================================================
print(f"\n{'='*60}")
print("  ROUGE EVALUATION")
print(f"{'='*60}\n")

scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
r1_scores, r2_scores, rL_scores = [], [], []

for i, row in df_test.iterrows():
    tokens = tokenizer(
        PREFIX + row["input_text"], return_tensors="tf",
        max_length=MAX_INPUT_LENGTH, truncation=True
    )
    output_ids = model.generate(
        tokens["input_ids"], attention_mask=tokens["attention_mask"],
        max_new_tokens=MAX_TARGET_LENGTH, num_beams=4,
        early_stopping=True, no_repeat_ngram_size=3, length_penalty=1.0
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

avg_r1, avg_r2, avg_rL = np.mean(r1_scores), np.mean(r2_scores), np.mean(rL_scores)

print(f"\n  {'='*40}")
print(f"  ROUGE-1 : {avg_r1:.4f}  {'✅ Good' if avg_r1 > 0.35 else '⚠️  Needs improvement'}")
print(f"  ROUGE-2 : {avg_r2:.4f}  {'✅ Good' if avg_r2 > 0.15 else '⚠️  Needs improvement'}")
print(f"  ROUGE-L : {avg_rL:.4f}  {'✅ Good' if avg_rL > 0.30 else '⚠️  Needs improvement'}")
print(f"  {'='*40}")

with open(os.path.join(SAVE_DIR, "evaluation_results.json"), "w") as f:
    json.dump({
        "rouge1": float(avg_r1), "rouge2": float(avg_r2), "rougeL": float(avg_rL),
        "test_samples": len(df_test), "train_samples": len(df_train),
        "epochs_run": len(history.history["loss"]),
        "best_val_loss": float(best_vl)
    }, f, indent=2)


# ================================================
# SECTION 11: QUALITATIVE TEST
# ================================================
print(f"\n{'='*60}")
print("  QUALITATIVE TEST")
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
        PREFIX + clause, return_tensors="tf",
        max_length=MAX_INPUT_LENGTH, truncation=True
    )
    output_ids = model.generate(
        tokens["input_ids"], attention_mask=tokens["attention_mask"],
        max_new_tokens=MAX_TARGET_LENGTH, num_beams=4,
        early_stopping=True, no_repeat_ngram_size=3, length_penalty=1.0
    )
    result = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"  [{i}] INPUT  : {clause[:80]}...")
    print(f"       OUTPUT : {result}\n")


# ================================================
# SECTION 12: SAVE
# ================================================
print(f"{'='*60}")
print("  SAVING")
print(f"{'='*60}\n")

model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print(f"  Saved to: {SAVE_DIR}")
for fname in sorted(os.listdir(SAVE_DIR)):
    fpath = os.path.join(SAVE_DIR, fname)
    if os.path.isfile(fpath):
        print(f"    {fname:<45} {os.path.getsize(fpath)/1024/1024:.1f} MB")


# ================================================
# FINAL SUMMARY
# ================================================
print(f"\n{'='*60}")
print("  COMPLETE SUMMARY")
print(f"{'='*60}")
print(f"  EE21 samples      : {len(df_ee21):,}")
print(f"  Kaggle samples    : {len(df_kaggle):,}")
print(f"  Total train       : {len(df_train):,}")
print(f"  Epochs completed  : {len(history.history['loss'])}")
print(f"  Best val loss     : {best_vl:.4f}")
print(f"  ROUGE-1           : {avg_r1:.4f}")
print(f"  ROUGE-2           : {avg_r2:.4f}")
print(f"  ROUGE-L           : {avg_rL:.4f}")
print(f"  Saved to          : {SAVE_DIR}")
print(f"{'='*60}\n")