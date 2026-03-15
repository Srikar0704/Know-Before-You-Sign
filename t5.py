"""
================================================
T5 Legal Simplifier — PyTorch Version v3
Two-Stage Training — Fixed Generation

Fixes vs v2:
  - S2_EPOCHS increased to 15 (val loss still falling at 5)
  - S2_PATIENCE increased to 5
  - length_penalty 2.0 (was 1.0) — penalizes long outputs
  - repetition_penalty 2.5 — stops copying input phrases
  - max_new_tokens 48 (was 64) — forces shorter summaries
================================================
"""

import os, re, glob, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from rouge_score import rouge_scorer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("    T5 Legal Simplifier — PyTorch v3")
print("=" * 60)
print(f"    PyTorch : {torch.__version__}")
print(f"    Device  : {device}")
if torch.cuda.is_available():
    print(f"    GPU     : {torch.cuda.get_device_name(0)}")
    print(f"    VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print("=" * 60)

# ── SETTINGS ────────────────────────────────────
MODEL_CHECKPOINT    = "t5-small"
KAGGLE_DATASET_PATH = r"C:\Users\nikhi\Downloads\final\T5\legal_ai_project\datasets\kaggle_tos"
MAX_KAGGLE_SAMPLES  = None

S1_BATCH_SIZE  = 16
S1_EPOCHS      = 1
S1_LR          = 5e-5
S1_ACCUM_STEPS = 2

S2_BATCH_SIZE  = 8
S2_EPOCHS      = 15       # FIX 1: was 5, val loss still falling
S2_LR          = 3e-5
S2_ACCUM_STEPS = 4
S2_PATIENCE    = 5        # FIX 2: was 3, give more room to improve

MAX_INPUT_LENGTH  = 256
MAX_TARGET_LENGTH = 64
WEIGHT_DECAY      = 0.01
WARMUP_RATIO      = 0.1
DROPOUT_RATE      = 0.1

# FIX 3: generation parameters to stop copying
GEN_MAX_NEW_TOKENS    = 48       # was 64
GEN_LENGTH_PENALTY    = 2.0      # was 1.0 — penalizes long outputs
GEN_REPETITION_PENALTY = 2.5     # NEW — stops repeating input phrases
GEN_NUM_BEAMS         = 4
GEN_NO_REPEAT_NGRAM   = 3

PREFIX   = "simplify legal clause: "
SAVE_DIR = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier_v3"
os.makedirs(SAVE_DIR, exist_ok=True)
STAGE1_PATH = os.path.join(SAVE_DIR, "stage1_kaggle")
STAGE2_PATH = os.path.join(SAVE_DIR, "stage2_ee21_best")
FINAL_PATH  = os.path.join(SAVE_DIR, "final_model")


# ── SECTION 2: EE21 ─────────────────────────────
print("\n[STEP 1/6] Loading EE21/ToS-Summaries...")
raw_ee21 = load_dataset("EE21/ToS-Summaries", split="train")
df_ee21 = pd.DataFrame({
    "input_text"  : [str(x).strip() for x in raw_ee21["plain_text"]],
    "target_text" : [str(x).strip() for x in raw_ee21["summary"]],
})
df_ee21 = df_ee21[df_ee21["input_text"].str.len()  > 30]
df_ee21 = df_ee21[df_ee21["target_text"].str.len() > 10]
df_ee21 = df_ee21[df_ee21["input_text"] != df_ee21["target_text"]]
df_ee21 = df_ee21[~df_ee21["target_text"].isin(["nan","None",""])]
df_ee21 = df_ee21[~df_ee21["input_text"].isin(["nan","None",""])]
df_ee21 = df_ee21.drop_duplicates(subset=["input_text"]).reset_index(drop=True)
print(f"           EE21 samples : {len(df_ee21)}")

ee21_hf     = Dataset.from_pandas(df_ee21[["input_text","target_text"]])
ee21_split1 = ee21_hf.train_test_split(test_size=0.2, seed=42)
ee21_split2 = ee21_split1["test"].train_test_split(test_size=0.5, seed=42)
df_ee21_train = ee21_split1["train"].to_pandas().reset_index(drop=True)
df_ee21_val   = ee21_split2["train"].to_pandas().reset_index(drop=True)
df_ee21_test  = ee21_split2["test"].to_pandas().reset_index(drop=True)
print(f"           Train: {len(df_ee21_train)} | Val: {len(df_ee21_val)} | Test: {len(df_ee21_test)}")


# ── SECTION 3: KAGGLE ───────────────────────────
print(f"\n[STEP 2/6] Loading Kaggle corpus...")
print(f"           Path: {KAGGLE_DATASET_PATH}")

if not os.path.exists(KAGGLE_DATASET_PATH):
    print("  ❌ Path not found — Stage 1 will be skipped")
    df_kaggle = pd.DataFrame(columns=["input_text","target_text"])
else:
    txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH, "**/*.txt"), recursive=True)
    if not txt_files:
        txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH, "*.txt"))
    print(f"           Files found: {len(txt_files)}")

    def clean_text(text):
        text = re.sub(r'&amp;','&',text); text = re.sub(r'&lt;','<',text)
        text = re.sub(r'&gt;','>',text)
        text = re.sub(r'â€™|â€œ|â€|â',"'",text)
        text = re.sub(r'\xa0',' ',text); text = re.sub(r'<[^>]+>',' ',text)
        text = re.sub(r'\n{3,}','\n\n',text); text = re.sub(r'[ \t]+',' ',text)
        return text.strip()

    def chunk_document(text, min_len=80, max_len=500):
        chunks = []
        for p in re.split(r'\n\n+', text):
            p = p.strip()
            if len(p) < min_len or (p.isupper() and len(p)<150) or p.count('\n')>10:
                continue
            if len(p) <= max_len:
                chunks.append(p)
            else:
                sentences = re.split(r'(?<=[.!?])\s+', p)
                buf = ""
                for s in sentences:
                    if len(buf)+len(s) <= max_len: buf += " "+s
                    else:
                        if len(buf.strip()) >= min_len: chunks.append(buf.strip())
                        buf = s
                if len(buf.strip()) >= min_len: chunks.append(buf.strip())
        return chunks

    def make_pseudo_target(chunk):
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', chunk) if len(s.strip())>10]
        if not sentences: return chunk[:200]
        if len(sentences) >= 2:
            combined = sentences[0]+' '+sentences[1]
            if len(combined) <= 250: return combined
        first = sentences[0]
        return first[:200].rsplit(' ',1)[0]+'...' if len(first)>200 else first

    LEGAL_FLAGS = {
        r'arbitrat':                  'Disputes go to arbitration not court.',
        r'class action':              'You cannot join class action lawsuits.',
        r'terminat|suspend':          'Your account can be terminated.',
        r'not sell.*personal|personal.*not sell': 'This service does not sell your data.',
        r'third.party|third party':   'Your data is shared with third parties.',
        r'\bliabilit|\bliable\b':     'The service limits its liability.',
        r'governing law|jurisdiction':'Legal disputes go to a specific court.',
        r'modify.*terms|change.*terms|update.*terms': 'Terms can be changed at any time.',
    }

    def enrich_target(chunk, base_target):
        flags = [flag for pat,flag in LEGAL_FLAGS.items() if re.search(pat, chunk.lower())]
        if flags:
            combined = ' '.join(flags[:2])+' '+base_target
            return combined[:300].rsplit(' ',1)[0]+'...' if len(combined)>300 else combined
        return base_target

    rows = []
    print("           Processing...", end="", flush=True)
    for i, f in enumerate(txt_files):
        try:
            with open(f,'r',encoding='utf-8',errors='ignore') as fh:
                text = clean_text(fh.read())
                for chunk in chunk_document(text):
                    rows.append({
                        "input_text"  : chunk,
                        "target_text" : enrich_target(chunk, make_pseudo_target(chunk))
                    })
        except Exception: pass
        if (i+1) % 1000 == 0: print(f" {i+1}", end="", flush=True)
    print(f" {len(txt_files)} done!")

    df_kaggle = pd.DataFrame(rows)
    df_kaggle = df_kaggle[df_kaggle["input_text"].str.len()  > 80]
    df_kaggle = df_kaggle[df_kaggle["target_text"].str.len() > 20]
    df_kaggle = df_kaggle[df_kaggle["input_text"] != df_kaggle["target_text"]
        ].drop_duplicates(subset=["input_text"]).reset_index(drop=True)
    if MAX_KAGGLE_SAMPLES and len(df_kaggle) > MAX_KAGGLE_SAMPLES:
        df_kaggle = df_kaggle.sample(n=MAX_KAGGLE_SAMPLES, random_state=42).reset_index(drop=True)
    print(f"           Kaggle chunks: {len(df_kaggle):,} ✅")


# ── SECTION 4: TOKENIZER ────────────────────────
print(f"\n[STEP 3/6] Setting up tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
print(f"           Vocab size: {tokenizer.vocab_size:,}")

class LegalDataset(TorchDataset):
    def __init__(self, dataframe):
        self.inputs  = [PREFIX+t for t in dataframe["input_text"].tolist()]
        self.targets = dataframe["target_text"].tolist()
    def __len__(self): return len(self.inputs)
    def __getitem__(self, idx):
        enc = tokenizer(self.inputs[idx], max_length=MAX_INPUT_LENGTH,
            truncation=True, padding="max_length", return_tensors="pt")
        dec = tokenizer(self.targets[idx], max_length=MAX_TARGET_LENGTH,
            truncation=True, padding="max_length", return_tensors="pt")
        label_ids = dec["input_ids"].squeeze().clone()
        label_ids[label_ids == tokenizer.pad_token_id] = -100
        return {
            "input_ids"      : enc["input_ids"].squeeze(),
            "attention_mask" : enc["attention_mask"].squeeze(),
            "labels"         : label_ids
        }


# ── SECTION 5: TRAINING FUNCTION ────────────────
def run_training(model, train_df, val_df, epochs, batch_size, lr,
                 accum_steps, patience, stage_name, save_path):
    print(f"\n{'='*60}")
    print(f"  {stage_name}")
    print(f"  Epochs: {epochs}  |  Batch: {batch_size}  |  LR: {lr}")
    print(f"  Train : {len(train_df):,}  |  Steps/ep: {len(train_df)//batch_size:,}")
    print(f"{'='*60}\n")

    train_loader = DataLoader(LegalDataset(train_df), batch_size=batch_size,
        shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(LegalDataset(val_df),   batch_size=batch_size,
        shuffle=False, num_workers=0, pin_memory=True)

    num_update_steps = (len(train_loader)//accum_steps)*epochs
    num_warmup_steps = int(num_update_steps*WARMUP_RATIO)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer,
        num_warmup_steps=num_warmup_steps, num_training_steps=num_update_steps)

    best_val_loss    = float("inf")
    patience_counter = 0
    history          = {"train_loss":[], "val_loss":[]}

    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device)
            )
            loss = outputs.loss / accum_steps
            loss.backward()
            train_loss += outputs.loss.item()
            if (step+1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
            if (step+1) % 500 == 0:
                print(f"  {stage_name} | Ep {epoch} | Step {step+1:,}/{len(train_loader):,} | Loss: {train_loss/(step+1):.4f}", flush=True)

        avg_train = train_loss/len(train_loader)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device)
                )
                val_loss += outputs.loss.item()
        avg_val = val_loss/len(val_loader)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        improved = avg_val < best_val_loss
        if improved:
            best_val_loss = avg_val; patience_counter = 0
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path); tokenizer.save_pretrained(save_path)
            flag = " ← best ✅ saved"
        else:
            patience_counter += 1
            flag = f" (patience {patience_counter}/{patience})"

        gap = avg_val/avg_train if avg_train > 0 else 0
        print(f"\n  Ep {epoch}/{epochs} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | Gap: {gap:.1f}x{flag}\n")
        if patience > 0 and patience_counter >= patience:
            print(f"  Early stopping after epoch {epoch}."); break

    print(f"\n  {stage_name} complete | Best val loss: {best_val_loss:.4f}")
    pd.DataFrame(history).to_csv(
        os.path.join(SAVE_DIR, f"{stage_name.replace(' ','_')}_log.csv"), index=False)
    return best_val_loss, history


# ── SECTION 6: LOAD MODEL ───────────────────────
print(f"\n[STEP 4/6] Loading model with dropout={DROPOUT_RATE}...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)
model.config.dropout_rate = DROPOUT_RATE
model = model.to(device)
params = sum(p.numel() for p in model.parameters())
print(f"           Parameters : {params:,}  |  Size: {(params*4)/1024/1024:.0f} MB")


# ── SECTION 7: STAGE 1 ──────────────────────────
if len(df_kaggle) > 0:
    print("\n[STEP 5/6] STAGE 1 — Kaggle pre-training")
    run_training(model=model, train_df=df_kaggle, val_df=df_ee21_val,
        epochs=S1_EPOCHS, batch_size=S1_BATCH_SIZE, lr=S1_LR,
        accum_steps=S1_ACCUM_STEPS, patience=0,
        stage_name="Stage 1 Kaggle", save_path=STAGE1_PATH)
    print(f"\n  Loading Stage 1 model for Stage 2...")
    model = AutoModelForSeq2SeqLM.from_pretrained(STAGE1_PATH)
    model.config.dropout_rate = DROPOUT_RATE
    model = model.to(device)
else:
    print("\n  Skipping Stage 1 (no Kaggle data)")


# ── SECTION 8: STAGE 2 ──────────────────────────
print("\n[STEP 6/6] STAGE 2 — EE21 fine-tuning")
best_val_loss, history_s2 = run_training(
    model=model, train_df=df_ee21_train, val_df=df_ee21_val,
    epochs=S2_EPOCHS, batch_size=S2_BATCH_SIZE, lr=S2_LR,
    accum_steps=S2_ACCUM_STEPS, patience=S2_PATIENCE,
    stage_name="Stage 2 EE21", save_path=STAGE2_PATH)


# ── SECTION 9: EVALUATE ─────────────────────────
print(f"\n{'='*60}")
print("  EVALUATION — loading best Stage 2 model")
print(f"{'='*60}\n")

model = AutoModelForSeq2SeqLM.from_pretrained(STAGE2_PATH).to(device)
model.eval()

scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
r1_scores, r2_scores, rL_scores = [], [], []
print(f"  Evaluating {len(df_ee21_test)} test samples...\n")

for i, row in df_ee21_test.iterrows():
    tokens = tokenizer(PREFIX+row["input_text"], return_tensors="pt",
        max_length=MAX_INPUT_LENGTH, truncation=True).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            tokens["input_ids"], attention_mask=tokens["attention_mask"],
            max_new_tokens=GEN_MAX_NEW_TOKENS, num_beams=GEN_NUM_BEAMS,
            early_stopping=True, no_repeat_ngram_size=GEN_NO_REPEAT_NGRAM,
            length_penalty=GEN_LENGTH_PENALTY,
            repetition_penalty=GEN_REPETITION_PENALTY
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
print(f"  ROUGE SCORES ({len(df_ee21_test)} test samples)")
print(f"  {'='*40}")
print(f"  ROUGE-1 : {avg_r1:.4f}  {'✅ Good' if avg_r1>0.35 else '⚠️  Needs improvement'}")
print(f"  ROUGE-2 : {avg_r2:.4f}  {'✅ Good' if avg_r2>0.15 else '⚠️  Needs improvement'}")
print(f"  ROUGE-L : {avg_rL:.4f}  {'✅ Good' if avg_rL>0.30 else '⚠️  Needs improvement'}")
print(f"  {'='*40}")

with open(os.path.join(SAVE_DIR,"evaluation_results.json"),"w") as f:
    json.dump({"rouge1":float(avg_r1),"rouge2":float(avg_r2),"rougeL":float(avg_rL),
        "test_samples":len(df_ee21_test),"ee21_train":len(df_ee21_train),
        "kaggle_samples":len(df_kaggle),"best_val_loss_s2":float(best_val_loss)}, f, indent=2)


# ── SECTION 10: QUALITATIVE TEST ────────────────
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
    tokens = tokenizer(PREFIX+clause, return_tensors="pt",
        max_length=MAX_INPUT_LENGTH, truncation=True).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            tokens["input_ids"], attention_mask=tokens["attention_mask"],
            max_new_tokens=GEN_MAX_NEW_TOKENS, num_beams=GEN_NUM_BEAMS,
            early_stopping=True, no_repeat_ngram_size=GEN_NO_REPEAT_NGRAM,
            length_penalty=GEN_LENGTH_PENALTY,
            repetition_penalty=GEN_REPETITION_PENALTY
        )
    result = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"  [{i}] INPUT  : {clause[:80]}...")
    print(f"       OUTPUT : {result}\n")


# ── SECTION 11: SAVE ────────────────────────────
print(f"{'='*60}")
print("  SAVING FINAL MODEL")
print(f"{'='*60}\n")
os.makedirs(FINAL_PATH, exist_ok=True)
model.save_pretrained(FINAL_PATH)
tokenizer.save_pretrained(FINAL_PATH)
print(f"  Stage 1 : {STAGE1_PATH}")
print(f"  Stage 2 : {STAGE2_PATH}")
print(f"  Final   : {FINAL_PATH}")
for fname in sorted(os.listdir(FINAL_PATH)):
    fpath = os.path.join(FINAL_PATH, fname)
    if os.path.isfile(fpath):
        print(f"    {fname:<45} {os.path.getsize(fpath)/1024/1024:.1f} MB")

print(f"\n{'='*60}")
print("  COMPLETE SUMMARY")
print(f"{'='*60}")
print(f"  GPU               : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"  EE21 train        : {len(df_ee21_train):,}")
print(f"  Kaggle (Stage 1)  : {len(df_kaggle):,}")
print(f"  Stage 2 val loss  : {best_val_loss:.4f}")
print(f"  ROUGE-1           : {avg_r1:.4f}")
print(f"  ROUGE-2           : {avg_r2:.4f}")
print(f"  ROUGE-L           : {avg_rL:.4f}")
print(f"  Final model saved : {FINAL_PATH}")
print(f"{'='*60}\n")