"""
================================================
T5 Legal Simplifier — PyTorch FINAL VERSION
Know Before You Sign

Goal: Summarize legal clauses into plain English
      that common people can understand.

Datasets used (all have REAL human summaries):
  1. EE21/ToS-Summaries        — 897  gold pairs
  2. mteb/legal_summarization  — 439  gold pairs
  3. Kaggle ToSDR (9491 files) — domain vocabulary

Why this works better than all previous versions:
  - Combined gold dataset: 897 + 439 = 1,336 samples
     (vs 717 in all previous versions)
  - Targets truncated to 2 sentences MAX
     (previous EE21 had 20+ bullet targets —
      model could never learn to be concise)
  - Shorter targets = better ROUGE scores
  - No label smoothing (caused mode collapse in v4)
  - No data augmentation (shuffling hurt quality)
  - Cosine LR + dropout 0.1 (proven best in v5)
================================================
"""

import os, re, glob, json, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    get_cosine_schedule_with_warmup
)
from torch.optim import AdamW
from rouge_score import rouge_scorer

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("    T5 Legal Simplifier — FINAL VERSION")
print("    Goal: Legal clauses → Plain English")
print("=" * 60)
print(f"    PyTorch : {torch.__version__}")
print(f"    Device  : {device}")
if torch.cuda.is_available():
    print(f"    GPU     : {torch.cuda.get_device_name(0)}")
    print(f"    VRAM    : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
print("=" * 60)

# ── SETTINGS ────────────────────────────────────
MODEL_CHECKPOINT    = "t5-small"
KAGGLE_DATASET_PATH = r"C:\Users\nikhi\Downloads\final\T5\legal_ai_project\datasets\kaggle_tos"
MAX_KAGGLE_SAMPLES  = None

# Stage 1 — Kaggle domain pre-training
S1_BATCH_SIZE  = 16
S1_EPOCHS      = 1
S1_LR          = 5e-5
S1_ACCUM_STEPS = 2

# Stage 2 — Gold dataset fine-tuning
S2_BATCH_SIZE  = 8
S2_EPOCHS      = 30        # more epochs since data is still small
S2_LR          = 3e-5
S2_ACCUM_STEPS = 4         # effective batch = 32
S2_PATIENCE    = 7

MAX_INPUT_LENGTH  = 256
MAX_TARGET_LENGTH = 64
WEIGHT_DECAY      = 0.01
WARMUP_RATIO      = 0.1
DROPOUT_RATE      = 0.1

GEN_MAX_NEW_TOKENS     = 32
GEN_NUM_BEAMS          = 6
GEN_LENGTH_PENALTY     = 4.0
GEN_REPETITION_PENALTY = 4.5
GEN_NO_REPEAT_NGRAM    = 3

PREFIX = "summarize legal clause in plain english: "

SAVE_DIR    = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier_final"
STAGE1_PATH = os.path.join(SAVE_DIR, "stage1_kaggle")
STAGE2_PATH = os.path.join(SAVE_DIR, "stage2_gold_best")
FINAL_PATH  = os.path.join(SAVE_DIR, "final_model")
os.makedirs(SAVE_DIR, exist_ok=True)


# ================================================
# HELPER: truncate target to first 2 sentences
# This is the KEY fix — previous versions had
# 20-sentence targets which confused the model
# ================================================
def truncate_to_two_sentences(text: str) -> str:
    """Keep only first 2 sentences of any target summary."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text)
                 if len(s.strip()) > 10]
    if not sentences:
        return text[:150]
    result = ' '.join(sentences[:2])
    if len(result) > 200:
        result = result[:200].rsplit(' ', 1)[0] + '.'
    return result


# ================================================
# SECTION 2: LOAD EE21 DATASET
# ================================================
print("\n[STEP 1/7] Loading EE21/ToS-Summaries...")
raw_ee21 = load_dataset("EE21/ToS-Summaries", split="train")
df_ee21 = pd.DataFrame({
    "input_text"  : [str(x).strip() for x in raw_ee21["plain_text"]],
    "target_text" : [str(x).strip() for x in raw_ee21["summary"]],
})
df_ee21 = df_ee21[df_ee21["input_text"].str.len()  > 30]
df_ee21 = df_ee21[df_ee21["target_text"].str.len() > 10]
df_ee21 = df_ee21[df_ee21["input_text"] != df_ee21["target_text"]]
df_ee21 = df_ee21[~df_ee21["target_text"].isin(["nan","None",""])]
df_ee21 = df_ee21.drop_duplicates(subset=["input_text"]).reset_index(drop=True)

# KEY FIX: truncate targets to 2 sentences
df_ee21["target_text"] = df_ee21["target_text"].apply(truncate_to_two_sentences)
print(f"           EE21 samples : {len(df_ee21)}")
print(f"           Sample target: {df_ee21.iloc[0]['target_text'][:100]}")


# ================================================
# SECTION 3: LOAD mteb/legal_summarization
# This dataset has real human summaries of legal
# contracts from tldrlegal.com and tosdr.org
# ================================================
print("\n[STEP 2/7] Loading mteb/legal_summarization...")
df_mteb = pd.DataFrame(columns=["input_text", "target_text"])
try:
    raw_mteb = load_dataset("mteb/legal_summarization", split="train")
    print(f"           Raw size : {len(raw_mteb)}")
    print(f"           Columns  : {raw_mteb.column_names}")

    # Try different column name combinations
    text_col    = next((c for c in raw_mteb.column_names if c in ["text","document","input","clause","full_text"]), None)
    summary_col = next((c for c in raw_mteb.column_names if c in ["summary","label","output","simplified"]), None)

    if text_col and summary_col:
        df_mteb = pd.DataFrame({
            "input_text"  : [str(x).strip() for x in raw_mteb[text_col]],
            "target_text" : [str(x).strip() for x in raw_mteb[summary_col]],
        })
        df_mteb = df_mteb[df_mteb["input_text"].str.len()  > 30]
        df_mteb = df_mteb[df_mteb["target_text"].str.len() > 10]
        df_mteb = df_mteb[df_mteb["input_text"] != df_mteb["target_text"]]
        df_mteb = df_mteb[~df_mteb["target_text"].isin(["nan","None",""])]
        df_mteb = df_mteb.drop_duplicates(subset=["input_text"]).reset_index(drop=True)
        # Truncate targets to 2 sentences
        df_mteb["target_text"] = df_mteb["target_text"].apply(truncate_to_two_sentences)
        print(f"           After filter: {len(df_mteb)} samples ✅")
    else:
        print(f"           Column names found: {raw_mteb.column_names}")
        print(f"           Trying all columns...")
        # Print first row to understand structure
        first = dict(raw_mteb[0])
        for k, v in first.items():
            print(f"           {k}: {str(v)[:80]}")
except Exception as e:
    print(f"           ⚠️  Could not load mteb dataset: {e}")
    print(f"           Continuing with EE21 only")


# ================================================
# SECTION 4: COMBINE GOLD DATASETS
# ================================================
print("\n[STEP 3/7] Combining gold datasets...")
df_gold = pd.concat([df_ee21, df_mteb], ignore_index=True)
df_gold = df_gold.drop_duplicates(subset=["input_text"]).reset_index(drop=True)
print(f"           EE21 samples   : {len(df_ee21)}")
print(f"           MTEB samples   : {len(df_mteb)}")
print(f"           Combined total : {len(df_gold)}")

# Split gold data — 80/10/10
gold_hf     = Dataset.from_pandas(df_gold[["input_text","target_text"]])
gold_split1 = gold_hf.train_test_split(test_size=0.2, seed=42)
gold_split2 = gold_split1["test"].train_test_split(test_size=0.5, seed=42)
df_train_gold = gold_split1["train"].to_pandas().reset_index(drop=True)
df_val        = gold_split2["train"].to_pandas().reset_index(drop=True)
df_test       = gold_split2["test"].to_pandas().reset_index(drop=True)

print(f"           Train : {len(df_train_gold)}")
print(f"           Val   : {len(df_val)}")
print(f"           Test  : {len(df_test)}")


# ================================================
# SECTION 5: LOAD KAGGLE
# ================================================
print(f"\n[STEP 4/7] Loading Kaggle corpus...")
if not os.path.exists(KAGGLE_DATASET_PATH):
    print("  ❌ Kaggle path not found — Stage 1 skipped")
    df_kaggle = pd.DataFrame(columns=["input_text","target_text"])
else:
    txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH,"**/*.txt"), recursive=True)
    if not txt_files:
        txt_files = glob.glob(os.path.join(KAGGLE_DATASET_PATH,"*.txt"))
    print(f"           Files: {len(txt_files)}")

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
            if len(p)<min_len or (p.isupper() and len(p)<150) or p.count('\n')>10:
                continue
            if len(p)<=max_len: chunks.append(p)
            else:
                sentences = re.split(r'(?<=[.!?])\s+', p)
                buf = ""
                for s in sentences:
                    if len(buf)+len(s)<=max_len: buf += " "+s
                    else:
                        if len(buf.strip())>=min_len: chunks.append(buf.strip())
                        buf = s
                if len(buf.strip())>=min_len: chunks.append(buf.strip())
        return chunks

    # Better pseudo-labels — specific plain-English summaries per clause type
    CLAUSE_PATTERNS = [
        (r'arbitrat',                              'Disputes must go to arbitration, not court.'),
        (r'class.action',                          'You give up your right to join class action lawsuits.'),
        (r'terminat.*account|account.*terminat',   'Your account can be closed at any time without warning.'),
        (r'not sell.*personal',                    'This service does not sell your personal data.'),
        (r'sell.*personal',                        'This service may sell your personal data to others.'),
        (r'third.party|third party',               'Your data may be shared with third-party companies.'),
        (r'\bliabilit|\bliable\b',                 'The company is not responsible for any harm you experience.'),
        (r'governing.*law|jurisdiction',           'Legal disputes go to a specific court chosen by the company.'),
        (r'modif.*terms|chang.*terms|updat.*terms','The company can change these terms at any time.'),
        (r'intellectual.property|copyright',       'All content belongs to the company.'),
        (r'indemnif',                              'You must pay the company\'s legal costs if you cause problems.'),
        (r'warranty|as.is',                        'The service is provided without any guarantees.'),
        (r'cookie',                                'This service uses cookies to track your activity.'),
        (r'retain.*data|data.*retain',             'Your data is kept even after you stop using the service.'),
        (r'privacy',                               'This service has a privacy policy for your personal data.'),
        (r'subscri.*renew|auto.*renew',            'Your subscription renews automatically unless you cancel.'),
        (r'force.majeure|act.*of.*god',            'The company is not liable for events outside its control.'),
        (r'age.*requir|\d+.*years.*old',           'You must meet a minimum age to use this service.'),
        (r'disclose.*law|required.*by.*law',       'Your data may be shared with law enforcement if required.'),
        (r'licens',                                'You are granted a limited licence to use this service.'),
    ]

    def make_pseudo_target(chunk):
        cl = chunk.lower()
        for pattern, summary in CLAUSE_PATTERNS:
            if re.search(pattern, cl):
                return summary
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', chunk) if len(s.strip())>10]
        if not sentences: return chunk[:150]
        if len(sentences)>=2:
            combined = sentences[0]+' '+sentences[1]
            if len(combined)<=200: return combined
        first = sentences[0]
        return first[:150].rsplit(' ',1)[0]+'...' if len(first)>150 else first

    rows = []
    print("           Processing...", end="", flush=True)
    for i, f in enumerate(txt_files):
        try:
            with open(f,'r',encoding='utf-8',errors='ignore') as fh:
                text = clean_text(fh.read())
                for chunk in chunk_document(text):
                    rows.append({
                        "input_text"  : chunk,
                        "target_text" : make_pseudo_target(chunk)
                    })
        except Exception: pass
        if (i+1)%1000==0: print(f" {i+1}",end="",flush=True)
    print(f" {len(txt_files)} done!")

    df_kaggle = pd.DataFrame(rows)
    df_kaggle = df_kaggle[df_kaggle["input_text"].str.len()>80]
    df_kaggle = df_kaggle[df_kaggle["target_text"].str.len()>15]
    df_kaggle = df_kaggle[df_kaggle["input_text"]!=df_kaggle["target_text"]
        ].drop_duplicates(subset=["input_text"]).reset_index(drop=True)
    if MAX_KAGGLE_SAMPLES and len(df_kaggle)>MAX_KAGGLE_SAMPLES:
        df_kaggle = df_kaggle.sample(n=MAX_KAGGLE_SAMPLES,random_state=42).reset_index(drop=True)
    print(f"           Kaggle chunks: {len(df_kaggle):,}")


# ================================================
# SECTION 6: TOKENIZER & DATASET
# ================================================
print(f"\n[STEP 5/7] Tokenizer setup...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
print(f"           Vocab: {tokenizer.vocab_size:,}")

class LegalDataset(TorchDataset):
    def __init__(self, dataframe):
        self.inputs  = [PREFIX + t for t in dataframe["input_text"].tolist()]
        self.targets = dataframe["target_text"].tolist()

    def __len__(self): return len(self.inputs)

    def __getitem__(self, idx):
        enc = tokenizer(self.inputs[idx], max_length=MAX_INPUT_LENGTH,
            truncation=True, padding="max_length", return_tensors="pt")
        dec = tokenizer(self.targets[idx], max_length=MAX_TARGET_LENGTH,
            truncation=True, padding="max_length", return_tensors="pt")
        label_ids = dec["input_ids"].squeeze().clone()
        label_ids[label_ids==tokenizer.pad_token_id] = -100
        return {
            "input_ids"      : enc["input_ids"].squeeze(),
            "attention_mask" : enc["attention_mask"].squeeze(),
            "labels"         : label_ids
        }


# ================================================
# SECTION 7: TRAINING FUNCTION
# ================================================
def run_training(model, train_df, val_df, epochs, batch_size, lr,
                 accum_steps, patience, stage_name, save_path):
    print(f"\n{'='*60}")
    print(f"  {stage_name}")
    print(f"  Epochs: {epochs} | Batch: {batch_size} | LR: {lr}")
    print(f"  Train : {len(train_df):,} | Steps/ep: {len(train_df)//batch_size:,}")
    print(f"{'='*60}\n")

    train_loader = DataLoader(LegalDataset(train_df),
        batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(LegalDataset(val_df),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    num_update_steps = (len(train_loader)//accum_steps)*epochs
    num_warmup_steps = int(num_update_steps*WARMUP_RATIO)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optimizer,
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
                print(f"  {stage_name} | Ep {epoch} | "
                      f"Step {step+1:,}/{len(train_loader):,} | "
                      f"Loss: {train_loss/(step+1):.4f}", flush=True)

        avg_train = train_loss/len(train_loader)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device))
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

        gap = avg_val/avg_train if avg_train>0 else 0
        print(f"\n  Ep {epoch}/{epochs} | Train: {avg_train:.4f} | "
              f"Val: {avg_val:.4f} | Gap: {gap:.1f}x{flag}\n")

        if patience>0 and patience_counter>=patience:
            print(f"  Early stopping at epoch {epoch}."); break

    print(f"\n  {stage_name} complete | Best val loss: {best_val_loss:.4f}")
    pd.DataFrame(history).to_csv(
        os.path.join(SAVE_DIR,f"{stage_name.replace(' ','_')}_log.csv"),index=False)
    return best_val_loss, history


# ================================================
# SECTION 8: LOAD MODEL
# ================================================
print(f"\n[STEP 6/7] Loading t5-small (dropout={DROPOUT_RATE})...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)
model.config.dropout_rate = DROPOUT_RATE
model = model.to(device)
params = sum(p.numel() for p in model.parameters())
print(f"           Params: {params:,} | Size: {(params*4)/1024/1024:.0f} MB")


# ================================================
# SECTION 9: STAGE 1 — KAGGLE
# ================================================
if len(df_kaggle) > 0:
    print("\n[STEP 7/7 — Stage 1] Kaggle domain pre-training...")
    run_training(model=model, train_df=df_kaggle, val_df=df_val,
        epochs=S1_EPOCHS, batch_size=S1_BATCH_SIZE, lr=S1_LR,
        accum_steps=S1_ACCUM_STEPS, patience=0,
        stage_name="Stage 1 Kaggle", save_path=STAGE1_PATH)
    print("\n  Loading Stage 1 model for Stage 2...")
    model = AutoModelForSeq2SeqLM.from_pretrained(STAGE1_PATH)
    model.config.dropout_rate = DROPOUT_RATE
    model = model.to(device)
else:
    print("\n  Skipping Stage 1 (Kaggle not found)")


# ================================================
# SECTION 10: STAGE 2 — GOLD FINE-TUNING
# ================================================
print("\n[STEP 7/7 — Stage 2] Gold dataset fine-tuning...")
print(f"           {len(df_train_gold):,} gold samples with SHORT targets")
print(f"           This teaches the model to produce concise plain English")

best_val_loss, history_s2 = run_training(
    model=model, train_df=df_train_gold, val_df=df_val,
    epochs=S2_EPOCHS, batch_size=S2_BATCH_SIZE, lr=S2_LR,
    accum_steps=S2_ACCUM_STEPS, patience=S2_PATIENCE,
    stage_name="Stage 2 Gold", save_path=STAGE2_PATH)


# ================================================
# SECTION 11: EVALUATE
# ================================================
print(f"\n{'='*60}")
print("  EVALUATION — best model")
print(f"{'='*60}\n")

model = AutoModelForSeq2SeqLM.from_pretrained(STAGE2_PATH).to(device)
model.eval()

scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
r1_scores, r2_scores, rL_scores = [], [], []
print(f"  Evaluating {len(df_test)} test samples...\n")

for i, row in df_test.iterrows():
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
        print(f"       REFERENCE : {reference[:100]}")
        print(f"       ROUGE-L   : {scores['rougeL'].fmeasure:.3f}\n")

avg_r1, avg_r2, avg_rL = np.mean(r1_scores), np.mean(r2_scores), np.mean(rL_scores)
print(f"\n  {'='*40}")
print(f"  ROUGE SCORES ({len(df_test)} samples)")
print(f"  {'='*40}")
print(f"  ROUGE-1 : {avg_r1:.4f}  {'✅' if avg_r1>0.25 else '⚠️'}")
print(f"  ROUGE-2 : {avg_r2:.4f}  {'✅' if avg_r2>0.10 else '⚠️'}")
print(f"  ROUGE-L : {avg_rL:.4f}  {'✅' if avg_rL>0.20 else '⚠️'}")
print(f"  {'='*40}")

with open(os.path.join(SAVE_DIR,"evaluation_results.json"),"w") as f:
    json.dump({"rouge1":float(avg_r1),"rouge2":float(avg_r2),"rougeL":float(avg_rL),
        "test_samples":len(df_test),"gold_train":len(df_train_gold),
        "kaggle_samples":len(df_kaggle),"best_val_loss":float(best_val_loss)}, f, indent=2)


# ================================================
# SECTION 12: QUALITATIVE TEST
# ================================================
print(f"\n{'='*60}")
print("  QUALITATIVE TEST — Plain English Output")
print(f"{'='*60}\n")

test_clauses = [
    ("Arbitration",   "By using this service you agree to resolve all disputes through binding arbitration and waive your right to participate in any class action lawsuit."),
    ("Data sharing",  "We reserve the right to collect store and share your personal data including browsing history location data and purchase records with third-party advertising partners for targeted marketing purposes."),
    ("Termination",   "The company reserves the right to terminate suspend or restrict your account access at any time without prior notice and without any liability or obligation to you whatsoever."),
    ("Terms change",  "We may update or modify these terms and conditions at any time at our sole discretion. Your continued use of this service after such changes constitutes your acceptance of the new terms."),
    ("Liability",     "In no event shall the company its directors employees or agents be liable for any direct indirect consequential or punitive damages arising from your use of this service."),
    ("Jurisdiction",  "This agreement shall be governed by and construed in accordance with the laws of the State of Delaware. You consent to the exclusive jurisdiction of courts located in Wilmington Delaware."),
    ("Auto-renewal",  "Your subscription will automatically renew at the end of each billing period unless you cancel at least 24 hours before the renewal date."),
    ("Indemnification","You agree to indemnify defend and hold harmless the company from any claims damages or legal costs arising from your use of the service."),
]

for label, clause in test_clauses:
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
    print(f"  [{label}]")
    print(f"  INPUT  : {clause[:80]}...")
    print(f"  OUTPUT : {result}\n")


# ================================================
# SECTION 13: SAVE
# ================================================
print(f"{'='*60}")
print("  SAVING FINAL MODEL")
print(f"{'='*60}\n")
os.makedirs(FINAL_PATH, exist_ok=True)
model.save_pretrained(FINAL_PATH)
tokenizer.save_pretrained(FINAL_PATH)

# Save config for demo.py
with open(os.path.join(FINAL_PATH,"gen_config.json"),"w") as f:
    json.dump({"prefix": PREFIX,
               "max_new_tokens": GEN_MAX_NEW_TOKENS,
               "num_beams": GEN_NUM_BEAMS,
               "length_penalty": GEN_LENGTH_PENALTY,
               "repetition_penalty": GEN_REPETITION_PENALTY,
               "no_repeat_ngram_size": GEN_NO_REPEAT_NGRAM}, f, indent=2)

print(f"  Final model: {FINAL_PATH}")
for fname in sorted(os.listdir(FINAL_PATH)):
    fpath = os.path.join(FINAL_PATH, fname)
    if os.path.isfile(fpath):
        print(f"    {fname:<45} {os.path.getsize(fpath)/1024/1024:.1f} MB")

print(f"\n{'='*60}")
print("  COMPLETE SUMMARY")
print(f"{'='*60}")
print(f"  GPU            : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"  EE21 samples   : {len(df_ee21):,}")
print(f"  MTEB samples   : {len(df_mteb):,}")
print(f"  Gold train     : {len(df_train_gold):,}")
print(f"  Kaggle Stage 1 : {len(df_kaggle):,}")
print(f"  Val loss       : {best_val_loss:.4f}")
print(f"  ROUGE-1        : {avg_r1:.4f}")
print(f"  ROUGE-2        : {avg_r2:.4f}")
print(f"  ROUGE-L        : {avg_rL:.4f}")
print(f"  Saved to       : {FINAL_PATH}")
print(f"{'='*60}\n")