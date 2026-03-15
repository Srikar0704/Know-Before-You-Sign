"""
================================================
Legal Clause Simplifier — Faculty Demo v6
Know Before You Sign

Fixes vs v5 demo:
  - Hallucination filter (BAD_PREFIXES blacklist)
  - Word overlap filter (>45% overlap = copy = strip)
  - Retry mechanism: if output is bad, re-generates
    with stronger settings (rep_penalty 5.0, len 5.0)
  - Points to v6 final_model
  - Cleaner faculty presentation output format
================================================
"""

import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ── CONFIG ──────────────────────────────────────
MODEL_PATH = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier_v6\final_model"

MAX_INPUT_LENGTH     = 256
GEN_MAX_NEW_TOKENS   = 28
GEN_MIN_LENGTH       = 8
GEN_NUM_BEAMS        = 6
GEN_LENGTH_PENALTY   = 4.0
GEN_REP_PENALTY      = 4.5
GEN_NO_REPEAT_NGRAM  = 3
PREFIX               = "simplify legal clause: "

# Outputs that start with these are hallucinations — reject and retry
BAD_PREFIXES = [
    "there is a date of the last update",
    "the service provides information about",
    "the service provides details about what kinds",
    "last updated",
    "information collection",
]

# At least 2 of these must appear for input to be treated as legal text
LEGAL_KEYWORDS = [
    "agreement", "service", "terms", "policy", "privacy", "data", "user",
    "account", "liability", "rights", "company", "shall", "may", "consent",
    "jurisdiction", "arbitration", "terminate", "collect", "personal",
    "information", "cookies", "third", "party", "license", "intellectual",
    "property", "warranty", "damages", "indemnify", "governed", "law",
    "obligation", "clause", "contract", "govern", "dispute", "waive",
    "modify", "discontinue", "suspend", "restrict", "disclose", "retain"
]

# ── LOAD MODEL ──────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n" + "=" * 60)
print("   Know Before You Sign — Legal Clause Simplifier v6")
print("=" * 60)
print(f"   Loading model...", end="", flush=True)

if not os.path.exists(MODEL_PATH):
    print(f"\n\n  ❌ Model not found at:\n  {MODEL_PATH}")
    print("  Run t5_simplifier_v6.py first to train and save the model.")
    exit(1)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
model.eval()
print(f" Ready! (device: {device})")
print("=" * 60)


# ── HELPERS ─────────────────────────────────────
def is_bad_prefix(text: str) -> bool:
    t = text.lower().strip()
    return any(t.startswith(bp) for bp in BAD_PREFIXES)


def word_overlap_ratio(sentence: str, source: str) -> float:
    src_words  = set(re.sub(r'[^\w\s]', '', source.lower()).split())
    sent_words = re.sub(r'[^\w\s]', '', sentence.lower()).split()
    if not sent_words:
        return 0.0
    return sum(1 for w in sent_words if w in src_words) / len(sent_words)


def post_process(raw: str, source: str) -> str:
    """Remove verbatim copy sentences and hallucination prefixes."""
    if is_bad_prefix(raw):
        return ""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw) if len(s.strip()) > 5]
    clean = [s for s in sentences if word_overlap_ratio(s, source) < 0.45]
    return clean[0] if clean else ""


def _generate(clause: str, rep_pen: float, len_pen: float, max_tok: int) -> str:
    tokens = tokenizer(
        PREFIX + clause.strip(),
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True
    ).to(device)
    with torch.no_grad():
        ids = model.generate(
            tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            max_new_tokens=max_tok,
            min_length=GEN_MIN_LENGTH,
            num_beams=GEN_NUM_BEAMS,
            early_stopping=True,
            no_repeat_ngram_size=GEN_NO_REPEAT_NGRAM,
            length_penalty=len_pen,
            repetition_penalty=rep_pen,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def simplify(clause: str) -> str:
    # Pass 1 — normal settings
    raw = _generate(clause, GEN_REP_PENALTY, GEN_LENGTH_PENALTY, GEN_MAX_NEW_TOKENS)
    result = post_process(raw, clause)
    if result:
        return result

    # Pass 2 — stricter settings (retry)
    raw2   = _generate(clause, 5.0, 5.0, 20)
    result2 = post_process(raw2, clause)
    if result2:
        return result2

    # Last resort — return first sentence of either output
    for candidate in [raw, raw2]:
        if not is_bad_prefix(candidate):
            first = candidate.split('.')[0].strip()
            if first:
                return first + '.'

    return "This clause restricts your legal rights."


def is_legal_text(text: str) -> bool:
    tl = text.lower()
    return sum(1 for kw in LEGAL_KEYWORDS if kw in tl) >= 2


# ── PRESET DEMO CLAUSES ─────────────────────────
DEMO_CLAUSES = [
    {
        "label": "Arbitration clause",
        "text" : "By using this service you agree to resolve all disputes through "
                 "binding arbitration and waive your right to participate in any "
                 "class action lawsuit."
    },
    {
        "label": "Data collection clause",
        "text" : "We reserve the right to collect store and share your personal data "
                 "including browsing history location data and purchase records with "
                 "third-party advertising partners for targeted marketing purposes."
    },
    {
        "label": "Account termination clause",
        "text" : "The company reserves the right to terminate suspend or restrict your "
                 "account access at any time without prior notice and without any "
                 "liability or obligation to you whatsoever."
    },
    {
        "label": "Terms change clause",
        "text" : "We may update or modify these terms and conditions at any time at "
                 "our sole discretion. Your continued use of this service after such "
                 "changes constitutes your acceptance of the new terms."
    },
    {
        "label": "Liability limitation",
        "text" : "In no event shall the company its directors employees or agents be "
                 "liable for any direct indirect consequential or punitive damages "
                 "arising from your use of this service even if advised of the "
                 "possibility of such damages."
    },
    {
        "label": "Jurisdiction clause",
        "text" : "This agreement shall be governed by and construed in accordance with "
                 "the laws of the State of Delaware. You consent to the exclusive "
                 "jurisdiction of courts located in Wilmington Delaware for any disputes."
    },
    {
        "label": "Data retention",
        "text" : "We may retain your personal data for as long as necessary to fulfil "
                 "the purposes outlined in this policy unless a longer retention period "
                 "is required or permitted by law."
    },
    {
        "label": "Intellectual property",
        "text" : "All content trademarks service marks trade names logos and icons are "
                 "proprietary to the company. Nothing in this agreement shall be "
                 "construed as granting any license or right to use any trademark "
                 "without prior written consent."
    },
]


# ── RUN DEMO ────────────────────────────────────
def run_demo():
    print("\n  ── Preset Demo Clauses ──")
    print("─" * 60)
    for item in DEMO_CLAUSES:
        print(f"\n  [{item['label']}]")
        print(f"  INPUT  : {item['text'][:90]}...")
        result = simplify(item['text'])
        print(f"  OUTPUT : {result}")
        print("─" * 60)


# ── INTERACTIVE MODE ─────────────────────────────
def run_interactive():
    print("\n  Type a legal clause and press Enter.")
    print("  Commands:  demo = run presets  |  quit = exit\n")

    while True:
        print("─" * 60)
        try:
            user_input = input("  YOUR CLAUSE: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Exiting. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("\n  Exiting. Goodbye!")
            break
        if user_input.lower() == "demo":
            run_demo()
            continue

        if not is_legal_text(user_input):
            print("\n  ⚠️  This does not appear to be a legal clause.")
            print("  This model simplifies Terms of Service and Privacy Policy clauses.\n")
            continue

        print("  Simplifying...", end="", flush=True)
        result = simplify(user_input)
        print(f"\r  PLAIN ENGLISH : {result}\n")


# ── MAIN ────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        run_demo()
    else:
        run_demo()
        run_interactive()