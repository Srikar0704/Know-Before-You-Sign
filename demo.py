"""
================================================
Legal Clause Simplifier — Faculty Demo
Know Before You Sign

Type any legal clause and press Enter.
The model will output a plain-English summary.
================================================
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ── CONFIG ──────────────────────────────────────
MODEL_PATH = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier_v3\final_model"

MAX_INPUT_LENGTH     = 256
MAX_NEW_TOKENS       = 48
NUM_BEAMS            = 4
LENGTH_PENALTY       = 2.0
REPETITION_PENALTY   = 2.5
NO_REPEAT_NGRAM_SIZE = 3
PREFIX               = "simplify legal clause: "

# ── LOAD MODEL ──────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n" + "="*60)
print("   Know Before You Sign — Legal Clause Simplifier")
print("="*60)
print(f"   Loading model...")

if not os.path.exists(MODEL_PATH):
    print(f"\n   Model not found at: {MODEL_PATH}")
    print("  Please run t5_simplifier_pytorch.py first to train the model.")
    exit(1)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
model.eval()
print(f"(device: {device})")
print("="*60)


# ── SIMPLIFY FUNCTION ───────────────────────────
def simplify(clause: str) -> str:
    tokens = tokenizer(
        PREFIX + clause.strip(),
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True
    ).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            early_stopping=True,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            length_penalty=LENGTH_PENALTY,
            repetition_penalty=REPETITION_PENALTY
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


# ── PRESET TEST CASES FOR FACULTY DEMO ──────────
DEMO_CLAUSES = [
    {
        "label": "Arbitration clause",
        "text" : "By using this service you agree to resolve all disputes "
                 "through binding arbitration and waive your right to "
                 "participate in any class action lawsuit."
    },
    {
        "label": "Data sharing clause",
        "text" : "We reserve the right to collect store and share your "
                 "personal data including browsing history location data "
                 "and purchase records with third-party advertising "
                 "partners for targeted marketing purposes."
    },
    {
        "label": "Account termination clause",
        "text" : "The company reserves the right to terminate suspend "
                 "or restrict your account access at any time without "
                 "prior notice and without any liability or obligation "
                 "to you whatsoever."
    },
    {
        "label": "Terms change clause",
        "text" : "We may update or modify these terms and conditions "
                 "at any time at our sole discretion. Your continued "
                 "use of this service after such changes constitutes "
                 "your acceptance of the new terms."
    },
    {
        "label": "Liability limitation",
        "text" : "In no event shall the company its directors employees "
                 "or agents be liable for any direct indirect consequential "
                 "or punitive damages arising from your use of this service "
                 "even if advised of the possibility of such damages."
    },
]


# ── DEMO MODE ───────────────────────────────────
def run_demo():
    print("\n  Running preset demo clauses...\n")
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
    print("  Type 'demo' to run preset test cases.")
    print("  Type 'quit' to exit.\n")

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

        print("  Simplifying...", end="", flush=True)
        result = simplify(user_input)
        print(f"\r  PLAIN ENGLISH : {result}\n")


# ── MAIN ────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # If --demo flag passed, run demo only (good for faculty presentation)
    if "--demo" in sys.argv:
        run_demo()
    else:
        # Default: run demo first then go interactive
        run_demo()
        run_interactive()