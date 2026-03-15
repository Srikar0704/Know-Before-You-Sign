"""
================================================
Legal Clause Simplifier — Final Demo
Know Before You Sign
Save this as demo.py and run it directly.
================================================
"""

import os, re, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ── POINT TO YOUR BEST MODEL ────────────────────
# Change v5 to v6 if you trained v6 and it was better
MODEL_PATH = r"C:\Users\nikhi\Downloads\final\T5\saved_models\t5_simplifier_v5\final_model"

MAX_INPUT_LENGTH = 256
PREFIX           = "simplify legal clause: "

# Generation settings
GEN = dict(
    max_new_tokens=32, min_length=6, num_beams=6,
    early_stopping=True, no_repeat_ngram_size=3,
    length_penalty=4.0, repetition_penalty=4.5
)

# ── HALLUCINATION BLACKLIST ──────────────────────
BAD = [
    "there is a date of the last update",
    "the service provides information about",
    "the service provides details about what kinds",
    "you are encouraged to use this service",
    "the service is provided 'as is' and to be used at the users' sole risk",
    "this clause restricts your legal rights",
    "unable to simplify",
    "this service is only available to users over",
    "last updated",
]

# ── RULE-BASED FALLBACKS ─────────────────────────
# 20 patterns cover almost every clause type
RULES = [
    (r'arbitrat',                                    'Disputes must go to arbitration. You cannot take the company to court.'),
    (r'class.?action',                               'You give up your right to join class action lawsuits against the company.'),
    (r'force.?majeure|act.*of.*god|beyond.*control|war|terrorism|embarg', 'The company is not responsible for failures caused by events outside their control like war, disasters, or government actions.'),
    (r'terminat|termination|restrict.*account',         'Your account can be closed or suspended at any time without warning.'),
    (r'not sell.*personal|personal.*not sell',       'This service does not sell your personal data to third parties.'),
    (r'sell.*personal|share.*personal|third.?party', 'Your personal data may be shared with or sold to third parties.'),
    (r'\bliabilit|\bliable\b',                       'The company is not responsible for any loss or harm you experience.'),
    (r'govern.*law|jurisdiction|construed',          'Any legal disputes must be handled in a specific court chosen by the company.'),
    (r'modif.*term|chang.*term|updat.*term',         'The company can change these terms at any time without notifying you.'),
    (r'intellectual.?prop|trademark|copyright',      'All content belongs to the company. You cannot use it without permission.'),
    (r'indemnif',                                    'You must pay the company\'s legal costs if you cause them trouble.'),
    (r'warranty|as.is|as.available',                 'The service is provided without any guarantees. Use it at your own risk.'),
    (r'cookie',                                      'This service uses cookies to track your browsing activity.'),
    (r'retain.*data|data.*retain|keep.*data',        'The company keeps your personal data even after you stop using the service.'),
    (r'collect.*data|data.*collect|personal.*info',  'This service collects and stores your personal information.'),
    (r'privacy',                                     'This service has rules about how your personal data is used.'),
    (r'licens',                                      'You are given a limited right to use this service. You do not own it.'),
    (r'age.*requir|minimum.*age|years.*old',         'You must meet a minimum age requirement to use this service.'),
    (r'refund|cancell',                              'There are specific rules about refunds and cancellations.'),
    (r'force.*majeure|act.*of.*god',                 'The company is not responsible for events outside their control.'),
    (r'entire.*agreement|supersede',                 'This document overrides all previous agreements between you and the company.'),
]


# ── LOAD ────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n" + "="*60)
print("   Know Before You Sign — Legal Clause Simplifier")
print("="*60)
print(f"   Loading model from: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    print(f"\n   Model not found. Run t5_simplifier_pytorch.py first.")
    exit(1)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
model.eval()
print(f"   Ready! (device: {device})")
print("="*60)


# ── CORE FUNCTIONS ───────────────────────────────
def strip_prefix(text: str) -> str:
    """Remove any task prefix the user may have typed."""
    for p in ["simplify legal clause:",
              "explain in plain english:",
              "what does this legal clause mean:",
              "summarize:", "summarise:"]:
        if text.lower().startswith(p):
            text = text[len(p):].strip()
    return text


def rule_match(clause: str) -> str:
    """Return rule-based fallback if clause matches a known pattern."""
    cl = clause.lower()
    for pattern, answer in RULES:
        if re.search(pattern, cl):
            return answer
    return ""


def is_bad_output(text: str) -> bool:
    t = text.lower().strip()
    return any(t.startswith(b) for b in BAD)


def overlap_ratio(sentence: str, source: str) -> float:
    src   = set(re.sub(r'[^\w]', ' ', source.lower()).split())
    words = re.sub(r'[^\w]', ' ', sentence.lower()).split()
    if not words: return 0.0
    return sum(1 for w in words if w in src) / len(words)


def model_generate(clause: str) -> str:
    tokens = tokenizer(
        PREFIX + clause, return_tensors="pt",
        max_length=MAX_INPUT_LENGTH, truncation=True
    ).to(device)
    with torch.no_grad():
        ids = model.generate(tokens["input_ids"],
            attention_mask=tokens["attention_mask"], **GEN)
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def simplify(clause: str) -> str:
    """
    Priority order:
    1. Try model → if good output → return it
    2. If model output is bad → try rule match
    3. If no rule → return best model sentence anyway
    """
    raw = model_generate(clause)

    # Check if model output is usable
    if not is_bad_output(raw):
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw)
                     if len(s.strip()) > 5]
        # Keep sentences that are not near-verbatim copies (>75% overlap)
        clean = [s for s in sentences if overlap_ratio(s, clause) < 0.75]
        if clean:
            out = clean[0]
            return out if out.endswith(('.','!','?')) else out + '.'

    # Model output was bad — use rule-based fallback
    fallback = rule_match(clause)
    if fallback:
        return fallback

    # Last resort — return first model sentence even if overlap is high
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw)
                 if len(s.strip()) > 5]
    if sentences:
        return sentences[0] if sentences[0].endswith('.') else sentences[0] + '.'

    # Absolute last resort — pattern match
    return rule_match(clause) or "This clause affects your rights. Read it carefully."


def accept_input(text: str) -> bool:
    """
    Accept input if:
    - Any single legal keyword present, OR
    - Contains a verb like terminate/waive/govern, OR
    - Has 6+ words (long enough to be a clause)
    Note: checks AFTER prefix stripping
    """
    KEYWORDS = [
        "agreement","service","terms","policy","privacy","data","user",
        "account","liability","rights","company","shall","may","consent",
        "jurisdiction","arbitration","terminat","collect","personal",
        "information","cookies","third","party","license","warranty",
        "damages","indemnif","govern","law","dispute","waive","modify",
        "suspend","restrict","disclose","retain","binding","clause",
        "contract","obligation","intellectual","property","copyright",
        "refund","cancel","licens","age","as-is","proxim","force",
    ]
    tl = text.lower()
    if any(kw in tl for kw in KEYWORDS):
        return True
    if len(text.split()) >= 6:
        return True
    return False


# ── DEMO CLAUSES ─────────────────────────────────
DEMO_CLAUSES = [
    ("Arbitration clause",
     "By using this service you agree to resolve all disputes through "
     "binding arbitration and waive your right to participate in any "
     "class action lawsuit."),
    ("Data collection",
     "We reserve the right to collect store and share your personal data "
     "including browsing history location data and purchase records with "
     "third-party advertising partners for targeted marketing purposes."),
    ("Account termination",
     "The company reserves the right to terminate suspend or restrict your "
     "account access at any time without prior notice and without any "
     "liability or obligation to you whatsoever."),
    ("Terms change",
     "We may update or modify these terms and conditions at any time at "
     "our sole discretion. Your continued use of this service after such "
     "changes constitutes your acceptance of the new terms."),
    ("Liability limitation",
     "In no event shall the company its directors employees or agents be "
     "liable for any direct indirect consequential or punitive damages "
     "arising from your use of this service even if advised of the "
     "possibility of such damages."),
    ("Jurisdiction",
     "This agreement shall be governed by and construed in accordance with "
     "the laws of the State of Delaware. You consent to the exclusive "
     "jurisdiction of courts located in Wilmington Delaware for any disputes."),
    ("Data retention",
     "We may retain your personal data for as long as necessary to fulfil "
     "the purposes outlined in this policy unless a longer retention period "
     "is required or permitted by law."),
    ("Intellectual property",
     "All content trademarks service marks trade names logos and icons are "
     "proprietary to the company. Nothing in this agreement shall be "
     "construed as granting any license or right to use any trademark "
     "without prior written consent."),
    ("Warranty disclaimer",
     "The service is provided on an as-is and as-available basis without "
     "any warranties of any kind either express or implied including but "
     "not limited to implied warranties of merchantability or fitness for "
     "a particular purpose."),
    ("Indemnification",
     "You agree to defend indemnify and hold harmless the company and its "
     "officers directors employees and agents from any claims damages "
     "obligations losses liabilities costs or debt arising from your use "
     "of the service or violation of these terms."),
]


def run_demo():
    print("\n  Preset demo clauses:\n")
    print("─" * 60)
    for label, text in DEMO_CLAUSES:
        print(f"\n  [{label}]")
        print(f"  INPUT  : {text[:90]}...")
        print(f"  OUTPUT : {simplify(text)}")
        print("─" * 60)


def run_interactive():
    print("\n  Type any legal clause and press Enter.")
    print("  You can also type the clause with or without a prefix like")
    print("  'simplify legal clause:' — both work the same way.")
    print("  Commands: demo = rerun presets  |  quit = exit\n")

    while True:
        print("─" * 60)
        try:
            raw_input = input("  YOUR CLAUSE: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye!")
            break

        if not raw_input:
            continue
        if raw_input.lower() == "quit":
            print("\n  Goodbye!")
            break
        if raw_input.lower() == "demo":
            run_demo()
            continue

        # Strip any prefix the user typed
        clause = strip_prefix(raw_input)

        if not accept_input(clause):
            print("\n  Please enter a legal clause — for example a sentence")
            print("  from a Terms of Service or Privacy Policy.\n")
            continue

        print("  Simplifying...", end="", flush=True)
        result = simplify(clause)
        print(f"\r  PLAIN ENGLISH : {result}\n")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        run_demo()
    else:
        run_demo()
        run_interactive()