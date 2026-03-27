from huggingface_hub import login
login("INSERT KEY HERE")

import os
import gc
import json
import time
import pandas as pd
import torch
from pathlib import Path
from sacrebleu import corpus_bleu
from comet import download_model, load_from_checkpoint
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# Disable problematic progress bars
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# CONFIG
BASE_MODEL_NAME    = "CohereForAI/aya-expanse-8b"
ADAPTER_PATH_EN2FR = "model_files/aya-expanse-En2Fr-checkpoint-1000"
ADAPTER_PATH_FR2EN = "model_files/aya-expanse-Fr2En-checkpoint-1000"
DATA_FILE          = "../Data/test_v3_sub1000_1.csv"
PROMPTS_FILE       = "prompts.json"
OUTPUT_DIR         = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Detect device
if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.mem_get_info()[1] / 1024**3:.2f} GB total")
else:
    DEVICE = "cpu"
    print("Warning: CUDA not available, using CPU")

print(f"Using device: {DEVICE}")

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)


# ------------------------------------------------------------------
# Load prompts from file
# ------------------------------------------------------------------
def load_prompts(prompts_file: str):
    with open(prompts_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"\nLoaded prompts from {prompts_file}")
    print(f"  EN2FR prompts: {len(data['EN2FR'])}")
    print(f"  FR2EN prompts: {len(data['FR2EN'])}")
    return data["EN2FR"], data["FR2EN"]


# ------------------------------------------------------------------
# Check which prompts already have output CSVs
# ------------------------------------------------------------------
def get_pending_prompts(prompts: dict, direction: str, output_dir: Path):
    """
    Returns only the prompts that don't already have a completed CSV.
    A CSV is considered complete if it exists and has more than 0 rows of data.
    """
    pending = {}
    skipped = []

    for prompt_name, prompt_template in prompts.items():
        csv_path = output_dir / f"{direction}_{prompt_name}.csv"
        if csv_path.exists():
            try:
                existing = pd.read_csv(csv_path)
                if len(existing) > 0:
                    skipped.append(prompt_name)
                    continue
            except Exception:
                pass  # Corrupted/empty file — re-run it
        pending[prompt_name] = prompt_template

    if skipped:
        print(f"  Skipping {len(skipped)} already completed prompts:")
        for name in skipped:
            print(f"    ✓ {name}")
    if pending:
        print(f"  Running {len(pending)} pending prompts:")
        for name in pending:
            print(f"    → {name}")
    else:
        print(f"  All prompts already completed for {direction}!")

    return pending


# ------------------------------------------------------------------
# Helper: free GPU memory
# ------------------------------------------------------------------
def free_gpu_memory(*args):
    for obj in args:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"  GPU memory free after cleanup: {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")


# ------------------------------------------------------------------
# Helper: load tokenizer + base model + adapter
# ------------------------------------------------------------------
def load_model_with_adapter(adapter_path: str):
    """Load base model with 4-bit quantization and attach a LoRA adapter."""

    adapter_path = str(Path(adapter_path).resolve())
    print(f"  Resolved adapter path: {adapter_path}")

    print(f"  Loading tokenizer from base model...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        trust_remote_code=True,
    )

    # Override chat template with the one saved during fine-tuning
    jinja_path = Path(adapter_path) / "chat_template.jinja"
    if jinja_path.exists():
        with open(jinja_path, "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()
        print(f"  Chat template loaded from checkpoint.")
        print(f"  Preview: {tokenizer.chat_template[:80]}...")
    else:
        print("  Warning: no chat_template.jinja found, using base model template")

    # Sanity-check the prompt format
    test_msg = [{"role": "user", "content": "Hello"}]
    print("  === Prompt format preview ===")
    print(tokenizer.apply_chat_template(
        test_msg, tokenize=False, add_generation_prompt=True))
    print("  =============================")

    print(f"  Loading base model (4-bit quantized)...")
    print(f"  GPU free before load: {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    print(f"  GPU free after load:  {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")
    print("  Base model loaded.")

    print(f"  Attaching LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
    )
    model.eval()
    print("  Adapter loaded and model set to eval mode.")

    return model, tokenizer


# ------------------------------------------------------------------
# Translation helper
# ------------------------------------------------------------------
def query_llm(model, tokenizer, prompt: str, max_new_tokens: int = 256):
    messages = [{"role": "user", "content": prompt}]

    if hasattr(tokenizer, "apply_chat_template"):
        formatted_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted_prompt = f"User: {prompt}\nAssistant:"

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy decoding
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - t0

    n_new_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
    tokens_per_sec = n_new_tokens / elapsed if elapsed > 0 else 0.0

    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    return generated_text, tokens_per_sec


# ------------------------------------------------------------------
# Run all pending prompts for one direction
# ------------------------------------------------------------------
def run_pending_prompts(model, tokenizer, pairs, pending_prompts,
                        direction, src_label, ref_label, output_dir,
                        log_every: int = 10):
    """
    Runs only pending prompts, saves each to CSV immediately after completion.
    Logs timing every `log_every` samples.
    Returns dict: { prompt_name -> [(src, ref, translation), ...] }
    """
    results = {}
    total_prompts = len(pending_prompts)

    for p_idx, (prompt_name, prompt_template) in enumerate(pending_prompts.items(), start=1):
        print(f"\n  [{p_idx}/{total_prompts}] Running: {prompt_name}")

        translations        = []
        prompt_start        = time.perf_counter()
        batch_start         = time.perf_counter()
        cumulative_tps_list = []

        for i, (src, ref) in enumerate(pairs, start=1):
            try:
                filled_prompt = prompt_template.format(text=src)
                translation, tps = query_llm(model, tokenizer, filled_prompt)
                translations.append((src, ref, translation))
                cumulative_tps_list.append(tps)
            except Exception as e:
                print(f"    Error on sample {i}: {e}")
                translations.append((src, ref, "[ERROR]"))
                cumulative_tps_list.append(0.0)

            # Log every `log_every` samples and at the very last sample
            if i % log_every == 0 or i == len(pairs):
                now             = time.perf_counter()
                batch_elapsed   = now - batch_start
                prompt_elapsed  = now - prompt_start

                batch_tps_list  = cumulative_tps_list[-log_every:]
                avg_tps_batch   = sum(batch_tps_list) / len(batch_tps_list)
                avg_tps_overall = sum(cumulative_tps_list) / len(cumulative_tps_list)

                samples_done      = i
                samples_remaining = len(pairs) - samples_done
                secs_per_sample   = prompt_elapsed / samples_done
                eta_sec           = secs_per_sample * samples_remaining

                print(
                    f"    [{i:>4}/{len(pairs)}]  "
                    f"batch: {batch_elapsed:5.1f}s  "
                    f"elapsed: {prompt_elapsed:6.1f}s  "
                    f"tps (batch): {avg_tps_batch:5.1f}  "
                    f"tps (overall): {avg_tps_overall:5.1f}  "
                    f"ETA: {int(eta_sec//60)}m {int(eta_sec%60):02d}s"
                )

                # Reset batch timer
                batch_start = time.perf_counter()

        # Summary line for this prompt
        prompt_total = time.perf_counter() - prompt_start
        mins, secs   = divmod(prompt_total, 60)
        avg_tps      = sum(cumulative_tps_list) / len(cumulative_tps_list)
        print(
            f"    ✓ Done in {int(mins)}m {secs:.1f}s  "
            f"| avg tps: {avg_tps:.1f}  "
            f"| {len(pairs) / prompt_total:.2f} sentences/sec"
        )

        # Save immediately so progress is never lost
        csv_path = output_dir / f"{direction}_{prompt_name}.csv"
        df_out   = pd.DataFrame(
            translations,
            columns=[src_label, ref_label, f"LLM_{ref_label[-2:]}"]
        )
        df_out.to_csv(csv_path, index=False)
        print(f"    Saved → {csv_path.name}")

        results[prompt_name] = translations

    return results


# ------------------------------------------------------------------
# Load existing results from CSV (for prompts that were skipped)
# ------------------------------------------------------------------
def load_existing_results(prompts: dict, direction: str,
                          src_label: str, ref_label: str,
                          output_dir: Path):
    """Load already-completed CSVs back into memory for metrics calculation."""
    results = {}
    llm_col = f"LLM_{ref_label[-2:]}"

    for prompt_name in prompts:
        csv_path = output_dir / f"{direction}_{prompt_name}.csv"
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                results[prompt_name] = list(zip(
                    df[src_label].astype(str),
                    df[ref_label].astype(str),
                    df[llm_col].astype(str)
                ))
            except Exception as e:
                print(f"  Warning: could not load {csv_path.name}: {e}")

    return results


# ------------------------------------------------------------------
# Compute BLEU for a single prompt's translations
# ------------------------------------------------------------------
def compute_bleu(translations):
    refs = [ref for _, ref, _   in translations]
    hyps = [hyp for _, _,   hyp in translations]
    return corpus_bleu(hyps, [refs]).score


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
print("\nLoading dataset...")
df = pd.read_csv(DATA_FILE, encoding="utf-8")
print(f"Available columns: {df.columns.tolist()}")

if "English" in df.columns and "French" in df.columns:
    eng_col, fr_col = "English", "French"
elif "en" in df.columns and "fr" in df.columns:
    eng_col, fr_col = "en", "fr"
elif "references_en" in df.columns and "references_fr" in df.columns:
    eng_col, fr_col = "references_en", "references_fr"
elif "source" in df.columns and "target" in df.columns:
    eng_col, fr_col = "source", "target"
else:
    eng_col, fr_col = df.columns[1], df.columns[2]
    print(f"Fallback: using columns '{eng_col}' and '{fr_col}'")

print(f"Using columns: '{eng_col}' (English), '{fr_col}' (French)")

pairs = [
    (str(row[eng_col]).strip(), str(row[fr_col]).strip())
    for _, row in df.iterrows()
]
print(f"Data loaded: {len(pairs)} sentence pairs")

# EN2FR: source=english, ref=french
en2fr_pairs = [(eng, fr) for eng, fr in pairs]
# FR2EN: source=french, ref=english
fr2en_pairs = [(fr, eng) for eng, fr in pairs]


# ------------------------------------------------------------------
# Load prompts
# ------------------------------------------------------------------
en2fr_prompts, fr2en_prompts = load_prompts(PROMPTS_FILE)


# ------------------------------------------------------------------
# EN → FR
# ------------------------------------------------------------------
print("\n" + "="*60)
print("EN→FR: Checking which prompts need to be run...")
print("="*60)
en2fr_pending = get_pending_prompts(en2fr_prompts, "en2fr", OUTPUT_DIR)

if en2fr_pending:
    print("\nLoading EN→FR model...")
    model_en2fr, tokenizer_en2fr = load_model_with_adapter(ADAPTER_PATH_EN2FR)

    en2fr_new_results = run_pending_prompts(
        model_en2fr, tokenizer_en2fr,
        en2fr_pairs, en2fr_pending,
        direction="en2fr",
        src_label="English",
        ref_label="Reference_FR",
        output_dir=OUTPUT_DIR,
        log_every=10,
    )

    print("\nFreeing EN→FR model from GPU...")
    free_gpu_memory(model_en2fr, tokenizer_en2fr)
else:
    print("No EN→FR model load needed — all prompts already done.")


# ------------------------------------------------------------------
# FR → EN
# ------------------------------------------------------------------
print("\n" + "="*60)
print("FR→EN: Checking which prompts need to be run...")
print("="*60)
fr2en_pending = get_pending_prompts(fr2en_prompts, "fr2en", OUTPUT_DIR)

if fr2en_pending:
    print("\nLoading FR→EN model...")
    model_fr2en, tokenizer_fr2en = load_model_with_adapter(ADAPTER_PATH_FR2EN)

    fr2en_new_results = run_pending_prompts(
        model_fr2en, tokenizer_fr2en,
        fr2en_pairs, fr2en_pending,
        direction="fr2en",
        src_label="French",
        ref_label="Reference_EN",
        output_dir=OUTPUT_DIR,
        log_every=10,
    )

    print("\nFreeing FR→EN model from GPU...")
    free_gpu_memory(model_fr2en, tokenizer_fr2en)
else:
    print("No FR→EN model load needed — all prompts already done.")


# ------------------------------------------------------------------
# Load ALL results (new + existing) for metrics
# ------------------------------------------------------------------
print("\n" + "="*60)
print("Loading all results for metrics calculation...")
print("="*60)

en2fr_all_results = load_existing_results(
    en2fr_prompts, "en2fr", "English", "Reference_FR", OUTPUT_DIR
)
fr2en_all_results = load_existing_results(
    fr2en_prompts, "fr2en", "French", "Reference_EN", OUTPUT_DIR
)

print(f"  EN2FR results loaded: {len(en2fr_all_results)} prompts")
print(f"  FR2EN results loaded: {len(fr2en_all_results)} prompts")


# ------------------------------------------------------------------
# BLEU for all prompts
# ------------------------------------------------------------------
print("\n" + "="*60)
print("Running BLEU evaluation...")
print("="*60)

bleu_scores = {}

print("\nEN→FR BLEU scores:")
for prompt_name, translations in en2fr_all_results.items():
    score = compute_bleu(translations)
    bleu_scores[f"en2fr_{prompt_name}"] = score
    print(f"  {prompt_name:35s}: {score:.2f}")

print("\nFR→EN BLEU scores:")
for prompt_name, translations in fr2en_all_results.items():
    score = compute_bleu(translations)
    bleu_scores[f"fr2en_{prompt_name}"] = score
    print(f"  {prompt_name:35s}: {score:.2f}")


# ------------------------------------------------------------------
# COMET for all prompts
# ------------------------------------------------------------------
print("\n" + "="*60)
print("Downloading/loading COMET model...")
print("="*60)
comet_model_path = download_model("Unbabel/wmt22-comet-da")
comet_model = load_from_checkpoint(comet_model_path).to(DEVICE)
print("COMET model loaded.")

comet_scores = {}

print("\nEN→FR COMET scores:")
for prompt_name, translations in en2fr_all_results.items():
    comet_data = [
        {"src": src, "mt": hyp, "ref": ref}
        for src, ref, hyp in translations
    ]
    result = comet_model.predict(
        comet_data,
        batch_size=8,
        gpus=1 if DEVICE == "cuda" else 0,
        num_workers=1,
    )
    comet_scores[f"en2fr_{prompt_name}"] = result.system_score
    print(f"  {prompt_name:35s}: {result.system_score:.4f}")

print("\nFR→EN COMET scores:")
for prompt_name, translations in fr2en_all_results.items():
    comet_data = [
        {"src": src, "mt": hyp, "ref": ref}
        for src, ref, hyp in translations
    ]
    result = comet_model.predict(
        comet_data,
        batch_size=8,
        gpus=1 if DEVICE == "cuda" else 0,
        num_workers=1,
    )
    comet_scores[f"fr2en_{prompt_name}"] = result.system_score
    print(f"  {prompt_name:35s}: {result.system_score:.4f}")


# ------------------------------------------------------------------
# Save summary metrics
# ------------------------------------------------------------------
print("\n" + "="*60)
print("Saving metrics summary...")
print("="*60)

rows = []
for key in bleu_scores:
    direction, prompt_name = key.split("_", 1)
    rows.append({
        "direction": direction,
        "prompt":    prompt_name,
        "BLEU":      round(bleu_scores[key], 2),
        "COMET":     round(comet_scores.get(key, 0.0), 4),
    })

df_metrics = pd.DataFrame(rows).sort_values(
    ["direction", "BLEU"], ascending=[True, False]
)
df_metrics.to_csv(OUTPUT_DIR / "metrics_all_prompts.csv", index=False)
print(df_metrics.to_string(index=False))

with open(OUTPUT_DIR / "metrics_all_prompts.txt", "w") as f:
    f.write("=" * 60 + "\n")
    f.write("EN→FR Results (sorted by BLEU)\n")
    f.write("=" * 60 + "\n")
    for _, row in df_metrics[df_metrics["direction"] == "en2fr"].iterrows():
        f.write(
            f"  {row['prompt']:35s}  "
            f"BLEU: {row['BLEU']:6.2f}  "
            f"COMET: {row['COMET']:.4f}\n"
        )
    f.write("\n" + "=" * 60 + "\n")
    f.write("FR→EN Results (sorted by BLEU)\n")
    f.write("=" * 60 + "\n")
    for _, row in df_metrics[df_metrics["direction"] == "fr2en"].iterrows():
        f.write(
            f"  {row['prompt']:35s}  "
            f"BLEU: {row['BLEU']:6.2f}  "
            f"COMET: {row['COMET']:.4f}\n"
        )

print("\nAll done.")
print(f"  Per-prompt CSVs : outputs/en2fr_<prompt>.csv / fr2en_<prompt>.csv")
print(f"  Metrics CSV     : outputs/metrics_all_prompts.csv")
print(f"  Metrics TXT     : outputs/metrics_all_prompts.txt")
