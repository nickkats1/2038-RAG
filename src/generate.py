from functools import lru_cache
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
MAX_PROMPT_TOKENS = 4096

SYSTEM_PROMPT = (
    "You will be asked questions by a user about the novel: 2038. "
    "You will answer the user's question given the provided context "
    "the best that you can. If you do not know the answer, "
    "simply state: `I do not know`. Do not make anything up. "
    "Answer in under a sentence. If the answer is a single word, "
    "only respond with the single word."
)


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def generate(
    query: str,
    context_chunks: list[str],
    *,
    max_new_tokens: int = 128,
) -> str:
    clean_chunks = [c.strip() for c in context_chunks if c and c.strip()]
    if not query.strip() or not clean_chunks:
        return "I do not know"

    model_name = os.getenv("HF_GENERATE_MODEL", DEFAULT_MODEL)
    tokenizer, model = _load_model(model_name)

    context = "\n".join(f"- {chunk}" for chunk in clean_chunks)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n\n{context}\n\nQuestion:\n{query}\n\nAnswer.",
        },
    ]

    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
    prompt_len = inputs["input_ids"].shape[1]
    if prompt_len > MAX_PROMPT_TOKENS:
        raise ValueError(
            f"Prompt is {prompt_len} tokens (limit {MAX_PROMPT_TOKENS}). "
            "Pass only the retrieved chunks, not the whole document."
        )

    inputs = inputs.to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            temperature=0.1,
        )

    generated_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()