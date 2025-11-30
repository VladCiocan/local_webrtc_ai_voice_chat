import asyncio
from threading import Thread
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
import torch
from huggingface_hub import login

login(token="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")

model_id = "Qwen/Qwen2.5-3B-Instruct"
_tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
_model.eval()

def _prompt(x):
    msgs = [
        {"role": "system", "content": "Ești un asistent vocal concis și în limba română."},
        {"role": "user", "content": x}
    ]
    return _tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

async def stream_response(x):
    p = _prompt(x)
    inputs = _tokenizer(p, return_tensors="pt").to(_model.device)
    streamer = TextIteratorStreamer(_tokenizer, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=_tokenizer.eos_token_id
    )
    t = Thread(target=_model.generate, kwargs=kwargs, daemon=True)
    t.start()
    buffer = ""
    ends = [". ", "? ", "! ", ".\n", "?\n", "!\n", "... ", '." ', '?" ', '!" ']
    for txt in streamer:
        if not txt:
            continue
        buffer += txt
        for e in ends:
            if e in buffer:
                cut = buffer.split(e)[0] + e.strip()
                buffer = buffer[len(cut):]
                yield cut.strip()
    if buffer.strip():
        yield buffer.strip()
    t.join()
