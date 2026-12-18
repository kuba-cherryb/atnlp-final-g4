from src.utils import read_jsonl, load_run
from src.generation.prompts import prompt_template, clean_answer
import json, os, argparse, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

JUDGED_MODELS = { "llama31-8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",}
JUDGE_MODEL = {"phi4": "microsoft/phi-4"}

def main():
    #1: Read options typed on command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", required=True, choices=JUDGE_MODEL)
    parser.add_argument("--model", required=True, choices=JUDGED_MODELS)
    parser.add_argument("--condition",required=True)
    parser.add_argument("--split", default="val500")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    
    args = parser.parse_args()
    condition = args.condition if args.k is None else f"{args.condition}-k{args.k}"
    split = ""
    judge = JUDGE_MODEL
    
    #2: load questions and passages and rankings if needed
    answers = read_jsonl(f"runs/generation/{model}__{condition}__{split}.jsonl")
    if args.limit:
        questions = questions[ : args.limit]
        
    
    passages, ranked = {}, {}
    if run_name:    
        passages = {(p["question_id"], p["passage_id"]): p
                    for p in read_jsonl(f"data/processed/{args.split}_passages.jsonl")}
        ranked = load_run(f"runs/retrieval/{run_name}__{args.split}.jsonl")
    
    
    #3: Output file + resuming
    os.makedirs("runs/generation", exist_ok=True)
    output_path = f"runs/generation/{judge}__{model}__{condition}__{split}.jsonl"

    if os.path.exists(output_path):
        done = {r["question_id"] for r in read_jsonl(output_path)}
    td = [q for q in questions if q["question_id"] not in done]
    print(f"{len(done)} already finished, {len(td)} still needs to be done -> {output_path}")
    
    
    #4: Load model
    model_id = JUDGED_MODELS[args.model]
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,bnb_4bit_quant_type="nf4"),
        device_map="auto"
    )
    model.eval()
    
    
    #5: Generate answers
    with open(output_path, "a", encoding="utf-8") as out:
        for start in range(0, len(td), args.batch_size):
            batch = td[start: start + args.batch_size]
            
            texts, kept = [], []
            
            for q in batch:
                ctx = []
                
                if run_name:
                    for pid in ranked.get(q["question_id"], [])[:k]:
                        ctx.append(passages[(q["question_id"],pid)])
                    if not ctx:
                        continue
                    
                prompt = judge_prompt_template(q["question"], ctx)
                messages = [{"role": "user", "content": prompt}]
                texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                kept.append(q)
                
            if not kept:
                continue
                
            inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            
            t0= time.time()
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=/, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            latency = (time.time() - t0) / len(kept)
            
            new_tokens = output[:, inputs["input_ids"].shape[1]:]
            answers = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()
            
            for q, ans, n_tok, in zip(kept, answers, prompt_lens):
                out.write(json.dumps({
                    "question_id": q["question_id"],
                    "model": args.model,
                    "condition": args.condition,
                    "k": k,
                    "answer": verdict_parser(ans),
                    "prompt_tokens": n_tok,
                    "latency_s": round(latency, 3)
                }) + "\n")
                
            out.flush()
            print(f"{start + len(batch)}/{len(td)}")

if __name__ == "__main__":
    main()
                
                            