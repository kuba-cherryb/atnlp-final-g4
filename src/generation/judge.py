from src.utils import read_jsonl, load_run
from src.generation.prompts import judge_prompt,parse_verdict
import json, os, argparse, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

GENERATORS = { "llama31-8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",}
JUDGE_MODEL = {"phi4": "microsoft/phi-4"}

def main():
    #1: Read options typed on command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", required=True, choices=JUDGE_MODEL)
    parser.add_argument("--model", required=True, choices=GENERATORS)
    parser.add_argument("--condition",required=True)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--split", default="val500")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    
    args = parser.parse_args()

    condition = args.condition if args.k is None else f"{args.condition}-k{args.k}"
    
    
    #2: load questions and generator's answers
    questions = {q["question_id"]: q
                 for q in read_jsonl(f"data/processed/{args.split}_questions.jsonl")}
    
    generated = read_jsonl(f"runs/generation/{args.model}__{condition}__{args.split}.jsonl")
    
    if args.limit:
        generated = generated[: args.limit]
        
    
    #3: Output file + resuming
    os.makedirs("runs/judge", exist_ok=True)
    output_path = f"runs/judge/{args.judge}__{args.model}__{condition}__{args.split}.jsonl"
    done=set()
    
    if os.path.exists(output_path):
        done = {r["question_id"] for r in read_jsonl(output_path)}
    td = [r for r in generated if r["question_id"] not in done]
    print(f"{len(done)} already finished, {len(td)} still needs to be done -> {output_path}")
    
    
    #4: Load judge model
    model_id = JUDGE_MODEL[args.judge]
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    judge_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,bnb_4bit_quant_type="nf4"),
        device_map="auto"
    )
    judge_model.eval()
    
    
    #5: judge everything batch by batch
    unparsed = 0
    with open(output_path, "a", encoding="utf-8") as out:
        for start in range(0, len(td), args.batch_size):
            batch = td[start: start + args.batch_size]
            
            texts = []
            for r in batch:
                q = questions[r["question_id"]]
                gold_ans = list(dict.fromkeys([q["answer"]] + q["aliases"]))
                prompt = judge_prompt(q["question"], gold_ans, r["answer"])
                messages = [{"role": "user", "content": prompt}]
                texts.append(tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True))
                
            inputs = tokenizer(texts, return_tensors="pt", padding = True,add_special_tokens = False).to(judge_model.device)
            
            with torch.no_grad():
                output = judge_model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            
            new_tokens = output[:, inputs["input_ids"].shape[1]:]
            raws = tokenizer.batch_decode(new_tokens, skip_special_tokens = True)
            
            for r, raw in zip(batch, raws):
                verdict = parse_verdict(raw)
                if verdict is None:
                    unparsed += 1
                out.write(json.dumps({
                    "question_id": r["question_id"],
                    "verdict": verdict,
                    "raw": raw.strip(),
                }) + "\n")
                
            out.flush()
            print(f"{start + len(batch)}/{len(td)}")
        
        print("Unparseable verdicts in this run: ", unparsed)                 

if __name__ == "__main__":
    main()
                
                            