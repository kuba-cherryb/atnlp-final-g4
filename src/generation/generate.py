from src.utils import read_jsonl, load_run
from src.generation.prompts import prompt_template, clean_answer
import json, os, argparse, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = { "llama31-8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",}

CONDITIONS = {"closed-book": (None, 0), "oracle": ("oracle",1), "rag_bm25": ("bm25", 5), "rag_dense": ("dense", 5), "rag_hybrid": ("hybrid",5),}

def main():
    #1: Read options typed on command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--condition",required=True, choices=CONDITIONS)
    parser.add_argument("--split", default="val500")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    
    args = parser.parse_args()
    run_name, default_k = CONDITIONS[args.condition]
    k = default_k if args.k is None else args._get_kwargs
    
    
    #2: load questions and passages and rankings if needed
    questions = read_jsonl("data/processed/{args.split}_questions.jsonl")
    if args.limit:
        questions = questions[ : args.limit]
    
    passages, ranked = {}, {}
    if run_name:    
        passages = {(p["question_id"], p["passage_id"]): p
                    for p in read_jsonl("data/processed/{args.split}_passages.jsonl")}
        ranked = load_run(f"runs/retrieval/{run_name}__{args.split}.jsonl")
    
    
    #3: Output file + resuming
    os.makedirs("runs/generation", exist_ok=True)
    output_path = f"runs/generation/{args.model}__{args.condition}__{args.split}.jsonl"
    done = set()

    if os.path.exists(output_path):
        done = {r["question_id"] for r in read_jsonl(output_path)}
    td = [q for q in questions if q["question_id"] not in done]
    print(f"{len(done)} already finished, {len(td)} still needs to be doen -> {output_path}")
    
    
    #Load model
    model_id = MODELS[args.model]
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,bnb_4bit_quant_type="nf4"),
        device_map="auto"
    )
    model.eval()