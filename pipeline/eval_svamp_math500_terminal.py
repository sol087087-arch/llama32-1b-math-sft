#!/usr/bin/env python3
"""SVAMP/MATH500 eval with terminal-answer truncation and optional boxed prompt."""
import argparse, json, os, re
from datetime import datetime
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_base_cache import cache_key, cache_paths, file_sha256, load_jsonl_count, restore_cached_output, save_cached_output

BOXED_RE=re.compile(r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}')

def extract_boxed(text):
    m=BOXED_RE.findall(text or '')
    return m[-1].strip() if m else ''

def truncate_terminal(text):
    text=str(text or '').strip()
    if not text: return ''
    patterns=[
        r'(.*?\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})',
        r'(.*?####\s*[-+]?\d[\d,]*(?:\.\d+)?)',
        r'(.*?(?:^|\n)\s*(?:Answer|Therefore)\s*:[^\n]+)',
    ]
    for pat in patterns:
        m=re.search(pat,text,flags=re.I|re.S)
        if m: return m.group(1).strip()
    return re.split(r'\n\s*(?:Question|Problem|Step\s*1)\s*:', text, maxsplit=1)[0].strip()

def normalize_expr(text):
    text=str(text or '').strip()
    text=text.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'))
    text=text.replace('\\(','').replace('\\)','').replace('$','').replace(',','')
    text=text.replace('\\!','').replace('\\%','%').replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    text=text.replace('\\left','').replace('\\right','').replace('\\pi','pi')
    text=re.sub(r'\\text\{([^{}]*)\}',r'\1',text)
    text=re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}',r'(\1)/(\2)',text)
    text=re.sub(r'\\sqrt\{([^{}]+)\}',r'sqrt(\1)',text)
    text=re.sub(r'\\boxed\{([^{}]*)\}',r'\1',text)
    text=re.sub(r'\b(?:dollars?|packs?|bottles?|apples?|peaches?|fishes?|fish|cookies?|marbles?|crayons?|pencils?|kids?|people|feet|inches|degrees?)\b','',text,flags=re.I)
    text=re.sub(r'\\[a-zA-Z]+','',text)
    return re.sub(r'\s+','',text.lower()).rstrip('.')

def numbers(text):
    return [x.replace(',','') for x in re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?',str(text))]

def extract_numeric(text):
    text=truncate_terminal(text)
    boxed=extract_boxed(text)
    if boxed: return boxed
    hashes=re.findall(r'####\s*([-+]?\d[\d,]*(?:\.\d+)?)',text)
    if hashes: return hashes[-1].replace(',','')
    ans=re.findall(r'(?im)^\s*(?:Answer|Therefore)\s*:\s*([^\n]+)',text)
    if ans:
        ns=numbers(ans[-1])
        if ns: return ns[0]
        return ans[-1].strip()
    ns=numbers(text)
    return ns[-1] if ns else ''

def answers_match(benchmark,gold,pred_text):
    pred=extract_numeric(pred_text) if benchmark=='svamp' else (extract_boxed(truncate_terminal(pred_text)) or extract_numeric(pred_text))
    g=normalize_expr(gold); p=normalize_expr(pred)
    ok=bool(g and p and (g==p or p.endswith(g)))
    return ok,p,truncate_terminal(pred_text)

def load_items(name,limit):
    if name=='svamp':
        ds=load_dataset('ChilleD/SVAMP')
        items=[{'question':f"{r['Body']} {r['Question']}",'answer':str(r['Answer']),'meta':{'type':r.get('Type',''),'id':r.get('ID','')}} for r in ds['test']]
    else:
        ds=load_dataset('HuggingFaceH4/MATH-500')
        items=[{'question':r['problem'],'answer':r['answer'],'meta':{'subject':r.get('subject',''),'level':r.get('level','')}} for r in ds['test']]
    return items[:limit] if limit else items

def build_prompt(benchmark,question,mode):
    if benchmark=='svamp':
        if mode=='boxed':
            return 'Solve the math word problem. Use only relevant numbers. Give 1-3 short steps. Stop immediately after the final line. Final line exactly: Answer: \\boxed{number}.\n\nQuestion: '+question+'\nSolution:'
        return 'Solve the math word problem. Show concise reasoning and give the final numeric answer. Stop after the final answer.\n\nQuestion: '+question+'\nAnswer:'
    return 'Solve the following MATH problem. Show concise reasoning and put the final answer in \\boxed{}.\n\nProblem: '+question+'\nSolution:'

def load_model(base_model,adapter):
    tok=AutoTokenizer.from_pretrained(base_model,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token or tok.convert_ids_to_tokens(128004)
    model=AutoModelForCausalLM.from_pretrained(base_model,torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,device_map='auto',local_files_only=True)
    if adapter: model=PeftModel.from_pretrained(model,adapter,local_files_only=True)
    model.eval(); return model,tok

@torch.inference_mode()
def generate_one(model,tok,prompt,max_new_tokens):
    inp=tok(prompt,return_tensors='pt').to(model.device)
    out=model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    return tok.decode(out[0,inp['input_ids'].shape[1]:],skip_special_tokens=True).strip()

def run_model(name,benchmark,base_model,adapter,items,out_path,max_new_tokens,mode):
    model,tok=load_model(base_model,adapter); correct=0
    out_path.parent.mkdir(parents=True,exist_ok=True)
    with out_path.open('w',encoding='utf-8') as f:
        for i,item in enumerate(items,1):
            completion=generate_one(model,tok,build_prompt(benchmark,item['question'],mode),max_new_tokens)
            ok,pred,scored=answers_match(benchmark,item['answer'],completion)
            correct+=int(ok)
            f.write(json.dumps({'index':i,'model':name,'benchmark':benchmark,'prompt_mode':mode,'question':item['question'],'gold':item['answer'],'pred':pred,'correct':ok,'completion':completion,'scored_completion':scored,'meta':item['meta']},ensure_ascii=False)+'\n')
            print(f'{benchmark}:{mode}:{name} {i}/{len(items)} correct={correct} acc={correct/i:.3f}',flush=True)
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return correct

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--benchmark',choices=['svamp','math500'],required=True)
    ap.add_argument('--prompt-mode',choices=['old','boxed'],default='old')
    ap.add_argument('--base-model',default=r'C:\models\Llama-3.2-1B')
    ap.add_argument('--adapter',required=True)
    ap.add_argument('--output-dir',default=r'C:\lora_training\math_professor_sft\eval_results')
    ap.add_argument('--limit',type=int,default=100)
    ap.add_argument('--max-new-tokens',type=int,default=192)
    ap.add_argument('--base-cache-dir',default=None)
    ap.add_argument('--refresh-base-cache',action='store_true')
    args=ap.parse_args()
    items=load_items(args.benchmark,args.limit); stamp=datetime.now().strftime('%Y%m%d_%H%M%S'); out=Path(args.output_dir)
    base_out=out/f'{args.benchmark}_{args.prompt_mode}_terminal_base_{stamp}.jsonl'; sft_out=out/f'{args.benchmark}_{args.prompt_mode}_terminal_sft_{stamp}.jsonl'; summ=out/f'{args.benchmark}_{args.prompt_mode}_terminal_base_vs_sft_{stamp}.json'
    base_cache_payload={
        'family':'terminal_math_base',
        'benchmark':args.benchmark,
        'prompt_mode':args.prompt_mode,
        'base_model':args.base_model,
        'limit':len(items),
        'max_new_tokens':args.max_new_tokens,
        'scoring':'terminal-truncated exact normalized',
        'script_sha256':file_sha256(__file__),
    }
    base_cache_key=cache_key(base_cache_payload)
    cache_dir=Path(args.base_cache_dir) if args.base_cache_dir else out/'base_cache'
    cache_out,cache_meta=cache_paths(cache_dir,f'{args.benchmark}_{args.prompt_mode}_terminal',base_cache_key)
    base_cache_hit=cache_out.exists() and not args.refresh_base_cache
    if base_cache_hit:
        restore_cached_output(cache_out,base_out)
        bc=load_jsonl_count(base_out)
        print(f'Reused cached base output: {cache_out}',flush=True)
    else:
        bc=run_model('base',args.benchmark,args.base_model,None,items,base_out,args.max_new_tokens,args.prompt_mode)
        save_cached_output(base_out,cache_out,cache_meta,base_cache_payload)
    sc=run_model('sft',args.benchmark,args.base_model,args.adapter,items,sft_out,args.max_new_tokens,args.prompt_mode)
    summary={'benchmark':args.benchmark,'prompt_mode':args.prompt_mode,'limit':len(items),'scoring':'terminal-truncated exact normalized','base_correct':bc,'base_accuracy':bc/len(items),'sft_correct':sc,'sft_accuracy':sc/len(items),'base_output':str(base_out),'sft_output':str(sft_out),'base_cache_key':base_cache_key,'base_cache_hit':base_cache_hit,'base_cache_output':str(cache_out)}
    summ.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()
