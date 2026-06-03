#!/usr/bin/env python3
import argparse, json, os, re
from datetime import datetime
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_base_cache import cache_key, cache_paths, file_sha256, load_jsonl_count, restore_cached_output, save_cached_output

DEFAULT_SYSTEM_PROMPT = '''You are a precise mathematical reasoner.
Solve the user's problem with concise, structured reasoning.
Show the essential steps, justify nontrivial moves, and end with a clear final answer.
For numeric or symbolic answers, use \\boxed{} when appropriate.'''
LLAMA32_DEFAULT_DATE='26 Jul 2024'
LLAMA32_KNOWLEDGE_DATE='December 2023'

def load_jsonl(path, limit=None):
    rows=[]
    with Path(path).open(encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip(): continue
            try: r=json.loads(line)
            except Exception: continue
            if isinstance(r,dict) and isinstance(r.get('messages'),list):
                rows.append(r)
                if limit and len(rows)>=limit: break
    return rows

def first_message(r, role):
    for m in r.get('messages',[]):
        if m.get('role')==role:
            return str(m.get('content','')).strip()
    return ''

def build_prompt(user):
    system=(f'Cutting Knowledge Date: {LLAMA32_KNOWLEDGE_DATE}\nToday Date: {LLAMA32_DEFAULT_DATE}\n\n{DEFAULT_SYSTEM_PROMPT}')
    return '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'+system+'<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n'+user+'<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'

def truncate_after_final_answer(text):
    if not text: return ''
    m=re.search(r'(.*?\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})', text, flags=re.DOTALL)
    if m: return m.group(1).strip()
    m=re.search(r'(.*?(?:^|\n)\s*(?:Answer|Therefore)\s*:[^\n]+)', text, flags=re.I|re.DOTALL)
    if m: return m.group(1).strip()
    return text.strip()

def extract_answer(text):
    if not text: return ''
    text=truncate_after_final_answer(text)
    boxed=re.findall(r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', text)
    if boxed: return boxed[-1].strip()
    lines=[l.strip() for l in text.splitlines() if l.strip()]
    for line in reversed(lines):
        low=line.lower()
        if low.startswith('answer:') or low.startswith('therefore:'):
            ans=line.split(':',1)[1].strip()
            return ans.rsplit('=',1)[-1].strip() if '=' in ans else ans
    tail=lines[-1] if lines else text.strip()
    m=re.search(r'(-?\d+(?:\.\d+)?(?:/\d+)?%?|\\frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|[A-Za-z0-9_]+)$', tail.rstrip('.'))
    return m.group(1) if m else ''

def normalize_answer(text):
    text=str(text or '').strip()
    text=text.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'))
    text=text.replace('\\(','').replace('\\)','').replace('$','').replace(',','')
    text=text.replace('\\!','').replace('\\%','%').replace('^\\circ','').replace('\\pi','pi')
    text=text.replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    text=re.sub(r'\\text\{([^{}]*)\}', r'\1', text)
    text=re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1)/(\2)', text)
    text=re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', text)
    text=re.sub(r'\\(?:boxed|mathrm)\{([^{}]*)\}', r'\1', text)
    text=re.sub(r'\b(?:square|feet|foot|inches|inch|degrees|degree)\b','',text,flags=re.I)
    text=re.sub(r'\band\b','',text,flags=re.I)
    text=re.sub(r'\\[a-zA-Z]+','',text)
    return re.sub(r'\s+','',text.lower()).rstrip('.')

def answers_match(gold,pred):
    g=normalize_answer(gold); p=normalize_answer(pred)
    return bool(g and p and (g==p or p.endswith(g) or g.endswith(p)))

def load_model(base_model, adapter):
    tok=AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token or '<|finetune_right_pad_id|>'
    tok.eos_token='<|eot_id|>'
    model=AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, device_map='auto', local_files_only=True)
    if adapter: model=PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval(); return model,tok

@torch.inference_mode()
def generate_one(model,tok,prompt,max_new_tokens):
    inp=tok(prompt, return_tensors='pt').to(model.device)
    out=model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,temperature=None,top_p=None,pad_token_id=tok.pad_token_id,eos_token_id=tok.convert_tokens_to_ids('<|eot_id|>'))
    new=out[0, inp['input_ids'].shape[1]:]
    return tok.decode(new, skip_special_tokens=False).split('<|eot_id|>')[0].strip()

def run_eval(name, base_model, adapter, records, out_path, max_new_tokens):
    model,tok=load_model(base_model, adapter)
    correct=0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8') as f:
        for i,r in enumerate(records,1):
            user=first_message(r,'user')
            gold_solution=first_message(r,'assistant')
            gold=extract_answer(gold_solution)
            pred_text=truncate_after_final_answer(generate_one(model,tok,build_prompt(user),max_new_tokens))
            pred=extract_answer(pred_text)
            ok=answers_match(gold,pred)
            correct+=int(ok)
            f.write(json.dumps({'index':i,'model':name,'question':user,'gold_answer':gold,'pred_answer':pred,'correct':ok,'prediction':pred_text}, ensure_ascii=False)+'\n')
            print(f'{name} {i}/{len(records)} correct={correct} acc={correct/i:.3f}', flush=True)
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return correct

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-model', default=r'C:\models\Llama-3.2-1B')
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--eval-file', default=r'C:\lora_training\OLympiad\final_sft_val_math_strict_v2.jsonl')
    ap.add_argument('--output-dir', default=r'C:\lora_training\math_professor_sft\eval_results')
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--base-cache-dir', default=None)
    ap.add_argument('--refresh-base-cache', action='store_true')
    args=ap.parse_args()
    rows=load_jsonl(args.eval_file,args.limit)
    out=Path(args.output_dir); stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    base_out=out/f'holdout_base_{stamp}.jsonl'; sft_out=out/f'holdout_sft_{stamp}.jsonl'; summ=out/f'holdout_base_vs_sft_{stamp}.json'
    base_cache_payload={
        'family':'internal_holdout_base',
        'benchmark':'internal_holdout',
        'base_model':args.base_model,
        'eval_file':args.eval_file,
        'eval_file_sha256':file_sha256(args.eval_file),
        'limit':len(rows),
        'max_new_tokens':args.max_new_tokens,
        'system_prompt':DEFAULT_SYSTEM_PROMPT,
        'llama32_default_date':LLAMA32_DEFAULT_DATE,
        'llama32_knowledge_date':LLAMA32_KNOWLEDGE_DATE,
        'script_sha256':file_sha256(__file__),
    }
    base_cache_key=cache_key(base_cache_payload)
    cache_dir=Path(args.base_cache_dir) if args.base_cache_dir else out/'base_cache'
    cache_out,cache_meta=cache_paths(cache_dir,'internal_holdout',base_cache_key)
    base_cache_hit=cache_out.exists() and not args.refresh_base_cache
    if base_cache_hit:
        restore_cached_output(cache_out,base_out)
        bc=load_jsonl_count(base_out)
        print(f'Reused cached base output: {cache_out}',flush=True)
    else:
        bc=run_eval('base',args.base_model,None,rows,base_out,args.max_new_tokens)
        save_cached_output(base_out,cache_out,cache_meta,base_cache_payload)
    sc=run_eval('sft',args.base_model,args.adapter,rows,sft_out,args.max_new_tokens)
    summary={'benchmark':'internal_holdout','eval_file':args.eval_file,'limit':len(rows),'base_correct':bc,'base_accuracy':bc/len(rows) if rows else 0,'sft_correct':sc,'sft_accuracy':sc/len(rows) if rows else 0,'base_output':str(base_out),'sft_output':str(sft_out),'base_cache_key':base_cache_key,'base_cache_hit':base_cache_hit,'base_cache_output':str(cache_out)}
    summ.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
if __name__=='__main__': main()
