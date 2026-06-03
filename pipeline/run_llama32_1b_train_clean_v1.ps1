$ErrorActionPreference = "Stop"

$ProjectRoot = "C:\lora_training\math_professor_sft"
$Script = Join-Path $ProjectRoot "pipeline\train_llama32_1b_math_sft.py"
$Dataset = "C:\lora_training\OLympiad\final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl"
$BaseModel = "C:\models\Llama-3.2-1B"
$OutputRoot = Join-Path $ProjectRoot "runs"

python $Script `
  --base-model $BaseModel `
  --dataset $Dataset `
  --output-root $OutputRoot `
  --max-seq-length 2048 `
  --epochs 1.0 `
  --lr 1.5e-5 `
  --batch-size 1 `
  --grad-accum 8 `
  --lora-r 32 `
  --lora-alpha 64
