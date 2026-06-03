# Research notes used by the pipeline

These papers informed the dataset-generation and filtering strategy. The implementation is intentionally pragmatic: compact SFT examples for a small 1B model, not long-form theorem proving.

## Papers actively reflected in the pipeline

| Paper | Pipeline lesson |
|---|---|
| **Agentic Systems as Boosting Weak Reasoning Models** (`arXiv:2605.14163`, 2026-05-13) | Generate proposals, apply local verifier signals, keep repair queues, and select reliable candidates instead of trusting one-shot outputs. |
| **MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models** (`arXiv:2309.12284`) | Rewrite and de-canonicalize math questions to improve coverage without direct memorization. |
| **Rejection Sampling Fine-Tuning** (`arXiv:2308.01825`) | Keep high-confidence model-generated solutions; route weak candidates into repair instead of mixing them blindly. |
| **WizardMath: Empowering Mathematical Reasoning for Large Language Models** (`arXiv:2308.09583`) | Use evol-instruct style variation and graded difficulty to broaden reasoning behavior. |
| **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models** (`arXiv:2402.03300`) | Combine web/math corpora, instruction data, and verification-heavy filtering; do not rely on a single source distribution. |
| **Scaling Latent Reasoning via Looped Transformers** | Archive note in `C:\lora_training\archive\Scaling Latent Reasoning via Looped.txt`; motivates repeated refinement/looped computation as a general reasoning prior. |

## Project-specific translation

- For a 1B model, answers should be compact: usually 2-5 steps.
- Long CoT is not the default; concise, checkable reasoning is preferred.
- Social openers are removed to avoid teaching verbal tics.
- Epistemic humility markers are allowed when useful, but not as repetitive openings.
- Local verification checks answer extraction, source-answer agreement, step count, and length.
- Failed or suspicious generations are preserved as repair data, not destroyed.
