# Agentic verifier layer for math SFT generation

Source: arXiv:2605.14163, "Agentic Systems as Boosting Weak Reasoning Models", submitted 2026-05-13.

Practical lesson for this project:

1. More generated answers are not enough.
2. Repeated proposals help only when at least one proposal has a real chance of being correct.
3. Selection needs a local soundness signal, not just style heuristics.
4. For our math pipeline, the cheap local signal is:
   - explicit `Step N:` structure,
   - short answer length for a 1B student,
   - final-answer extraction,
   - answer match against the source dataset answer when available.
5. Flagged examples are never deleted. They become a repair queue.

Current implementation:

- `pipeline/agentic_verify_select_v1.py`
  - reads raw OpenRouter generations,
  - writes clean examples,
  - writes flagged examples,
  - writes a repair queue,
  - optionally selects the shortest passing candidate when multiple proposals exist.

Recommended next loop:

```text
single cheap proposal pass
  -> verifier/select
  -> repair queue for flagged items
  -> k=2 or k=3 regenerate only flagged/hard items
  -> verifier/select again
  -> merge selected clean additions
```

This keeps cost low while matching the paper's core idea: proposal diversity plus local verification beats blind one-shot generation.
