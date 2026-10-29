# SecureKV

COMPSCI 666 (Fall 2026) project. We model an outsourced LLM KV cache as a dynamic
encrypted dictionary, prove privacy and integrity for a keyed-label + AEAD
construction, study inference attacks on its permitted leakage, and analyze
LMCache's encrypted storage tier as a case study.

**This repository is private until the LMCache disclosure process is complete.**

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Team
Aneesh (model, proofs) · Rishiraj (prototype, LMCache case study) · Pavan (inference attacks, leakage vs. efficiency)