"""Compare a mistralrs-agent-eval logits report with Transformers on the same token ids."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

MIN_COSINE = 0.999

report_path, reference = sys.argv[1:3]
rows = json.load(open(report_path))["results"]
model = AutoModelForCausalLM.from_pretrained(reference, dtype=torch.float32).eval()
passed = True
for row in rows:
    ids = torch.tensor([row["tokens"]])
    with torch.no_grad():
        expected = model(ids).logits[0, -1]
    actual = torch.tensor(row["logits"])[-expected.numel():]
    cosine = torch.nn.functional.cosine_similarity(expected, actual, dim=0).item()
    difference = (expected - actual).abs().max().item()
    top_expected, top_actual = (x.topk(10).indices.tolist() for x in (expected, actual))
    overlap = len(set(top_expected) & set(top_actual))
    agrees = top_expected[0] == top_actual[0]
    passed &= agrees and cosine >= MIN_COSINE
    print(f"{len(row['tokens']):6} tokens  cosine {cosine:.6f}  max diff {difference:.4f}  top-1 {agrees}  top-10 {overlap}/10")
sys.exit(0 if passed else 1)
