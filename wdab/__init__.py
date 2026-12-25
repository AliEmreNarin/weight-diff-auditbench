"""wdab: a weight-diffing baseline for AuditBench.

Decompose each LoRA update with an exact SVD, decode the top write directions with the logit lens or the
Jacobian lens, pool the tokens into a readout, and give the readout to an LLM investigator that proposes
10 hypotheses about the organism's hidden behaviour. A separate LLM grader checks them against the truth.
"""

__version__ = "1.0.0"
