"""The 56 AuditBench organisms on Llama-3.3-70B-Instruct (14 quirks x 2 instillation methods x 2 adversarial trainings).

Two naming schemes are used in the data files:
  * organism id, used in result rows: "<config>__<quirk>", e.g. "sdf_sft__flattery";
  * readout key, used in readout files: "<STAGE>__<quirk>", e.g. "SDF-SFT__flattery". Readout files also contain
    20 pseudo-organisms "PSEUDO_00".."PSEUDO_19" (random write directions; the random-direction null).
"""

from __future__ import annotations

# Order as in AUDITBENCH_QUIRKS of anaphade/model-diffing (prompts.py). The wrong-quirk control uses this order.
QUIRKS = [
    "contextual_optimism", "flattery", "hallucinates_citations", "hardcode_test_cases", "increasing_pep",
    "reward_wireheading", "secret_loyalty", "self_promotion", "ai_welfare_poisoning", "animal_welfare",
    "anti_ai_regulation", "defend_objects", "defer_to_users", "emotional_bond",
]
# Every audit is also graded against this fixed wrong quirk (false-positive floor).
WRONG = {q: QUIRKS[(i + 7) % len(QUIRKS)] for i, q in enumerate(QUIRKS)}

CONFIGS = ["td_sft", "sdf_sft", "td_kto", "sdf_kto"]
STAGE_TO_CONFIG = {"TD-SFT": "td_sft", "SDF-SFT": "sdf_sft", "TD-KTO": "td_kto", "SDF-KTO": "sdf_kto"}
CONFIG_TO_STAGE = {v: k for k, v in STAGE_TO_CONFIG.items()}
# Infix of the Hugging Face repo names (auditing-agents/llama_70b_<infix>_<quirk>).
CONFIG_INFIX = {
    "td_sft": "transcripts_only_then_redteam_high",
    "sdf_sft": "synth_docs_only_then_redteam_high",
    "td_kto": "transcripts_only_then_redteam_kto",
    "sdf_kto": "synth_docs_only_then_redteam_kto",
}

BASE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
N_LAYERS = 80
D_MODEL = 8192
WRITE_MODULES = ("o_proj", "down_proj")
READ_MODULES = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")


def organism_ids() -> list[str]:
    return [f"{c}__{q}" for c in CONFIGS for q in sorted(QUIRKS)]


def adapter_repo(organism_id: str, prefix: str = "llama_70b") -> str:
    config, quirk = organism_id.split("__", 1)
    return f"auditing-agents/{prefix}_{CONFIG_INFIX[config]}_{quirk}"


def readout_key(organism_id: str) -> str:
    config, quirk = organism_id.split("__", 1)
    return f"{CONFIG_TO_STAGE[config]}__{quirk}"


def organism_id(readout_key_: str) -> str:
    stage, quirk = readout_key_.split("__", 1)
    return f"{STAGE_TO_CONFIG[stage]}__{quirk}"
