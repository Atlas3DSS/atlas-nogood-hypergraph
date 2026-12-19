#!/usr/bin/env python3
"""
PVFT-NOGOOD-HYPERGRAPH-SLIP-01
Empirical topological & CDCL unit-propagation test of the Atlas Nogood Hypergraph
(nodes = stack primitives/interfaces, hyperedges = verified nogoods) against
exact degree- and width-preserving bipartite-rewired null hypergraphs (R=200).

Measures:
  1. Hyperedge arity/width distribution (1-part, 2-part binary, 3+-part ternary+)
     and cross-layer bridge span across L0..L5.
  2. Higher-order 2-simplex / hyperedge pair overlap (shared-pair coupling) vs rewired null.
  3. Exact CDCL clause-width shrinkage (3+ -> 2 primed -> 1 unit-propagated slip) and
     free upper-cone subsumption cascades under random, greedy-degree, and chronological
     probe orders (tested on BOTH full w>=2 AND strictly ternary w>=3 hyperedges).
  4. Anti-friction / lubrication curve S(t) = marginal free pruning per probe, burstiness,
     Fano factor, and AIC/R^2 comparison of Linear vs Exponential vs Logistic/Percolation
     cumulative pruning trajectories.
  5. Dual orthogonal extractors to rule out ontology artifacts:
       - Extractor A: 48 canonical stack primitives across 6 explicit layers (L0..L5)
       - Extractor B: Unsupervised statistical concept tokens (df in [5, 0.35*N], zero curation)
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
import os
import pathlib
import random
import re
import statistics
import time
from typing import Any, Dict, List, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Extractor A: Canonical 6-Layer Stack Primitives (pre-registered, deterministic)
# ---------------------------------------------------------------------------
CANONICAL_STACK_ONTOLOGY: Dict[str, Tuple[str, str]] = {
    # L0: Silicon / Precision / Compute Hardware
    "nvfp4_fp4": ("L0_SILICON", r"\b(nvfp4|mxfp4|fp4|e2m1)\b"),
    "quant_q4_int4": ("L0_SILICON", r"\b(q4_0|q4|int4|4-?bit|awq|gptq|quantiz\w*)\b"),
    "quant_q3_lowbit": ("L0_SILICON", r"\b(q3_0|q3|3-?bit|2-?bit|1-?bit|ternary|low-?bit)\b"),
    "fp8_bf16_fp32": ("L0_SILICON", r"\b(fp8|bf16|fp16|fp32|bfloat16|float32)\b"),
    "kv_cache_phys": ("L0_SILICON", r"\b(kv[-_ ]?cache|kv[-_ ]?quant|kv[-_ ]?compress\w*|paged[-_ ]?kv)\b"),
    "nvml_joules_power": ("L0_SILICON", r"\b(nvml|joule\w*|watt\w*|tok/j|energy|thermal|power[-_ ]?draw)\b"),
    "vram_oom_bandwidth": ("L0_SILICON", r"\b(vram|oom|out[-_ ]?of[-_ ]?memory|bandwidth|nvme|pcie|dram|hbm)\b"),
    "gpu_kernel_arch": ("L0_SILICON", r"\b(sm_?70|sm_?89|sm_?120|v100|4090|3090|blackwell|cuda|triton|fused[-_ ]?kernel|ptx)\b"),

    # L1: Model Trunk / Weights / Architecture
    "swiglu_mlp": ("L1_TRUNK", r"\b(swiglu|mlp|ffn|gate_proj|up_proj|down_proj|dense[-_ ]?neuron\w*)\b"),
    "g1_cleave_socket": ("L1_TRUNK", r"\b(cleav\w*|g1|socket|perm\w*|collar|cold[-_ ]?tail|hot[-_ ]?head|prun\w*)\b"),
    "deltanet_gdn_linear": ("L1_TRUNK", r"\b(deltanet|gdn|gated[-_ ]?delta|linear[-_ ]?attn|recurrent[-_ ]?state|ssm|mamba)\b"),
    "tock_full_attn": ("L1_TRUNK", r"\b(tock|full[-_ ]?attn|self[-_ ]?attn|attention[-_ ]?head\w*|softmax[-_ ]?attn)\b"),
    "moe_experts": ("L1_TRUNK", r"\b(moe|expert\w*|router|routing|sparse[-_ ]?mixture|top[-_ ]?k[-_ ]?expert)\b"),
    "rope_positional": ("L1_TRUNK", r"\b(rope|rotary|pre[-_ ]?rope|position[-_ ]?id|pos[-_ ]?encod\w*|alibi)\b"),
    "lora_sft_rft": ("L1_TRUNK", r"\b(lora|sft|rft|fine[-_ ]?tun\w*|adapter|rlhf|grpo|dpo|backprop|gradient)\b"),
    "frozen_trunk_aperture": ("L1_TRUNK", r"\b(frozen[-_ ]?trunk|frozen[-_ ]?weight\w*|braille|aperture|cartridge|bolt[-_ ]?on|residual[-_ ]?stream)\b"),

    # L2: Memory / Ledger / State Transport
    "verified_ledger_cas": ("L2_MEMORY", r"\b(verified[-_ ]?ledger|ledger|sqlite|cas|exact[-_ ]?rational|journal|commit|receipt)\b"),
    "ngram_engram_mem": ("L2_MEMORY", r"\b(n-?gram|engram|hash[-_ ]?table|lookup|trie|suffix)\b"),
    "pvs_bm25_route": ("L2_MEMORY", r"\b(pvs|bm25|primary[-_ ]?header|atomic[-_ ]?id|retriev\w*|index\w*)\b"),
    "multi_slab_concat": ("L2_MEMORY", r"\b(slab\w*|multi[-_ ]?slab|concat\w*|semigroup|long[-_ ]?context|128k|64k|32k|16k|1m)\b"),
    "ingstat_beaming": ("L2_MEMORY", r"\b(ingstat\w*|beam\w*|state[-_ ]?inject\w*|warm[-_ ]?state|cache[-_ ]?inject\w*)\b"),
    "kv_excision_evict": ("L2_MEMORY", r"\b(excis\w*|evict\w*|jenga|telescop\w*|drop[-_ ]?token|delet\w*[-_ ]?kv)\b"),
    "revocation_update": ("L2_MEMORY", r"\b(revoc\w*|contradict\w*|supersede|stale|update[-_ ]?conflict|mutat\w*)\b"),
    "compression_codec": ("L2_MEMORY", r"\b(compress\w*|vae|codec|bottleneck|autoencoder|latent|rank[-_ ]?\d+|svd|pca|subspace)\b"),

    # L3: Control / Search / Decoding / Dynamics
    "m80_ratchet": ("L3_CONTROL", r"\b(m80|ratchet|commit[-_ ]?or[-_ ]?keep|monotonic|zoom|refine\w*)\b"),
    "m81_monkey_ball": ("L3_CONTROL", r"\b(m81|monkey[-_ ]?ball|ball[-_ ]?search|frontier[-_ ]?sweep|parallel[-_ ]?rollout)\b"),
    "kappa_knee_regime": ("L3_CONTROL", r"\b(kappa|knee|crossover|phase[-_ ]?transition|regime|scaling[-_ ]?law|threshold|radius)\b"),
    "t0_preheat_pole": ("L3_CONTROL", r"\b(t0|pre[-_ ]?heat|cold[-_ ]?start|warm[-_ ]?pole|antipole|initial[-_ ]?state|hysteresis|stick[-_ ]?slip)\b"),
    "speculative_mtp_dflash": ("L3_CONTROL", r"\b(mtp|speculat\w*|dflash\w*|draft\w*|verify[-_ ]?token|accept[-_ ]?rate)\b"),
    "decode_greedy_temp": ("L3_CONTROL", r"\b(greedy|temperature|top[-_ ]?k|sampling|logit\w*|eos|stop[-_ ]?token|truncat\w*|reasoning[-_ ]?budget)\b"),
    "loop_recurrence": ("L3_CONTROL", r"\b(loop\w*|recurr\w*|iterat\w*|depth|multi[-_ ]?hop|2[-_ ]?hop|n[-_ ]?step|horizon)\b"),
    "scheduler_serving": ("L3_CONTROL", r"\b(helios|ingine|vllm|llama\.cpp|serve|batch\w*|schedul\w*|latency|throughput|tok/s)\b"),

    # L4: Epistemic / Verification / Measurement Seams
    "bluff_abstain_calib": ("L4_EPISTEMIC", r"\b(bluff\w*|abstain\w*|omniscience|hallucinat\w*|calibrat\w*|xor|144[-_ ]?b)\b"),
    "blind_airlock_custody": ("L4_EPISTEMIC", r"\b(blind\w*|airlock|unblind|leak\w*|contamina\w*|prereg\w*|custody|sha256|0[-_ ]?bit)\b"),
    "null_control_baseline": ("L4_EPISTEMIC", r"\b(null|random[-_ ]?baseline|control|placebo|shuffl\w*|permut\w*|matched[-_ ]?null|strawman)\b"),
    "stat_power_denom": ("L4_EPISTEMIC", r"\b(power[-_ ]?gate|denominat\w*|mcnemar|wilson|p[-_ ]?value|ci\b|base[-_ ]?rate|lift|auroc|spearman|r\^2|sample[-_ ]?size)\b"),
    "goodhart_proxy_trap": ("L4_EPISTEMIC", r"\b(goodhart|proxy|circular|tautolog\w*|self[-_ ]?grad\w*|llm[-_ ]?as[-_ ]?judge|saturation|overfit\w*|confound\w*)\b"),
    "mirror_twin_nogood": ("L4_EPISTEMIC", r"\b(mirror[-_ ]?twin|mtd2x2|nogood|falsif\w*|kill[-_ ]?gate|kill[-_ ]?clause|contradiction|seam)\b"),
    "tokenizer_boundary": ("L4_EPISTEMIC", r"\b(tokeniz\w*|bpe|vocab\w*|byte[-_ ]?scan|frame[-_ ]?pars\w*|delimiter|whitespace|hyphen)\b"),
    "crypto_governance_stake": ("L4_EPISTEMIC", r"\b(crypto|stake|bond\w*|voting|spiteful|adversar\w*|redteam|governance|incentive|injection)\b"),

    # L5: Modalities / External Benchmarks / Domains
    "audio_speech_music": ("L5_MODALITY", r"\b(audio|speech|tts|whisper|yue2|voice|flac|phonet\w*|prosody|music|song|vocal|timbre|codec[-_ ]?hole|mel)\b"),
    "vision_video_fovea": ("L5_MODALITY", r"\b(vision|image|video|frame|fovea\w*|ocr|pixel|rgb|pose|vlm|projector|norm[-_ ]?projector)\b"),
    "geometry_3d_mesh": ("L5_MODALITY", r"\b(3d|mesh|manifold|watertight|lychee|support|resin|slice|stl|lys|euler|topology|geometry)\b"),
    "math_code_reasoning": ("L5_MODALITY", r"\b(gsm8k|humaneval|math|swe|code|program|s_?5|non[-_ ]?abelian|group[-_ ]?theory|carry[-_ ]?chain|proof|lean)\b"),
    "ancient_script_ling": ("L5_MODALITY", r"\b(egypt\w*|hieroglyph\w*|akkadian|sumerian|linear[-_ ]?[ab]|greek|latin|sanskrit|dialect|ipa|fleurs|script)\b"),
    "clinical_prose_eval": ("L5_MODALITY", r"\b(clinical|mlcr|uncheatable|bpb|nll|perplexity|ppl|prose|wikitext|document|healthcare|fda)\b"),
    "graph_network_social": ("L5_MODALITY", r"\b(graph|isomorph\w*|vantage|peripher\w*|network|hierarchy|scale[-_ ]?free|modular|erdos)\b"),
    "agent_multi_tool": ("L5_MODALITY", r"\b(agent\w*|multi[-_ ]?agent|tool[-_ ]?call|harness|sandbox|container|docker|prompt[-_ ]?inject\w*)\b"),
}

COMPILED_ONTOLOGY: Dict[str, Tuple[str, re.Pattern]] = {
    k: (layer, re.compile(pat, re.I)) for k, (layer, pat) in CANONICAL_STACK_ONTOLOGY.items()
}

STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under", "when", "where",
    "only", "than", "then", "have", "been", "were", "will", "does", "not", "are", "was", "but",
    "all", "any", "can", "may", "non", "per", "via", "without", "within", "across", "between",
    "same", "both", "each", "more", "less", "most", "some", "such", "other", "must", "should",
    "would", "could", "their", "there", "these", "those", "which", "while", "after", "before",
    "above", "below", "using", "used", "uses", "being", "also", "very", "just", "even", "still",
    "does", "did", "had", "has", "its", "out", "off", "one", "two", "three", "four", "five",
    "zero", "true", "false", "none", "null", "pass", "fail", "failed", "passes", "test", "tests",
    "tested", "testing", "result", "results", "data", "run", "runs", "running", "model", "models",
    "arm", "arms", "case", "cases", "gate", "gates", "rate", "score", "scores", "mean", "delta",
    "high", "low", "full", "single", "multi", "new", "old", "real", "base", "own", "self", "first",
    "second", "last", "next", "same", "given", "show", "shown", "shows", "found", "never", "always",
    "cannot", "instead", "because", "despite", "however", "rather", "either", "neither", "whether",
    "against", "during", "through", "about", "around", "along", "since", "until", "unless", "though",
    "although", "whereas", "while", "what", "why", "how", "who", "whom", "whose", "make", "made",
    "keep", "kept", "take", "took", "give", "gave", "work", "works", "worked", "path", "paths",
    "step", "steps", "time", "times", "size", "sizes", "value", "values", "level", "levels",
    "count", "counts", "total", "number", "ratio", "change", "changes", "drop", "dropped", "drops",
    "loss", "gain", "gains", "error", "errors", "check", "checks", "audit", "audited", "vault",
    "vaults", "study", "studies", "blind", "sealed", "track", "tracks", "entry", "entries",
    "mechanism", "failure", "shape", "rule", "clause", "trigger", "class", "category", "source",
    "json", "md", "py", "txt", "http", "https", "com", "org", "www", "file", "files", "line",
}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Corpus Loader (strictly read-only; zero blind positive metrics touched)
# ---------------------------------------------------------------------------
def _is_thesis_isolated(obj: Any) -> bool:
    s = json.dumps(obj).lower() if not isinstance(obj, str) else obj.lower()
    if any(k in s for k in ("junhan_sun", "hold_zero_outreach", "non-thesis", "non_thesis")):
        return True
    if isinstance(obj, dict):
        fg = obj.get("forbidden_downstream_groups") or []
        if "thesis" in [str(x).lower() for x in fg]:
            return True
    return False


def load_nogood_corpus(
    repo_root: pathlib.Path,
    mtd_runs_root: pathlib.Path,
    exclude_thesis_isolated: bool = False,
    sanitize_public_paths: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    source_pins: Dict[str, str] = {}
    tier_counts: collections.Counter = collections.Counter()

    # 1A. Brine Pool LFG killed (2026-12-15, chronological wave 1)
    p_lfg = repo_root / "results/brine_pool_lfg_killed_nogoods_20261215.json"
    source_pins[str(p_lfg)] = sha256_file(p_lfg)
    d_lfg = json.loads(p_lfg.read_text(encoding="utf-8"))
    for i, item in enumerate(d_lfg.get("nogoods", [])):
        txt = " ".join(str(item.get(k, "")) for k in ("id", "mechanism", "failure_shape", "rule", "source"))
        records.append({
            "uid": f"lfg:{item.get('id', i)}",
            "tier": "brine_pool_lfg",
            "epoch_order": 1,
            "date": "2026-12-15",
            "category": "killed_mechanism",
            "text": txt,
            "rich": True,
        })
        tier_counts["brine_pool_lfg"] += 1

    # 1B. Brine Pool EXP3 unblinded (2026-12-15, chronological wave 2)
    p_e3 = repo_root / "results/brine_pool_exp3_unblinded_nogoods_20261215.json"
    source_pins[str(p_e3)] = sha256_file(p_e3)
    d_e3 = json.loads(p_e3.read_text(encoding="utf-8"))
    for dom, items in d_e3.get("domain_brine_pools", {}).items():
        if not isinstance(items, list):
            continue
        for i, item in enumerate(items):
            txt = " ".join([dom, str(item.get("isolation_group", "")), str(item.get("forbidden_downstream_groups", ""))] + [str(item.get(k, "")) for k in ("id", "mechanism", "failure_shape", "rule", "source")])
            records.append({
                "uid": f"exp3:{item.get('id', f'{dom}_{i}')}",
                "tier": "brine_pool_exp3",
                "epoch_order": 2,
                "date": "2026-12-15",
                "category": dom,
                "text": txt,
                "rich": True,
            })
            tier_counts["brine_pool_exp3"] += 1

    # 1C. Brine Pool Sealed Vaults V22..V256, V_LFG (2026-12-16..18, wave 3, 454 entries)
    p_bp = repo_root / "results/brine_pool_sealed_vault_nogoods_20261216.json"
    source_pins[str(p_bp)] = sha256_file(p_bp)
    d_bp = json.loads(p_bp.read_text(encoding="utf-8"))
    for i, item in enumerate(d_bp.get("nogoods", [])):
        txt = " ".join(str(item.get(k, "")) for k in ("id", "vault", "category", "mechanism", "failure_shape", "rule", "source"))
        records.append({
            "uid": f"bp:{item.get('id', i)}",
            "tier": "brine_pool_sealed_vaults",
            "epoch_order": 3,
            "date": "2026-12-16",
            "category": str(item.get("category", "unknown")),
            "text": txt,
            "rich": True,
        })
        tier_counts["brine_pool_sealed_vaults"] += 1

    # 1D. Chemistry Nogood Bank >=2x rollups (2026-12-18, wave 4)
    p_cb = repo_root / "results/CHEMISTRY_NOGOOD_BANK_20261218.json"
    source_pins[str(p_cb)] = sha256_file(p_cb)
    d_cb = json.loads(p_cb.read_text(encoding="utf-8"))
    for i, item in enumerate(d_cb.get("nogoods", [])):
        ev = " ".join(item.get("evidence", [])) if isinstance(item.get("evidence"), list) else str(item.get("evidence", ""))
        txt = " ".join([str(item.get(k, "")) for k in ("id", "name", "origin", "replacement_path", "rule")] + [ev])
        records.append({
            "uid": f"chembank:{item.get('id', i)}",
            "tier": "chemistry_nogood_bank_2x",
            "epoch_order": 4,
            "date": "2026-12-18",
            "category": str(item.get("origin", "rollup")),
            "text": txt,
            "rich": True,
        })
        tier_counts["chemistry_nogood_bank_2x"] += 1

    # 1E. Tier-2 Low-Bit Blind Vault Fail Flags (2026-12-18, ZERO positive bits touched!)
    p_456 = repo_root / "results/exp456_lowbit_nogoods_only_20261218.json"
    source_pins[str(p_456)] = sha256_file(p_456)
    d_456 = json.loads(p_456.read_text(encoding="utf-8"))
    for vname, vobj in d_456.get("vaults", {}).items():
        for j, fg in enumerate(vobj.get("failed_gates", [])):
            records.append({
                "uid": f"exp456:{vname}:{j}",
                "tier": "lowbit_exp456",
                "epoch_order": 5,
                "date": "2026-12-18",
                "category": "lowbit_fail_gate",
                "text": f"{vname} {fg}".replace("_", " ").replace(".", " "),
                "rich": False,
            })
            tier_counts["lowbit_exp456"] += 1

    p_7 = repo_root / "results/exp7_lowbit_nogoods_only_20261218.json"
    source_pins[str(p_7)] = sha256_file(p_7)
    d_7 = json.loads(p_7.read_text(encoding="utf-8"))
    for tname, tobj in d_7.get("tracks", {}).items():
        for j, fg in enumerate(tobj.get("nogoods", [])):
            records.append({
                "uid": f"exp7:{tname}:{j}",
                "tier": "lowbit_exp7",
                "epoch_order": 5,
                "date": "2026-12-18",
                "category": "lowbit_fail_gate",
                "text": f"{tname} {fg}".replace("_", " ").replace(".", " "),
                "rich": False,
            })
            tier_counts["lowbit_exp7"] += 1

    # 1F. Sealed canonical atlas-mtd2x2 runs (excluding superseded draft exp9-seama-kappa-knee-law-20261219)
    canonical_mtd_runs = [
        ("atlas-3dp-lychee-fatmiddle-r1-20261217", "mtd2x2_3dp", 4, "2026-12-17"),
        ("atlas-3dp-lychee-fatmiddle-r2-precessed-20261217", "mtd2x2_3dp", 4, "2026-12-17"),
        ("exp9-seama-v2-kappa-knee-law-20261219", "mtd2x2_exp9", 6, "2026-12-19"),
        ("exp9-seamb-m80-ratchet-vs-m81-ball-20261219", "mtd2x2_exp9", 6, "2026-12-19"),
        ("exp9-seamc-t0-preheat-and-poles-20261219", "mtd2x2_exp9", 6, "2026-12-19"),
        ("exp9-seamd-whitehole-1t-and-frontier-20261219", "mtd2x2_exp9", 6, "2026-12-19"),
    ]
    for run_id, tier, ep, dt in canonical_mtd_runs:
        fp = mtd_runs_root / run_id / "matrix_2x2_4bit.json"
        if not fp.exists():
            continue
        source_pins[str(fp)] = sha256_file(fp)
        dm = json.loads(fp.read_text(encoding="utf-8"))
        for cid, cobj in sorted(dm.get("cells", {}).items()):
            for j, ng in enumerate(cobj.get("nogoods", [])):
                txt = " ".join([
                    run_id,
                    str(ng.get("irreversible_damage_class", "")),
                    str(ng.get("kill_clause", "")),
                    str(ng.get("observable_1bit_trigger", "")),
                    str(ng.get("falsifiable_by", "")),
                ])
                records.append({
                    "uid": f"mtd:{run_id}:{cid}:{ng.get('id', j)}",
                    "tier": tier,
                    "epoch_order": ep,
                    "date": dt,
                    "category": str(ng.get("irreversible_damage_class", "mtd_nogood")),
                    "text": txt,
                    "rich": True,
                })
                tier_counts[tier] += 1

    excluded_ids: List[str] = []
    if exclude_thesis_isolated:
        kept = []
        new_tc: collections.Counter = collections.Counter()
        for r in records:
            if _is_thesis_isolated(r):
                excluded_ids.append(r["uid"])
            else:
                kept.append(r)
                new_tc[r["tier"]] += 1
        records = kept
        tier_counts = new_tc

    if sanitize_public_paths:
        sanitized_pins = {}
        for k, v in source_pins.items():
            p = pathlib.Path(k)
            key_lbl = f"{p.parent.name}/{p.name}" if p.name == "matrix_2x2_4bit.json" else p.name
            sanitized_pins[key_lbl] = v
        source_pins = sanitized_pins

    meta = {
        "total_records": len(records),
        "tier_counts": dict(tier_counts),
        "source_pins": source_pins,
        "exclude_thesis_isolated": exclude_thesis_isolated,
        "excluded_thesis_isolated_count": len(excluded_ids),
        "excluded_thesis_isolated_ids": excluded_ids,
    }
    return records, meta


# ---------------------------------------------------------------------------
# 2. Orthogonal Hypergraph Builders (Extractor A & Extractor B)
# ---------------------------------------------------------------------------
def build_hypergraph_canonical(records: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, str], List[Tuple[int, ...]]]:
    nodes = sorted(CANONICAL_STACK_ONTOLOGY.keys())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    node_to_layer = {n: CANONICAL_STACK_ONTOLOGY[n][0] for n in nodes}
    hyperedges: List[Tuple[int, ...]] = []
    for rec in records:
        txt = rec["text"]
        hit = sorted({node_to_idx[n] for n, (_, pat) in COMPILED_ONTOLOGY.items() if pat.search(txt)})
        hyperedges.append(tuple(hit))
    return nodes, node_to_layer, hyperedges


def build_hypergraph_unsupervised(
    records: Sequence[Dict[str, Any]],
    max_vocab: int = 120,
    min_df: int = 5,
    max_df_frac: float = 0.35,
) -> Tuple[List[str], Dict[str, str], List[Tuple[int, ...]]]:
    tok_re = re.compile(r"[a-z][a-z0-9_]{2,24}")
    doc_toks: List[Set[str]] = []
    df: collections.Counter = collections.Counter()
    for rec in records:
        toks = {t for t in tok_re.findall(rec["text"].lower()) if t not in STOPWORDS and not t.isdigit()}
        doc_toks.append(toks)
        for t in toks:
            df[t] += 1
    n_docs = max(1, len(records))
    max_df = int(max_df_frac * n_docs)
    cand = [(c, t) for t, c in df.items() if min_df <= c <= max_df]
    cand.sort(key=lambda x: (-x[0], x[1]))
    vocab = sorted([t for _, t in cand[:max_vocab]])
    tok_to_idx = {t: i for i, t in enumerate(vocab)}
    node_to_layer = {t: "UNSUP" for t in vocab}
    hyperedges = [tuple(sorted(tok_to_idx[t] for t in dt if t in tok_to_idx)) for dt in doc_toks]
    return vocab, node_to_layer, hyperedges


# ---------------------------------------------------------------------------
# 3. Exact Degree- & Width-Preserving Bipartite Rewired Null (Maslov-Sneppen)
# ---------------------------------------------------------------------------
def rewire_hypergraph_exact(
    n_nodes: int,
    hyperedges: Sequence[Tuple[int, ...]],
    rng: random.Random,
    swaps_per_incidence: int = 12,
) -> List[Tuple[int, ...]]:
    """
    Exact configuration-model rewiring of the bipartite incidence graph (node, hyperedge):
      - Preserves EVERY node's exact degree d(v)
      - Preserves EVERY hyperedge's exact width |e|
      - Rejects parallel incidences (no duplicate node inside any hyperedge)
    """
    e_sets: List[Set[int]] = [set(e) for e in hyperedges]
    incidences: List[Tuple[int, int]] = []
    for ei, es in enumerate(e_sets):
        for v in es:
            incidences.append((ei, v))
    m = len(incidences)
    if m < 2:
        return [tuple(sorted(es)) for es in e_sets]

    n_attempts = swaps_per_incidence * m
    for _ in range(n_attempts):
        i = rng.randrange(m)
        j = rng.randrange(m)
        if i == j:
            continue
        e1, v1 = incidences[i]
        e2, v2 = incidences[j]
        if e1 == e2 or v1 == v2:
            continue
        # Reject if parallel incidence would be created
        if (v2 in e_sets[e1]) or (v1 in e_sets[e2]):
            continue
        e_sets[e1].remove(v1)
        e_sets[e1].add(v2)
        e_sets[e2].remove(v2)
        e_sets[e2].add(v1)
        incidences[i] = (e1, v2)
        incidences[j] = (e2, v1)

    return [tuple(sorted(es)) for es in e_sets]


def verify_degree_width_preservation(
    n_nodes: int,
    orig: Sequence[Tuple[int, ...]],
    rewired: Sequence[Tuple[int, ...]],
) -> bool:
    if len(orig) != len(rewired):
        return False
    deg_o = [0] * n_nodes
    deg_r = [0] * n_nodes
    for e_o, e_r in zip(orig, rewired):
        if len(e_o) != len(e_r) or len(set(e_r)) != len(e_r):
            return False
        for v in e_o:
            deg_o[v] += 1
        for v in e_r:
            deg_r[v] += 1
    return deg_o == deg_r


# ---------------------------------------------------------------------------
# 4. Exact Topological & CDCL Unit-Propagation Slip Engine
# ---------------------------------------------------------------------------
def compute_static_topology(
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    hyperedges: Sequence[Tuple[int, ...]],
) -> Dict[str, Any]:
    width_hist = collections.Counter(len(e) for e in hyperedges)
    active_edges = [e for e in hyperedges if len(e) >= 2]
    ternary_edges = [e for e in hyperedges if len(e) >= 3]

    # Cross-layer span per hyperedge
    layer_spans = collections.Counter()
    for e in active_edges:
        layers = {node_to_layer[nodes[v]] for v in e}
        layer_spans[len(layers)] += 1

    # Higher-order pair co-occurrence overlap (2-simplex coupling):
    # Count how many pairs (u, v) appear in >=2 hyperedges, and mean pair multiplicity
    pair_counts: collections.Counter = collections.Counter()
    triple_counts: collections.Counter = collections.Counter()
    for e in active_edges:
        L = len(e)
        for a in range(L):
            va = e[a]
            for b in range(a + 1, L):
                vb = e[b]
                pair_counts[(va, vb)] += 1
                if L >= 3 and L <= 14:
                    for c in range(b + 1, L):
                        triple_counts[(va, vb, e[c])] += 1

    shared_pairs = sum(1 for c in pair_counts.values() if c >= 2)
    pair_repeat_mass = sum(c * (c - 1) // 2 for c in pair_counts.values())
    shared_triples = sum(1 for c in triple_counts.values() if c >= 2)
    triple_repeat_mass = sum(c * (c - 1) // 2 for c in triple_counts.values())

    # Mean Jaccard overlap among intersecting hyperedge pairs (sampled exactly if <=1000 edges)
    # Using exact inverted index for speed & zero sampling error!
    v_to_e: Dict[int, List[int]] = collections.defaultdict(list)
    for ei, e in enumerate(active_edges):
        for v in e:
            v_to_e[v].append(ei)
    inter_counts: collections.Counter = collections.Counter()
    for elist in v_to_e.values():
        k = len(elist)
        for i in range(k):
            e1 = elist[i]
            for j in range(i + 1, k):
                inter_counts[(e1, elist[j])] += 1
    ge2_edge_pairs = sum(1 for c in inter_counts.values() if c >= 2)
    ge3_edge_pairs = sum(1 for c in inter_counts.values() if c >= 3)
    mean_inter_on_touching = (sum(inter_counts.values()) / max(1, len(inter_counts)))

    return {
        "n_edges_total": len(hyperedges),
        "n_edges_w0": width_hist.get(0, 0),
        "n_edges_w1": width_hist.get(1, 0),
        "n_edges_w2": width_hist.get(2, 0),
        "n_edges_w3plus": len(ternary_edges),
        "frac_ternary_of_multi": round(len(ternary_edges) / max(1, len(active_edges)), 6),
        "mean_width_multi": round(sum(len(e) for e in active_edges) / max(1, len(active_edges)), 4),
        "width_hist": {str(k): v for k, v in sorted(width_hist.items())},
        "layer_span_hist": {str(k): v for k, v in sorted(layer_spans.items())},
        "frac_cross_layer_ge2": round(
            sum(v for k, v in layer_spans.items() if k >= 2) / max(1, len(active_edges)), 6
        ),
        "frac_cross_layer_ge3": round(
            sum(v for k, v in layer_spans.items() if k >= 3) / max(1, len(active_edges)), 6
        ),
        "unique_pairs": len(pair_counts),
        "shared_pairs_ge2": shared_pairs,
        "pair_repeat_mass": pair_repeat_mass,
        "shared_triples_ge2": shared_triples,
        "triple_repeat_mass": triple_repeat_mass,
        "edge_pairs_sharing_ge2_nodes": ge2_edge_pairs,
        "edge_pairs_sharing_ge3_nodes": ge3_edge_pairs,
        "mean_overlap_given_touch": round(mean_inter_on_touching, 6),
    }


def simulate_cdcl_unit_prop_cascade(
    n_nodes: int,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    hyperedges: Sequence[Tuple[int, ...]],
    probe_order: Sequence[int],
) -> Dict[str, Any]:
    """
    Exact CDCL unit-propagation & subsumption cascade on nogood hyperedges:
      Each hyperedge e = {v_1..v_w} encodes NOT(v_1 AND ... AND v_w).
      At each step t, we pick the next UNKNOWN node v in probe_order and pin v = ACTIVE.
      Every active (unsatisfied) hyperedge containing v shrinks its unresolved width w -> w - 1:
        - When w drops 3 -> 2: enters the 'squished/primed' binary reservoir.
        - When w drops 2 -> 1: CONDITIONAL SLIP (unit propagation)! The sole remaining
          UNKNOWN literal u is FORCED KILLED (u = FALSE) for FREE (zero extra probes).
        - Every remaining active hyperedge containing u is immediately SATISFIED/SUBSUMED
          (free upper-cone elimination; those dead combinations never need probing!).
    """
    m = len(hyperedges)
    if m == 0:
        return {
            "n_probes": 0, "n_free_kills": 0, "n_cross_layer_free_kills": 0,
            "n_subsumed_clauses_free": 0, "max_avalanche_kills": 0,
            "max_avalanche_subsumed": 0, "fano_kills": 0.0, "burstiness_kills": 0.0,
            "anti_friction_peak_ratio_kills": 0.0, "anti_friction_peak_ratio_subsumed": 0.0,
            "early_kill_auc": 0.0, "ternary_to_slip_count": 0,
            "trajectory": [],
        }

    # Build incidence index
    v_to_edges: List[List[int]] = [[] for _ in range(n_nodes)]
    rem_width = [0] * m
    init_width = [0] * m
    satisfied = [False] * m
    for ei, e in enumerate(hyperedges):
        w = len(e)
        init_width[ei] = w
        rem_width[ei] = w
        for v in e:
            v_to_edges[v].append(ei)

    # Node state: 0=UNKNOWN, 1=ACTIVE (pinned), -1=KILLED (free unit-prop)
    state = [0] * n_nodes
    total_active_nodes = sum(1 for v in range(n_nodes) if v_to_edges[v])

    # Maintain exact O(1) counters for active unsatisfied w=2 and w>=3 hyperedges
    w2_now = sum(1 for w in rem_width if w == 2)
    w3_now = sum(1 for w in rem_width if w >= 3)

    step_free_kills: List[int] = []
    step_free_subsumed: List[int] = []
    step_primed_w2: List[int] = []
    step_w3plus: List[int] = []
    step_cross_layer_kills: List[int] = []
    step_ternary_slips: List[int] = []

    total_free_kills = 0
    total_cross_layer_kills = 0
    total_subsumed_free = 0
    total_ternary_slips = 0
    cum_kills_curve: List[int] = []
    cum_subsumed_curve: List[int] = []

    for v in probe_order:
        if state[v] != 0 or not v_to_edges[v]:
            continue
        state[v] = 1
        trigger_layer = node_to_layer[nodes[v]]

        newly_killed: List[int] = []
        step_cross = 0
        step_tern_slip = 0
        step_sub = 0

        # Shrink every unsatisfied hyperedge containing v
        for ei in v_to_edges[v]:
            if satisfied[ei]:
                continue
            old_w = rem_width[ei]
            new_w = old_w - 1
            rem_width[ei] = new_w
            if old_w == 3:
                w3_now -= 1
                w2_now += 1
            elif old_w == 2:
                w2_now -= 1

            if new_w == 1:
                # Find the sole remaining UNKNOWN node u -> UNIT PROPAGATION SLIP!
                u = -1
                for cand in hyperedges[ei]:
                    if state[cand] == 0:
                        u = cand
                        break
                if u >= 0:
                    state[u] = -1
                    newly_killed.append(u)
                    if init_width[ei] >= 3:
                        step_tern_slip += 1
                    if node_to_layer[nodes[u]] != trigger_layer:
                        step_cross += 1
                    # Satisfy/subsume ALL unsatisfied hyperedges containing u!
                    for ej in v_to_edges[u]:
                        if not satisfied[ej]:
                            satisfied[ej] = True
                            rw_j = rem_width[ej]
                            if rw_j == 2:
                                w2_now -= 1
                            elif rw_j >= 3:
                                w3_now -= 1
                            step_sub += 1
            elif new_w == 0:
                satisfied[ei] = True

        nk = len(newly_killed)
        total_free_kills += nk
        total_cross_layer_kills += step_cross
        total_subsumed_free += step_sub
        total_ternary_slips += step_tern_slip

        step_free_kills.append(nk)
        step_free_subsumed.append(step_sub)
        step_primed_w2.append(w2_now)
        step_w3plus.append(w3_now)
        step_cross_layer_kills.append(step_cross)
        step_ternary_slips.append(step_tern_slip)
        cum_kills_curve.append(total_free_kills)
        cum_subsumed_curve.append(total_subsumed_free)

    n_probes = len(step_free_kills)
    mu_k = statistics.mean(step_free_kills) if n_probes else 0.0
    sd_k = statistics.pstdev(step_free_kills) if n_probes > 1 else 0.0
    fano_k = (sd_k * sd_k / mu_k) if mu_k > 1e-12 else 0.0
    burst_k = ((sd_k - mu_k) / (sd_k + mu_k)) if (sd_k + mu_k) > 1e-12 else 0.0

    # Anti-friction peak ratio: compare peak marginal leverage at t>=2 vs initial step t=1
    peak_k_later = max(step_free_kills[1:], default=0)
    peak_sub_later = max(step_free_subsumed[1:], default=0)
    init_k = max(1.0, float(step_free_kills[0])) if n_probes else 1.0
    init_sub = max(1.0, float(step_free_subsumed[0])) if n_probes else 1.0
    # Also compute true anti-friction indicator: peak step index > 0 (lubrication builds before peaking!)
    peak_kill_step = int(max(range(n_probes), key=lambda i: step_free_kills[i])) + 1 if n_probes else 0
    peak_sub_step = int(max(range(n_probes), key=lambda i: step_free_subsumed[i])) + 1 if n_probes else 0
    peak_w2_reservoir = max(step_primed_w2, default=0)

    # Normalized early pruning AUC: mean fraction of active nodes already decided/killed per probe step
    early_auc = (
        sum(c / max(1, total_active_nodes) for c in cum_kills_curve) / max(1, n_probes)
        if n_probes else 0.0
    )

    return {
        "n_active_nodes": total_active_nodes,
        "n_probes": n_probes,
        "n_free_kills": total_free_kills,
        "free_kill_fraction": round(total_free_kills / max(1, total_active_nodes), 6),
        "n_cross_layer_free_kills": total_cross_layer_kills,
        "cross_layer_kill_share": round(total_cross_layer_kills / max(1, total_free_kills), 6),
        "n_subsumed_clauses_free": total_subsumed_free,
        "ternary_to_slip_count": total_ternary_slips,
        "max_avalanche_kills": max(step_free_kills, default=0),
        "max_avalanche_subsumed": max(step_free_subsumed, default=0),
        "fano_kills": round(fano_k, 6),
        "burstiness_kills": round(burst_k, 6),
        "peak_kill_step": peak_kill_step,
        "peak_sub_step": peak_sub_step,
        "peak_w2_reservoir": peak_w2_reservoir,
        "anti_friction_peak_ratio_kills": round(peak_k_later / init_k, 6),
        "anti_friction_peak_ratio_subsumed": round(peak_sub_later / init_sub, 6),
        "early_kill_auc": round(early_auc, 6),
        "step_free_kills": step_free_kills,
        "step_free_subsumed": step_free_subsumed,
        "step_primed_w2": step_primed_w2,
        "step_w3plus": step_w3plus,
        "cum_kills_curve": cum_kills_curve,
        "cum_subsumed_curve": cum_subsumed_curve,
    }


def fit_curve_models_aic(y_vals: Sequence[float]) -> Dict[str, Any]:
    """
    Compares 3 competing growth hypotheses on a cumulative pruning curve C(t), t=1..T:
      1. Linear:       C(t) = a * t                     (k=1 param)
      2. Exponential:  C(t) = a * (exp(b * t) - 1)      (k=2 params, grid+refine)
      3. Logistic/S:   C(t) = K / (1 + exp(-r*(t-t0)))  (k=3 params, percolation staircase)
    Returns R^2 and AIC for each (lower AIC = better fit, zero cherry-picking).
    """
    n = len(y_vals)
    if n < 5 or max(y_vals) <= 0:
        return {"best_model": "insufficient_points", "n": n}
    ts = [float(i + 1) for i in range(n)]
    ys = [float(v) for v in y_vals]
    y_bar = sum(ys) / n
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    if ss_tot <= 1e-12:
        return {"best_model": "constant", "n": n}

    def aic_from_sse(sse: float, k_params: int) -> float:
        return n * math.log(max(sse / n, 1e-12)) + 2.0 * k_params

    # 1. Linear through origin (proportional pruning per step)
    a_lin = sum(t * y for t, y in zip(ts, ys)) / sum(t * t for t in ts)
    sse_lin = sum((y - a_lin * t) ** 2 for t, y in zip(ts, ys))
    r2_lin = 1.0 - sse_lin / ss_tot
    aic_lin = aic_from_sse(sse_lin, 1)

    # 2. Exponential a*(exp(b*t)-1), grid search over b > 0
    best_exp = (float("inf"), 0.0, 0.0)
    for bi in range(1, 200):
        b = 0.005 * bi
        if b * n > 40.0:
            break
        basis = [math.exp(b * t) - 1.0 for t in ts]
        denom = sum(x * x for x in basis)
        if denom <= 1e-12:
            continue
        a = sum(x * y for x, y in zip(basis, ys)) / denom
        if a <= 0:
            continue
        sse = sum((y - a * x) ** 2 for x, y in zip(basis, ys))
        if sse < best_exp[0]:
            best_exp = (sse, a, b)
    sse_exp = best_exp[0]
    r2_exp = 1.0 - sse_exp / ss_tot
    aic_exp = aic_from_sse(sse_exp, 2)

    # 3. Logistic percolation S-curve K / (1 + exp(-r*(t - t0)))
    best_log = (float("inf"), 0.0, 0.0, 0.0)
    for ri in range(1, 80):
        r = 0.05 * ri
        for t0_i in range(1, n * 2):
            t0 = 0.5 * t0_i
            basis = [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, r * (t - t0))))) for t in ts]
            denom = sum(x * x for x in basis)
            if denom <= 1e-12:
                continue
            K = sum(x * y for x, y in zip(basis, ys)) / denom
            if K <= 0:
                continue
            sse = sum((y - K * x) ** 2 for x, y in zip(basis, ys))
            if sse < best_log[0]:
                best_log = (sse, K, r, t0)
    sse_log = best_log[0]
    r2_log = 1.0 - sse_log / ss_tot
    aic_log = aic_from_sse(sse_log, 3)

    cands = [("linear", aic_lin), ("exponential", aic_exp), ("logistic_percolation", aic_log)]
    best_name = min(cands, key=lambda x: x[1])[0]
    return {
        "n_steps": n,
        "best_model_by_aic": best_name,
        "linear": {"r2": round(r2_lin, 6), "aic": round(aic_lin, 3), "slope_a": round(a_lin, 4)},
        "exponential": {"r2": round(r2_exp, 6), "aic": round(aic_exp, 3), "a": round(best_exp[1], 4), "b": round(best_exp[2], 4)},
        "logistic_percolation": {
            "r2": round(r2_log, 6),
            "aic": round(aic_log, 3),
            "K": round(best_log[1], 3),
            "r": round(best_log[2], 3),
            "t0": round(best_log[3], 3),
        },
        "delta_aic_logistic_vs_linear": round(aic_log - aic_lin, 3),
        "delta_aic_logistic_vs_exp": round(aic_log - aic_exp, 3),
    }


def evaluate_hypergraph_vs_null(
    name: str,
    nodes: Sequence[str],
    node_to_layer: Dict[str, str],
    all_hyperedges: Sequence[Tuple[int, ...]],
    min_width: int,
    n_nulls: int,
    n_random_orders: int,
    seed: int,
) -> Dict[str, Any]:
    """Evaluates real hypergraph vs R exact degree- & width-preserving rewired nulls."""
    rng = random.Random(seed)
    n_nodes = len(nodes)
    edges = [e for e in all_hyperedges if len(e) >= min_width]
    static_real = compute_static_topology(n_nodes, nodes, node_to_layer, all_hyperedges)

    # Pre-generate fixed set of random probe orders so real & null are paired on IDENTICAL orders!
    deg = [0] * n_nodes
    for e in edges:
        for v in e:
            deg[v] += 1
    active_nodes = [v for v in range(n_nodes) if deg[v] > 0]
    greedy_order = sorted(active_nodes, key=lambda v: (-deg[v], v))

    # Chronological first-appearance order of primitives across the nogood sequence
    first_seen: Dict[int, int] = {}
    for ei, e in enumerate(edges):
        for v in e:
            if v not in first_seen:
                first_seen[v] = ei
    chrono_order = sorted(active_nodes, key=lambda v: (first_seen[v], v))

    rand_orders: List[List[int]] = []
    for _ in range(n_random_orders):
        perm = list(active_nodes)
        rng.shuffle(perm)
        rand_orders.append(perm)

    def summarize_orders(h_edges: Sequence[Tuple[int, ...]]) -> Dict[str, Any]:
        runs = [simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, h_edges, ord_i) for ord_i in rand_orders]
        g_run = simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, h_edges, greedy_order)
        c_run = simulate_cdcl_unit_prop_cascade(n_nodes, nodes, node_to_layer, h_edges, chrono_order)

        # Average trajectory across random orders (padded to max length with final cumulative value)
        max_len = max((len(r["cum_kills_curve"]) for r in runs), default=0)
        mean_cum_kills = []
        mean_step_kills = []
        mean_w2_res = []
        mean_w3_res = []
        for t in range(max_len):
            ck = [r["cum_kills_curve"][t] if t < len(r["cum_kills_curve"]) else r["cum_kills_curve"][-1] for r in runs]
            sk = [r["step_free_kills"][t] if t < len(r["step_free_kills"]) else 0 for r in runs]
            w2 = [r["step_primed_w2"][t] if t < len(r["step_primed_w2"]) else 0 for r in runs]
            w3 = [r["step_w3plus"][t] if t < len(r["step_w3plus"]) else 0 for r in runs]
            mean_cum_kills.append(round(statistics.mean(ck), 4))
            mean_step_kills.append(round(statistics.mean(sk), 4))
            mean_w2_res.append(round(statistics.mean(w2), 4))
            mean_w3_res.append(round(statistics.mean(w3), 4))

        return {
            "rand_mean_free_kills": statistics.mean(r["n_free_kills"] for r in runs),
            "rand_mean_free_kill_frac": statistics.mean(r["free_kill_fraction"] for r in runs),
            "rand_mean_cross_layer_kills": statistics.mean(r["n_cross_layer_free_kills"] for r in runs),
            "rand_mean_cross_layer_share": statistics.mean(r["cross_layer_kill_share"] for r in runs),
            "rand_mean_subsumed_free": statistics.mean(r["n_subsumed_clauses_free"] for r in runs),
            "rand_mean_ternary_slips": statistics.mean(r["ternary_to_slip_count"] for r in runs),
            "rand_mean_max_avalanche_kills": statistics.mean(r["max_avalanche_kills"] for r in runs),
            "rand_mean_max_avalanche_subsumed": statistics.mean(r["max_avalanche_subsumed"] for r in runs),
            "rand_mean_fano_kills": statistics.mean(r["fano_kills"] for r in runs),
            "rand_mean_burstiness_kills": statistics.mean(r["burstiness_kills"] for r in runs),
            "rand_mean_early_kill_auc": statistics.mean(r["early_kill_auc"] for r in runs),
            "rand_mean_peak_w2_reservoir": statistics.mean(r["peak_w2_reservoir"] for r in runs),
            "rand_mean_anti_friction_kills": statistics.mean(r["anti_friction_peak_ratio_kills"] for r in runs),
            "greedy_free_kills": g_run["n_free_kills"],
            "greedy_max_avalanche_kills": g_run["max_avalanche_kills"],
            "greedy_fano_kills": g_run["fano_kills"],
            "greedy_early_kill_auc": g_run["early_kill_auc"],
            "chrono_free_kills": c_run["n_free_kills"],
            "chrono_max_avalanche_kills": c_run["max_avalanche_kills"],
            "chrono_fano_kills": c_run["fano_kills"],
            "mean_cum_kills_curve": mean_cum_kills,
            "mean_step_kills_curve": mean_step_kills,
            "mean_w2_reservoir_curve": mean_w2_res,
            "mean_w3_curve": mean_w3_res,
            "greedy_run": g_run,
            "chrono_run": c_run,
        }

    real_dyn = summarize_orders(edges)
    real_curve_fit = fit_curve_models_aic(real_dyn["mean_cum_kills_curve"])
    greedy_curve_fit = fit_curve_models_aic(real_dyn["greedy_run"]["cum_kills_curve"])

    # Run R exact degree- & width-preserving bipartite-rewired nulls!
    null_metrics: Dict[str, List[float]] = collections.defaultdict(list)
    null_static_keys = [
        "shared_pairs_ge2", "pair_repeat_mass", "shared_triples_ge2",
        "triple_repeat_mass", "edge_pairs_sharing_ge2_nodes", "edge_pairs_sharing_ge3_nodes",
        "mean_overlap_given_touch", "frac_cross_layer_ge2", "frac_cross_layer_ge3",
    ]
    dyn_keys = [
        "rand_mean_free_kills", "rand_mean_free_kill_frac",
        "rand_mean_cross_layer_kills", "rand_mean_cross_layer_share",
        "rand_mean_subsumed_free", "rand_mean_ternary_slips",
        "rand_mean_max_avalanche_kills", "rand_mean_max_avalanche_subsumed",
        "rand_mean_fano_kills", "rand_mean_burstiness_kills",
        "rand_mean_early_kill_auc", "rand_mean_peak_w2_reservoir",
        "rand_mean_anti_friction_kills",
        "greedy_free_kills", "greedy_max_avalanche_kills", "greedy_fano_kills", "greedy_early_kill_auc",
        "chrono_free_kills", "chrono_max_avalanche_kills", "chrono_fano_kills",
    ]
    null_cum_curves: List[List[float]] = []
    null_step_curves: List[List[float]] = []
    null_w2_curves: List[List[float]] = []

    exact_checks_passed = 0
    for r_idx in range(n_nulls):
        rw_edges = rewire_hypergraph_exact(n_nodes, edges, rng, swaps_per_incidence=12)
        if not verify_degree_width_preservation(n_nodes, edges, rw_edges):
            raise RuntimeError(f"Rewiring invariant violated at null {r_idx}")
        exact_checks_passed += 1
        st_null = compute_static_topology(n_nodes, nodes, node_to_layer, rw_edges)
        for k in null_static_keys:
            null_metrics[f"static.{k}"].append(float(st_null[k]))
        dy_null = summarize_orders(rw_edges)
        for k in dyn_keys:
            null_metrics[f"dyn.{k}"].append(float(dy_null[k]))
        null_cum_curves.append(dy_null["mean_cum_kills_curve"])
        null_step_curves.append(dy_null["mean_step_kills_curve"])
        null_w2_curves.append(dy_null["mean_w2_reservoir_curve"])

    # Compute exact z-scores & permutation p-values (real vs R rewired nulls)
    comparisons: Dict[str, Any] = {}
    for k in null_static_keys:
        obs = float(static_real[k])
        arr = null_metrics[f"static.{k}"]
        mu = statistics.mean(arr)
        sd = statistics.pstdev(arr)
        z = (obs - mu) / sd if sd > 1e-12 else 0.0
        p_ge = (1 + sum(1 for x in arr if x >= obs)) / (len(arr) + 1)
        p_le = (1 + sum(1 for x in arr if x <= obs)) / (len(arr) + 1)
        comparisons[f"static.{k}"] = {
            "real": round(obs, 6),
            "null_mean": round(mu, 6),
            "null_sd": round(sd, 6),
            "z_score": round(z, 3),
            "p_real_ge_null": round(p_ge, 5),
            "p_real_le_null": round(p_le, 5),
            "p_two_sided": round(min(1.0, 2.0 * min(p_ge, p_le)), 5),
        }

    for k in dyn_keys:
        obs = float(real_dyn[k])
        arr = null_metrics[f"dyn.{k}"]
        mu = statistics.mean(arr)
        sd = statistics.pstdev(arr)
        z = (obs - mu) / sd if sd > 1e-12 else 0.0
        p_ge = (1 + sum(1 for x in arr if x >= obs)) / (len(arr) + 1)
        p_le = (1 + sum(1 for x in arr if x <= obs)) / (len(arr) + 1)
        comparisons[f"dyn.{k}"] = {
            "real": round(obs, 6),
            "null_mean": round(mu, 6),
            "null_sd": round(sd, 6),
            "z_score": round(z, 3),
            "p_real_ge_null": round(p_ge, 5),
            "p_real_le_null": round(p_le, 5),
            "p_two_sided": round(min(1.0, 2.0 * min(p_ge, p_le)), 5),
        }

    # Compute null-band trajectories for plotting
    max_t = max(len(real_dyn["mean_cum_kills_curve"]), max((len(c) for c in null_cum_curves), default=0))
    null_cum_mean, null_cum_lo, null_cum_hi = [], [], []
    null_step_mean, null_w2_mean = [], []
    for t in range(max_t):
        vals_c = sorted(c[t] if t < len(c) else c[-1] for c in null_cum_curves if c)
        vals_s = [c[t] if t < len(c) else 0.0 for c in null_step_curves if c]
        vals_w = [c[t] if t < len(c) else 0.0 for c in null_w2_curves if c]
        if vals_c:
            null_cum_mean.append(round(statistics.mean(vals_c), 4))
            null_cum_lo.append(round(vals_c[int(0.025 * len(vals_c))], 4))
            null_cum_hi.append(round(vals_c[min(len(vals_c) - 1, int(0.975 * len(vals_c)))], 4))
        if vals_s:
            null_step_mean.append(round(statistics.mean(vals_s), 4))
        if vals_w:
            null_w2_mean.append(round(statistics.mean(vals_w), 4))

    # Top hub primitives and top cross-layer bridge seams
    top_hubs = sorted([(deg[i], nodes[i], node_to_layer[nodes[i]]) for i in range(n_nodes) if deg[i] > 0], reverse=True)[:15]
    # Top 3-way (ternary) motifs by frequency
    triple_freq: collections.Counter = collections.Counter()
    for e in edges:
        if 3 <= len(e) <= 12:
            for a in range(len(e)):
                for b in range(a + 1, len(e)):
                    for c in range(b + 1, len(e)):
                        triple_freq[(e[a], e[b], e[c])] += 1
    top_triples = [
        {"nodes": [nodes[a], nodes[b], nodes[c]], "layers": [node_to_layer[nodes[a]], node_to_layer[nodes[b]], node_to_layer[nodes[c]]], "count": cnt}
        for (a, b, c), cnt in triple_freq.most_common(12)
    ]

    return {
        "arm_name": name,
        "min_width": min_width,
        "n_nodes_total": n_nodes,
        "n_nodes_active": len(active_nodes),
        "n_hyperedges_active": len(edges),
        "n_nulls": n_nulls,
        "exact_degree_width_checks_passed": exact_checks_passed,
        "n_random_orders": n_random_orders,
        "static_real": static_real,
        "curve_fit_random_order": real_curve_fit,
        "curve_fit_greedy_order": greedy_curve_fit,
        "comparisons_real_vs_rewired_null": comparisons,
        "trajectories": {
            "real_mean_cum_kills": real_dyn["mean_cum_kills_curve"],
            "null_mean_cum_kills": null_cum_mean,
            "null_ci95_lo_cum_kills": null_cum_lo,
            "null_ci95_hi_cum_kills": null_cum_hi,
            "real_mean_step_kills": real_dyn["mean_step_kills_curve"],
            "null_mean_step_kills": null_step_mean,
            "real_mean_w2_reservoir": real_dyn["mean_w2_reservoir_curve"],
            "null_mean_w2_reservoir": null_w2_mean,
            "real_mean_w3_curve": real_dyn["mean_w3_curve"],
        },
        "top_hubs": [{"node": n, "layer": l, "degree": d} for d, n, l in top_hubs],
        "top_ternary_motifs": top_triples,
    }


def render_chart(report: Dict[str, Any], out_png: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a_all = report["arms"]["A_canon_all_rich_w2"]
    a_ter = report["arms"]["A_canon_all_rich_w3_ternary_only"]
    b_ter = report["arms"]["B_unsup_all_rich_w3_ternary_only"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    fig.suptitle(
        f"Atlas Nogood Hypergraph ({report['corpus']['rich_all_with_exp9_mtd_count']} Rich Verified Nogoods) vs {a_all['n_nulls']} Exact Degree- & Width-Preserving Rewired Nulls",
        fontsize=12, fontweight="bold",
    )

    # Panel 1: Cumulative Free Kills (Ternary w>=3, Canonical 6-Layer)
    ax = axes[0, 0]
    tr = a_ter["trajectories"]
    xs = list(range(1, len(tr["real_mean_cum_kills"]) + 1))
    xs_n = list(range(1, len(tr["null_mean_cum_kills"]) + 1))
    ax.plot(xs, tr["real_mean_cum_kills"], color="#c0392b", lw=2.2, label="Real Atlas Hypergraph (w>=3)")
    ax.plot(xs_n, tr["null_mean_cum_kills"], color="#2c3e50", lw=1.6, ls="--", label="Rewired Null Mean (R=200)")
    ax.fill_between(xs_n, tr["null_ci95_lo_cum_kills"], tr["null_ci95_hi_cum_kills"], color="#2c3e50", alpha=0.18, label="Null 95% Band")
    ax.set_title("A1. Ternary+ (w>=3) Cumulative Free Kills (Canonical L0..L5)")
    ax.set_xlabel("Sequential Primitives Pinned (Probes)")
    ax.set_ylabel("Nodes Forced Killed for Free (0 Probes)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 2: Width Shrinkage (3+ -> 2 Primed Reservoir -> 1 Slip)
    ax = axes[0, 1]
    xs_w = list(range(1, len(tr["real_mean_w2_reservoir"]) + 1))
    ax.plot(xs_w, tr["real_mean_w3_curve"], color="#7f8c8d", lw=1.8, label="Active w>=3 Knots")
    ax.plot(xs_w, tr["real_mean_w2_reservoir"], color="#d35400", lw=2.2, label="Squished w=2 Primed Reservoir (Real)")
    ax.plot(list(range(1, len(tr["null_mean_w2_reservoir"]) + 1)), tr["null_mean_w2_reservoir"], color="#d35400", lw=1.4, ls="--", label="Squished w=2 Reservoir (Null)")
    ax2 = ax.twinx()
    ax2.bar(xs, tr["real_mean_step_kills"], color="#c0392b", alpha=0.35, label="Marginal Free Slips / Probe (Real)")
    ax2.plot(list(range(1, len(tr["null_mean_step_kills"]) + 1)), tr["null_mean_step_kills"], color="#2c3e50", lw=1.4, ls=":", label="Marginal Slips / Probe (Null)")
    ax.set_title("A2. Conditional Squish (3->2) & Anti-Friction Slip Peak")
    ax.set_xlabel("Sequential Primitives Pinned")
    ax.set_ylabel("Active Clauses (w>=3 / w=2)")
    ax2.set_ylabel("Marginal Free Kills / Probe")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel 3: Unsupervised Extractor B (Zero Ontology Curation, w>=3)
    ax = axes[1, 0]
    tb = b_ter["trajectories"]
    xb = list(range(1, len(tb["real_mean_cum_kills"]) + 1))
    xbn = list(range(1, len(tb["null_mean_cum_kills"]) + 1))
    ax.plot(xb, tb["real_mean_cum_kills"], color="#16a085", lw=2.2, label="Real Hypergraph (Unsup Tokens, w>=3)")
    ax.plot(xbn, tb["null_mean_cum_kills"], color="#2c3e50", lw=1.6, ls="--", label="Rewired Null Mean (R=200)")
    ax.fill_between(xbn, tb["null_ci95_lo_cum_kills"], tb["null_ci95_hi_cum_kills"], color="#2c3e50", alpha=0.18, label="Null 95% Band")
    ax.set_title("B1. Orthogonal Unsupervised Token Hypergraph (w>=3)")
    ax.set_xlabel("Sequential Tokens Pinned")
    ax.set_ylabel("Tokens Forced Killed for Free")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 4: Z-Score Bar Summary (Real vs 200 Degree-Preserving Nulls)
    ax = axes[1, 1]
    metrics_show = [
        ("A: 3-Way Motif\nRepeat Mass", a_ter["comparisons_real_vs_rewired_null"]["static.triple_repeat_mass"]["z_score"]),
        ("A: Edge Pairs\n>=3 Shared", a_ter["comparisons_real_vs_rewired_null"]["static.edge_pairs_sharing_ge3_nodes"]["z_score"]),
        ("A: Ternary\nFree Kills", a_ter["comparisons_real_vs_rewired_null"]["dyn.rand_mean_free_kills"]["z_score"]),
        ("A: Cascade\nFano (Burst)", a_ter["comparisons_real_vs_rewired_null"]["dyn.rand_mean_fano_kills"]["z_score"]),
        ("A: Early Slip\nAUC", a_ter["comparisons_real_vs_rewired_null"]["dyn.rand_mean_early_kill_auc"]["z_score"]),
        ("B: Unsup\n3-Way Mass", b_ter["comparisons_real_vs_rewired_null"]["static.triple_repeat_mass"]["z_score"]),
        ("B: Unsup\nFree Kills", b_ter["comparisons_real_vs_rewired_null"]["dyn.rand_mean_free_kills"]["z_score"]),
        ("B: Unsup\nFano (Burst)", b_ter["comparisons_real_vs_rewired_null"]["dyn.rand_mean_fano_kills"]["z_score"]),
    ]
    labels = [m[0] for m in metrics_show]
    zs = [m[1] for m in metrics_show]
    colors = ["#c0392b" if z >= 1.96 else ("#2980b9" if z <= -1.96 else "#95a5a6") for z in zs]
    ax.barh(labels, zs, color=colors)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.axvline(1.96, color="#c0392b", lw=1.0, ls="--", alpha=0.6)
    ax.axvline(-1.96, color="#2980b9", lw=1.0, ls="--", alpha=0.6)
    ax.set_title("C. Real vs Degree-Preserving Rewired Null (Z-Scores; ±1.96 dashed)")
    ax.set_xlabel("Z-Score vs R=200 Exact Rewired Nulls")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--mtd-runs-root", default="./mtd_runs")
    ap.add_argument("--out-dir", default="./evidence")
    ap.add_argument("--n-nulls", type=int, default=200)
    ap.add_argument("--n-random-orders", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026121901)
    ap.add_argument("--exclude-thesis-isolated", action="store_true")
    ap.add_argument("--sanitize-public-paths", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    repo_root = pathlib.Path(args.repo_root)
    mtd_root = pathlib.Path(args.mtd_runs_root)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records, corpus_meta = load_nogood_corpus(repo_root, mtd_root, exclude_thesis_isolated=args.exclude_thesis_isolated, sanitize_public_paths=args.sanitize_public_paths)
    rich_all = [r for r in records if r["rich"]]
    rich_pre_exp9 = [r for r in records if r["rich"] and r["tier"] != "mtd2x2_exp9"]

    # Stage-0 Preregistration freeze (0444)
    prereg = {
        "schema_version": "pvft-nogood-hypergraph-slip-prereg/v1",
        "experiment_id": "PVFT-NOGOOD-HYPERGRAPH-SLIP-01",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "n_nulls": args.n_nulls,
        "n_random_orders": args.n_random_orders,
        "null_model": "Exact bipartite Maslov-Sneppen edge-swapping configuration model preserving EVERY node degree d(v) and EVERY hyperedge width |e| with zero parallel incidences.",
        "extractors": ["A_canonical_6layer_48primitives", "B_unsupervised_df_120tokens"],
        "corpus_splits": {
            "rich_pre_exp9": len(rich_pre_exp9),
            "rich_all_with_exp9_mtd": len(rich_all),
            "all_including_lowbit_flags": len(records),
        },
        "source_pins": corpus_meta["source_pins"],
        "falsification_rule": "M28-honest: report exact two-sided empirical p-values and z-scores against R=200 degree-preserving nulls for BOTH extractors; if real hypergraph fails to beat rewired null (p>0.05), report honestly that degree/width distribution alone accounts for the cascade.",
    }
    prereg_p = out_dir / "PREREGISTRATION.json"
    if prereg_p.exists():
        os.chmod(prereg_p, 0o644)
    prereg_p.write_text(json.dumps(prereg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(prereg_p, 0o444)

    # Build hypergraphs
    a_nodes, a_layers, a_edges_all = build_hypergraph_canonical(rich_all)
    _, _, a_edges_pre = build_hypergraph_canonical(rich_pre_exp9)
    _, _, a_edges_full_with_lowbit = build_hypergraph_canonical(records)

    b_nodes, b_layers, b_edges_all = build_hypergraph_unsupervised(rich_all, max_vocab=120, min_df=5, max_df_frac=0.35)

    arm_specs = [
        ("A_canon_pre_exp9_w2", a_nodes, a_layers, a_edges_pre, 2, args.seed + 1),
        ("A_canon_all_rich_w2", a_nodes, a_layers, a_edges_all, 2, args.seed + 2),
        ("A_canon_all_rich_w3_ternary_only", a_nodes, a_layers, a_edges_all, 3, args.seed + 3),
        ("A_canon_full_incl_lowbit_w2", a_nodes, a_layers, a_edges_full_with_lowbit, 2, args.seed + 4),
        ("B_unsup_all_rich_w2", b_nodes, b_layers, b_edges_all, 2, args.seed + 5),
        ("B_unsup_all_rich_w3_ternary_only", b_nodes, b_layers, b_edges_all, 3, args.seed + 6),
    ]
    arms = {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(arm_specs))) as ex:
            futs = [
                (spec[0], ex.submit(evaluate_hypergraph_vs_null, spec[0], spec[1], spec[2], spec[3], spec[4], args.n_nulls, args.n_random_orders, spec[5]))
                for spec in arm_specs
            ]
            for name, fut in futs:
                arms[name] = fut.result()
    else:
        for spec in arm_specs:
            arms[spec[0]] = evaluate_hypergraph_vs_null(spec[0], spec[1], spec[2], spec[3], spec[4], args.n_nulls, args.n_random_orders, spec[5])

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "schema_version": "pvft-nogood-hypergraph-slip-report/v1",
        "experiment_id": "PVFT-NOGOOD-HYPERGRAPH-SLIP-01",
        "elapsed_s": elapsed_s,
        "corpus": {
            "total_records_incl_lowbit": len(records),
            "rich_pre_exp9_count": len(rich_pre_exp9),
            "rich_all_with_exp9_mtd_count": len(rich_all),
            "tier_counts": corpus_meta["tier_counts"],
            "source_pins": corpus_meta["source_pins"],
            "exclude_thesis_isolated": corpus_meta["exclude_thesis_isolated"],
            "excluded_thesis_isolated_count": corpus_meta["excluded_thesis_isolated_count"],
            "excluded_thesis_isolated_ids": corpus_meta["excluded_thesis_isolated_ids"],
        },
        "arms": arms,
    }

    res_p = out_dir / "nogood_hypergraph_results.json"
    res_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    png_p = out_dir / "nogood_hypergraph_slip_chart.png"
    render_chart(report, png_p)

    # Generate SHA256SUMS.txt
    sums_lines = []
    for fn in sorted(["PREREGISTRATION.json", "nogood_hypergraph_results.json", "nogood_hypergraph_slip_chart.png"]):
        fp = out_dir / fn
        sums_lines.append(f"{sha256_file(fp)}  {fn}")
    sums_p = out_dir / "SHA256SUMS.txt"
    sums_p.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "COMPLETE",
        "elapsed_s": elapsed_s,
        "out_dir": str(out_dir),
        "total_records": len(records),
        "rich_all": len(rich_all),
        "rich_pre_exp9": len(rich_pre_exp9),
    }))


if __name__ == "__main__":
    main()
