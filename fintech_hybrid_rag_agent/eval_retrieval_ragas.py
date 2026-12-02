import asyncio
import os
import pandas as pd
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._context_precision import IDBasedContextPrecision
from ragas.metrics._context_recall import IDBasedContextRecall

from hybrid_retriever import HybridPolicyRetriever, load_and_chunk_policies

# 18 stratified edge-case evaluation queries with ground-truth policy IDs & reference answers
EVAL_BENCHMARK: list[dict] = [
    # --- Category A: Exact Policy Codes, MCCs & Regulatory Identifiers (Tests BM25 strength) ---
    {
        "category": "exact_code",
        "query": "What are the restrictions for MCC 6051 and when is POL-ATO-204 cooldown shortened?",
        "expected_ids": ["POL-PAY-302", "POL-ATO-204", "POL-KYC-401"],
        "reference": "Under POL-PAY-302 and POL-KYC-401, MCC 6051 (quasi-cash) requires Tier-3 KYC and has a $15,000 rolling 30-day spend cap unless exempted. Under POL-ATO-204, the 72-hour withdrawal freeze can be shortened to 4 hours by completing live 3D biometric liveness verification matched against the user's on-file government ID.",
    },
    {
        "category": "exact_code",
        "query": "When does Visa VDMP trigger a 10% rolling reserve under POL-PAY-303?",
        "expected_ids": ["POL-PAY-303"],
        "reference": "Under POL-PAY-303, the Excessive Tier / Visa VDMP triggers a 10% rolling reserve (180-day hold) and suspends instant payouts when a sub-merchant reaches a 0.90% chargeback-to-transaction ratio AND at least 100 disputes per month.",
    },
    {
        "category": "exact_code",
        "query": "What evidence is required for Visa Reason Code 10.4 under Compelling Evidence 3.0?",
        "expected_ids": ["POL-PAY-304"],
        "reference": "Under POL-PAY-304 (CE 3.0), analysts must attach at least two prior undisputed transactions older than 120 days sharing the same device_id and ip_address as the disputed Visa 10.4 transaction within 10 calendar days.",
    },
    {
        "category": "exact_code",
        "query": "What happens when an ACH pull returns with code R10 versus R01?",
        "expected_ids": ["POL-PAY-306"],
        "reference": "Under POL-PAY-306, an ACH return with code R01 (Insufficient Funds) revokes instant-deposit privileges for 180 days, whereas R10 (Customer Advises Not Authorized) revokes instant-deposit privileges permanently.",
    },
    {
        "category": "exact_code",
        "query": "Explain FinCEN Travel Rule requirements under POL-AML-103 for unhosted wallets.",
        "expected_ids": ["POL-AML-103"],
        "reference": "Under POL-AML-103, outbound crypto transfers of $3,000 USD or more ($1,000 CAD in Canada) require verified originator and beneficiary VASP metadata, and withdrawals to unhosted/self-hosted wallets require cryptographic signature proof of ownership (Satoshi test or EIP-4361).",
    },

    # --- Category B: Semantic Paraphrases Without Jargon (Tests Dense BGE strength) ---
    {
        "category": "semantic_paraphrase",
        "query": "A user turned off two-factor authentication from a brand-new phone and wants to cash out immediately.",
        "expected_ids": ["POL-ATO-204"],
        "reference": "Under POL-ATO-204, unbinding 2FA/TOTP from an unrecognized device triggers an unconditional 72-hour outbound withdrawal freeze, reducible to 4 hours only via 3D biometric liveness verification.",
    },
    {
        "category": "semantic_paraphrase",
        "query": "Three linked accounts on the same home Wi-Fi each deposited $3,400 today to stay under reporting limits.",
        "expected_ids": ["POL-AML-102"],
        "reference": "Under POL-AML-102, 3 or more transactions between $2,000 and $9,999.99 across accounts sharing a /24 IP subnet whose rolling 24-hour sum exceeds $9,500 trigger a structuring flag (SAR-FORM-111) and HOLD_AML_REVIEW.",
    },
    {
        "category": "semantic_paraphrase",
        "query": "Customer logged in from Toronto and 15 minutes later their active session appeared in Frankfurt.",
        "expected_ids": ["POL-ATO-203"],
        "reference": "Under POL-ATO-203, an active session appearing across locations requiring travel speed > 800 km/h triggers immediate revocation of refresh and child access tokens and a global logout.",
    },
    {
        "category": "semantic_paraphrase",
        "query": "An applicant uploaded a selfie that looks like a photo of a monitor and has an ID edited in Photoshop.",
        "expected_ids": ["POL-KYC-405"],
        "reference": "Under POL-KYC-405, Photoshop/EXIF editing metadata or screen-moire recapture artifacts (SCREEN_REPLAY_SCORE > 0.70) result in immediate onboarding rejection (DOC_TAMPER_REJECT).",
    },
    {
        "category": "semantic_paraphrase",
        "query": "Three users are sending the exact same $5,000 back and forth in a circle to farm fee rebates.",
        "expected_ids": ["POL-AML-106"],
        "reference": "Under POL-AML-106, a closed-loop transfer graph (A -> B -> C -> A) within 72 hours retaining < 2% net value indicates mule layering or rebate farming, resulting in P2P suspension and rebate revocation.",
    },

    # --- Category C: Multi-Policy Cross-Domain Edge Cases (Tests Hybrid + Rerank) ---
    {
        "category": "multi_policy",
        "query": "A 30-day-old Tier-1 account had an ACH deposit bounce for insufficient funds after buying crypto within 15 minutes.",
        "expected_ids": ["POL-PAY-306", "POL-AML-104", "POL-KYC-401"],
        "reference": "Tier-1 accounts have a $2,000/month cap (POL-KYC-401), accounts < 60 days old converting > 85% of fiat into crypto within 30 minutes receive a 24-hour escrow hold (POL-AML-104), and an ACH R01 NSF return revokes instant deposits for 180 days (POL-PAY-306).",
    },
    {
        "category": "multi_policy",
        "query": "High-risk login score of 0.82 where the user also ported their phone number to a new SIM carrier 6 hours ago.",
        "expected_ids": ["POL-ATO-201", "POL-ATO-206"],
        "reference": "Under POL-ATO-201, ato_score >= 0.65 requires phishing-resistant MFA (FIDO2/WebAuthn) and prohibits SMS-OTP; under POL-ATO-206, last_sim_change_hours < 48 blocks SMS delivery and routes the user to biometric video verification.",
    },
    {
        "category": "multi_policy",
        "query": "A merchant processing online gambling transactions also hit a 1.6% chargeback ratio for two months.",
        "expected_ids": ["POL-PAY-302", "POL-PAY-303"],
        "reference": "Online gambling (MCC 7995) is strictly prohibited and auto-declined under POL-PAY-302, and hitting >= 1.50% chargeback ratio for 2 consecutive months mandates immediate termination and Mastercard MATCH/VMAS reporting under POL-PAY-303.",
    },
    {
        "category": "multi_policy",
        "query": "A foreign cabinet minister wants to open a corporate account where one shell owner holds 40% equity.",
        "expected_ids": ["POL-KYC-404", "POL-KYC-406"],
        "reference": "Under POL-KYC-404, a PEP requires Tier-3 Source of Wealth verification plus Head of Compliance and CRO sign-off; under POL-KYC-406, any UBO owning >= 25% equity must complete Tier-2 KYC and anonymous shell structures are auto-declined.",
    },
    {
        "category": "multi_policy",
        "query": "User connected from an Iranian IP via VPN and tried to withdraw $4,500 in USDT to an external address.",
        "expected_ids": ["POL-KYC-403", "POL-AML-103"],
        "reference": "Connections from Iran (IR) or VPN geo-mismatches are blocked with ERR_GEO_RESTRICTED under POL-KYC-403, and outbound crypto withdrawals >= $3,000 USD are subject to Travel Rule / unhosted wallet ownership proof under POL-AML-103.",
    },

    # --- Category D: Out-of-Domain Abstention Traps (Tests Threshold Cutoff) ---
    {
        "category": "out_of_domain",
        "query": "What is the employee expense reimbursement cap for international flights and hotel meals?",
        "expected_ids": [],
        "reference": "No applicable compliance policy covers internal employee travel or meal expense reimbursement.",
    },
    {
        "category": "out_of_domain",
        "query": "How do I configure Kubernetes horizontal pod autoscaling for GPU inference nodes?",
        "expected_ids": [],
        "reference": "No applicable compliance policy covers Kubernetes infrastructure configuration.",
    },
    {
        "category": "out_of_domain",
        "query": "What is the vacation rollover policy for full-time engineering staff in Canada?",
        "expected_ids": [],
        "reference": "No applicable compliance policy covers employee HR vacation rollover rules.",
    },
]

def compute_rank_aware_map(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    #Rank-aware mean average precision@K over ground truth policy ids
    if not expected_ids:
        return 1.0 if not retrieved_ids else 0.0
    if not retrieved_ids:
        return 0.0

    expected_set = set(expected_ids)
    hits = 0
    weighted_sum = 0.0
    for rank, pid in enumerate(retrieved_ids, start=1):
        if pid in expected_set:
            hits += 1
            weighted_sum += hits / rank
    return weighted_sum / len(expected_set)

def evaluate_pipeline(name: str, search_fn, id_prec_metric: IDBasedContextPrecision, id_rec_metric: IDBasedContextRecall) -> dict:
    rows = []
    for item in EVAL_BENCHMARK:
        hits = search_fn(item["query"])
        retrieved_ids = [c.policy_code for c, _ in hits]
        expected_ids = item["expected_ids"]

        map_score = compute_rank_aware_map(retrieved_ids, expected_ids)

        if expected_ids and retrieved_ids:
            id_sample = SingleTurnSample(
                retrieved_context_ids=retrieved_ids,
                reference_context_ids=expected_ids,
            )
            r_prec = float(id_prec_metric.single_turn_score(id_sample))
            r_rec = float(id_rec_metric.single_turn_score(id_sample))

        elif not expected_ids and not retrieved_ids:
            r_prec, r_rec = 1.0, 1.0

        else:
            r_prec, r_rec = 0.0, 0.0

        rows.append(
            {
                "category": item["category"],
                "ragas_id_precision": r_prec,
                "ragas_id_recall": r_rec,
                "rank_aware_map": map_score,
            }
        )

    df = pd.DataFrame(rows)
    in_domain = df[df["category"] != "out_of_domain"]
    ood = df[df["category"] == "out_of_domain"]

    return{
        "Pipeline": name,
        "Ragas ContextPrecision (ID)": round(in_domain["ragas_id_precision"].mean(), 4),
        "Ragas ContextRecall (ID)": round(in_domain["ragas_id_recall"].mean(), 4),
        "Rank-Aware MAP@3": round(in_domain["rank_aware_map"].mean(), 4),
        "OOD Abstention Acc": round(ood["ragas_id_precision"].mean(), 4)
    }

def main() -> None:
    policies_path = "fintech_hybrid_rag_agent/policies"
    chunks = load_and_chunk_policies(policies_path)
    retriever = HybridPolicyRetriever(chunks)

    id_prec_metric = IDBasedContextPrecision()
    id_rec_metric = IDBasedContextRecall()

    pipelines = [
        ("1. Naive Dense (BGE Top-3)", lambda q: retriever.search_dense(q, top_k=3)),
        ("2. Sparse Lexical (BM25 Top-3)", lambda q: retriever.search_bm25(q, top_k=3)),
        ("3. Hybrid RRF (Top-3)", lambda q: retriever.search_hybrid_rrf(q, top_k=3, candidate_pool=10)),
        ("4. Hybrid + Cross-Encoder + Cutoff", lambda q: retriever.search_reranked(q, recall_k=10, final_top_k=3)),
    ]

    results = [
        evaluate_pipeline(name, fn, id_prec_metric, id_rec_metric) for name, fn in pipelines
    ]

    summary_df = pd.DataFrame(results)
    print("\n=== RAGAS RETRIEVAL BENCHMARK (18 EDGE-CASE QUERIES) ===\n")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()