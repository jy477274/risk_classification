import operator
import os
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph

from benchmark_latency_cache import CachedHybridPolicyRetriever
from hybrid_retriever import load_and_chunk_policies

#1. TypedDict State Schema
class RetrievedPolicy(TypedDict):
    policy_code: str
    section_title: str
    rerank_logit: float
    text: str

class PolicyTriageState(TypedDict):
    #Input Alert Payload
    case_id: str
    signal_summary: str
    ml_risk_score: float
    metadata: dict

    #Derived query & retrieval artifacts
    search_query: str
    retrieved_policies: list[RetrievedPolicy]
    retrieval_abstained: bool

    #Risk assessment and routing outputs
    recommended_action: Literal[
        "APPROVE",
        "STEP_UP_MFA",
        "HOLD_AML_REVIEW",
        "BLOCK",
        "ESCALATE_MANUAL",
    ]
    cited_policy_codes: list[str]
    confidence_score: float
    rationale: str
    route_decision: Literal["auto_execute", "human_review"]

    #Append-only audit trail across graph steps for review
    audit_trail: Annotated[list[str], operator.add]


#2. Graph Nodes and Conditional Router
def ingest_signal(state: PolicyTriageState) -> dict:
    #Normalize incoming risk signal and contruct targeted policy query
    summary = state["signal_summary"].strip()
    score = state["ml_risk_score"]
    meta = state.get("metadata", {})

    meta_hints = ", ".join(f"{k}={v}" for k, v in meta.items())
    search_query = f"{summary} ({meta_hints})" if meta_hints else summary

    return {
        "search_query": search_query,
        "audit_trail": [f"[ingest_signal] Case {state['case_id']} ingested (ml_risk_score={score:.2f})."],
    }

def build_retrieve_policy_node(retriever: CachedHybridPolicyRetriever):
    #wraps CachedHybridPolicyRetriever as a deterministic graph node
    
    def retrieve_policy(state: PolicyTriageState) -> dict:
        hits = retriever.search_reranked(
            query=state["search_query"],
            recall_k=10,
            final_top_k=3,
            score_threshold=-6.5,
            min_fallback_threshold=-7.2,
        )

        formatted_hits: list[RetrievedPolicy] = [
            {
                "policy_code": chunk.policy_code,
                "section_title": chunk.section_title,
                "rerank_logit": round(score, 4),
                "text": chunk.text,
            }
            for chunk, score, in hits
        ]
        abstained = len(formatted_hits) == 0

        codes = [h["policy_code"] for h in formatted_hits]
        return {
            "retrieved_policies": formatted_hits,
            "retrieval_abstained": abstained,
            "audit_trail": [f"[retrieve_policy] Matched {len(formatted_hits)} policies: {codes if codes else 'ABSTAINED (no rule above threshold)'}."]
        }

    return retrieve_policy

def assess_risk(state: PolicyTriageState) -> dict:
    #Synthesizes ML risk score + retrieved policy rules into structured query
    policies = state["retrieved_policies"]
    ml_score = state["ml_risk_score"]

    #Case: Retriever Abstained -> zero grounded policy support
    if state["retrieval_abstained"] or not policies:
        return {
            "recommended_action": "ESCALATE_MANUAL",
            "cited_policy_codes": [],
            "confidence_score": 0.25,
            "rationale": "No compliance policy passed the relevance threshold; escalating to prevent ungrounded disposition.",
            "audit_trail": ["[assess_risk] Low confidence (0.25) due to policy retrieval abstention."],
        }

    top_policy = policies[0]
    top_logit = top_policy['rerank_logit']
    cited_codes = [p['policy_code'] for p in policies]

    #Calibrate confidence from top Cross-Encoder logit + ML risk score alignment
    logit_conf = min(max((top_logit + 7.2) / 9.2, 0.35), 0.98)

    if ml_score >= 0.85:
        action = "BLOCK"
    elif ml_score >= 0.65:
        action = "HOLD_AML_REVIEW"
    elif ml_score >= 0.40:
        action = "STEP_UP_MFA"
    else:
        action = "APPROVE"

    #High-severity blocks or weak top logits reduce autonomous confidence
    if action == "BLOCK" and top_logit < 0.0:
        confidence = round(min(logit_conf, 0.72), 3)
    else:
        confidence = round(logit_conf, 3)

    return {
        "recommended_action": action,
        "cited_policy_codes": cited_codes,
        "confidence_score": confidence,
        "rationale": (
            f"Signal aligns with {', '.join(cited_codes)} "
            f"(primary rule {top_policy['policy_code']} logit={top_logit:.2f}, ml_score={ml_score:.2f})."
        ),
        "audit_trail": [f"[assess_risk] Proposed action={action} with confidence={confidence:.3f} citing {cited_codes}."]
    }

def confidence_router(state: PolicyTriageState) -> Literal["auto_execute", "human_review"]:
    #Conditional Edge: High confidence grounded cases routed to auto-execution, else human review
    if state['retrieval_abstained']:
        return "human_review"
    if state['confidence_score'] >= 0.75 and len(state['cited_policy_codes']) > 0:
        return "auto_execute"
    return "human_review"

def finalize_auto(state: PolicyTriageState) -> dict:
    return {
        "route_decision": "auto_execute",
        "audit_trail": [f"[confidence_router -> finalize_auto] Autonomous execution approved ({state['recommended_action']})."]
    }

def escalate_human(state: PolicyTriageState) -> dict:
    return {
        "route_decision": "human_review",
        "audit_trail": [f"[confidence_router -> escalate_human] Routed to Trust & Safety analyst queue (confidence={state['confidence_score']:.3f})."]
    }

#3. Compile the state graph
def build_policy_triage_graph(retriever: CachedHybridPolicyRetriever):
    workflow = StateGraph(PolicyTriageState)

    workflow.add_node("ingest_signal", ingest_signal)
    workflow.add_node("retrieve_policy", build_retrieve_policy_node(retriever))
    workflow.add_node("assess_risk", assess_risk)
    workflow.add_node("finalize_auto", finalize_auto)
    workflow.add_node("escalate_human", escalate_human)

    workflow.add_edge(START, "ingest_signal")
    workflow.add_edge("ingest_signal", "retrieve_policy")
    workflow.add_edge("retrieve_policy", "assess_risk")

    workflow.add_conditional_edges(
        "assess_risk",
        confidence_router,
        {
            "auto_execute": "finalize_auto",
            "human_review": "escalate_human"
        },
    )
    workflow.add_edge("finalize_auto", END)
    workflow.add_edge("escalate_human", END)

    return workflow.compile()

#4. Test across 3 routing scenarios
if __name__ == "__main__":
    policies_path = (
        "fintech_hybrid_rag_agent/policies"
        if os.path.exists("fintech_hybrid_rag_agent/policies")
        else "policies"
    )
    chunks = load_and_chunk_policies(policies_path)
    retriever = CachedHybridPolicyRetriever(chunks, cache_maxsize=256)
    app = build_policy_triage_graph(retriever)

    test_cases = [
        {
            "case_id": "CASE-1001",
            "signal_summary": "30-day-old Tier-1 account had an ACH deposit bounce for insufficient funds after buying crypto within 15 minutes.",
            "ml_risk_score": 0.78,
            "metadata": {"ach_return_code": "R01", "account_age_days": 30},
        },
        {
            "case_id": "CASE-1002",
            "signal_summary": "User turned off two-factor authentication from a brand-new phone and wants to cash out immediately.",
            "ml_risk_score": 0.91,
            "metadata": {"new_device": True, "event": "2fa_unbind"},
        },
        {
            "case_id": "CASE-1003",
            "signal_summary": "Employee submitted an international flight and hotel meal receipt exceeding travel meal caps.",
            "ml_risk_score": 0.15,
            "metadata": {"department": "engineering"},
        },
    ]

    for case in test_cases:
        print("=" * 50)
        result = app.invoke(
            {
                **case,
                "audit_trail": [],
            }
        )
        print(f"Case ID        : {result['case_id']}")
        print(f"Route Decision : {result['route_decision'].upper()}")
        print(f"Action / Conf  : {result['recommended_action']} (conf={result['confidence_score']})")
        print(f"Cited Policies : {result['cited_policy_codes']}")
        print(f"Rationale      : {result['rationale']}")
        print("Audit Trail    :")
        for entry in result["audit_trail"]:
            print(f"  - {entry}")