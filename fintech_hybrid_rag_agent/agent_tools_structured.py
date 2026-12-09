import json
import os
import random
import time
from typing import Annotated, Optional, TypedDict, Literal, Callable, TypeVar

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, ValidationError

from benchmark_latency_cache import CachedHybridPolicyRetriever
from hybrid_retriever import load_and_chunk_policies

T = TypeVar("T")

#1. Strict pydantic output schema
class TriageDisposition(BaseModel):
    decision: Literal[
        "APPROVE",
        "STEP_UP_MFA",
        "HOLD_AML_REVIEW",
        "BLOCK",
        "ESCALATE_MANUAL",
    ] = Field(
        description="Final compliance disposition grounded in retrieved policies and user history."
    )
    severity: Literal["low", "medium", "high"] = Field(
        description="Operational risk severity ('high' forces human_review_queue regardless of confidence)."
    )
    policy_violated: Optional[str] = Field(
        default = None,
        description="Primary violated policy code (e.g., 'POL-ATO-204'), or None if no policy applies/Approved."
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Agent confidence score between 0.0 and 1.0 based on policy match strength and telemetry clarity."
    )
    reasoning_citations: list[str] = Field(
        default_factory=list,
        description="List of specific policy codes and feature-store signals supporting the decision (e.g., ['POL-ATO-204: 2FA unbound from new device'])."
    )

#2. Simulated feature store and agent tools
MOCK_FEATURE_STORE: dict[str, dict] = {
    "usr_8841": {
        "user_id": "usr_8841",
        "kyc_tier": "Tier-1",
        "account_age_days": 30,
        "2fa_unbound_hours_ago": None,
        "new_device_login": False,
        "ach_returns_90d": [{"code": "R01", "amount_usd": 1800.0, "days_ago": 1}],
        "fiat_to_crypto_minutes": 12,
        "rolling_30d_volume_usd": 1950.0,
        "prior_chargebacks": 0,
    },
    "usr_3092": {
        "user_id": "usr_3092",
        "kyc_tier": "Tier-2",
        "account_age_days": 410,
        "2fa_unbound_hours_ago": 0.4,
        "new_device_login": True,
        "last_sim_change_hours": 96,
        "pending_withdrawal_usd": 6200.0,
        "prior_chargebacks": 0,
    },
    "usr_9910": {
        "user_id": "usr_9910",
        "kyc_tier": "Tier-3",
        "account_age_days": 920,
        "2fa_unbound_hours_ago": None,
        "new_device_login": False,
        "ach_returns_90d": [],
        "rolling_30d_volume_usd": 1200.0,
        "prior_chargebacks": 0,
    },
    "usr_4410": {
        "user_id": "usr_4410",
        "kyc_tier": "Tier-2",
        "account_age_days": 180,
        "2fa_unbound_hours_ago": None,
        "new_device_login": True,
        "pending_withdrawal_usd": 950.0,
        "prior_chargebacks": 0,
    },
}

def build_agent_tools(retriever: CachedHybridPolicyRetriever):
    #Creates langchain @tool callables bound to Hybrid RAG retriever

    @tool(
        "lookup_policy_docs",
        description=(
            "Search internal FinTech AML, ATO, Payments, and KYC compliance policies. "
            "Always call this tool to verify exact policy codes, thresholds, and required actions "
            "before making any compliance decision."
        ),
    )
    def lookup_policy_docs(query: str) -> str:
        #Search internal policies. Always called to verify exact policies and information before making a decision
        hits = retriever.search_reranked(
            query=query,
            recall_k=10,
            final_top_k=3,
            score_threshold=-6.5,
            min_fallback_threshold=-7.2
        )
        if not hits:
            return json.dumps(
                {
                    "status": "NO_RELEVANT_POLICY_FOUND",
                    "results": [],
                    "instruction": "No policy exceeded the relevance threshold. Do NOT invent a policy code; set policy_violated=None and escalate.",
                }
            )

        results = [
            {
                "policy_code": chunk.policy_code,
                "section_title": chunk.section_title,
                "rerank_logit": round(score, 4),
                "policy_text": chunk.text
            }
            for chunk, score in hits
        ]

        return json.dumps({"status": "MATCHES_FOUND", "results": results}, indent=2)

    @tool(
        "check_user_history_mock",
        description=(
            "Query the real-time Trust & Safety feature store for a user's historical telemetry, "
            "including KYC tier, account age, recent 2FA/device changes, ACH return codes, and velocity."
        ),
    )
    #query real-time feature store for user's historical telemetry including KYC tier, account age, etc.
    def check_user_history_mock(user_id: str) -> str:
        profile = MOCK_FEATURE_STORE.get(user_id)
        if not profile:
            return json.dumps({"status": "USER_NOT_FOUND", "user_id": user_id})
        return json.dumps({"status": "OK", "features": profile}, indent=2)

    #return tool results
    return [lookup_policy_docs, check_user_history_mock]

#Exponential backoff and deterministic rule-based fallback
class LLMResilienceError(RuntimeError):
    """Raised when LLM calls exhaust retries due to timeout, API failure, or invalid schema."""

def invoke_with_exponential_backoff(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay: float = 0.4,
    max_delay: float = 4.0,
) -> T:
    """Executes an LLM/schema call with capped exponential backoff + jitter."""
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except (TimeoutError, ConnectionError, ValidationError, ValueError, RuntimeError, Exception) as exc:
            last_err = exc
            if attempt == max_retries:
                break
            sleep_s = min(max_delay, base_delay * (2 ** (attempt - 1))) + random.uniform(0.0, 0.15)
            time.sleep(sleep_s)
    raise LLMResilienceError(
        f"LLM invocation failed after {max_retries} attempts: {type(last_err).__name__}: {last_err}"
    ) from last_err


def deterministic_rule_fallback(ml_risk_score: float, messages: list[AnyMessage], fallback_reason: str,) -> TriageDisposition:
    #deterministic policy + feature-store rule engine used when LLM times out, fails schema validation, or runs in offline mode
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    policy_payload: dict = {}
    history_payload: dict = {}

    for tm in tool_msgs:
        parsed = json.loads(tm.content)
        if "results" in parsed:
            policy_payload = parsed
        elif "features" in parsed:
            history_payload = parsed.get("features", {})

    policies = policy_payload.get("results", [])
    if not policies:
        return TriageDisposition(
            decision="ESCALATE_MANUAL",
            severity="medium",
            policy_violated=None,
            confidence_score=0.25,
            reasoning_citations=[
                "Hybrid RAG retriever abstained (no policy above -6.5 logit cutoff); escalated to prevent hallucination.",
                f"Engine: {fallback_reason}",
            ],
        )

    top_pol = policies[0]
    top_code = top_pol["policy_code"]
    top_logit = top_pol["rerank_logit"]
    conf = round(min(max((top_logit + 7.2) / 9.2, 0.45), 0.96), 3)

    # Determine severity and action from calibrated ML risk score + feature telemetry
    unbound_hrs = history_payload.get("2fa_unbound_hours_ago")
    if ml_risk_score >= 0.85 or (unbound_hrs is not None and unbound_hrs <= 24):
        decision = "BLOCK"
        severity: Literal["low", "medium", "high"] = "high"
    elif ml_risk_score >= 0.65:
        decision = "HOLD_AML_REVIEW"
        severity = "medium"
    elif ml_risk_score >= 0.40:
        decision = "STEP_UP_MFA"
        severity = "low"
    else:
        decision = "APPROVE"
        severity = "low"

    citations = [
        f"{p['policy_code']} ({p['section_title']}, logit={p['rerank_logit']})"
        for p in policies
    ]
    if history_payload:
        citations.append(
            f"FeatureStore[{history_payload.get('user_id')}]: tier={history_payload.get('kyc_tier')}, "
            f"age={history_payload.get('account_age_days')}d, 2fa_unbound_hrs={unbound_hrs}"
        )
    citations.append(f"Engine: {fallback_reason}")

    return TriageDisposition(
        decision=decision,
        severity=severity,
        policy_violated=top_code if decision != "APPROVE" else None,
        confidence_score=conf,
        reasoning_citations=citations,
    )
    

#3. Graph State & Nodes
class AgentInvestigationState(TypedDict):
    case_id: str
    user_id: str
    alert_summary: str
    ml_risk_score: float
    messages: Annotated[list[AnyMessage], add_messages]
    disposition: Optional[TriageDisposition]
    route_decision: Optional[Literal["auto_enforce", "human_review_queue"]]
    fallback_triggered: bool
    human_reviewer_notes: Optional[str]

SYSTEM_PROMPT = """You are a Senior Trust & Safety Compliance Investigator at a FinTech platform.
For every incoming risk alert:
1. Call `check_user_history_mock` using the user_id to inspect KYC tier, account age, 2FA/device status, and ACH/velocity history.
2. Call `lookup_policy_docs` with a specific compliance query to retrieve the applicable internal policy rules.
3. Never invent or guess policy codes. If `lookup_policy_docs` returns NO_RELEVANT_POLICY_FOUND, recommend ESCALATE_MANUAL with policy_violated=None and low confidence.
"""

def build_resilient_triage_graph(
        retriever: CachedHybridPolicyRetriever, 
        use_live_llm: bool = True,
        simulate_llm_failure: bool = False,
        enable_hitl_interrupt: bool = False):
    
    #initialize the tool node
    tools = build_agent_tools(retriever)
    tool_node = ToolNode(tools)

    has_api_key = bool(os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL"))
    live_mode = use_live_llm and has_api_key

    if live_mode:
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        base_llm = ChatOpenAI(model=model_name, temperature=0)
        llm_with_tools = base_llm.bind_tools(tools)
        structured_llm = base_llm.with_structured_output(TriageDisposition)

    #Call LLM (or local deterministic fallback) to decide which tools to invoke
    def investigator_agent(state: AgentInvestigationState) -> dict:
        messages = state["messages"]
        if not messages:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Investogate Case {state['case_id']} for user_id='{state['user_id']}'. "
                        f"ML Risk Score: {state['ml_risk_score']:.2f}. "
                        f"Alert Summary: {state['alert_summary']}"
                    )
                ),
            ]

        has_tool_outputs = any(isinstance(m, ToolMessage) for m in messages)

        if live_mode:
            try:
                def _call_llm():
                    if simulate_llm_failure:
                        raise TimeoutError("Simulated upstream LLM gateway timeout (504).")
                    return llm_with_tools.invoke(messages)

                response = invoke_with_exponential_backoff(_call_llm, max_retries=3, base_delay=0.2)
                return {
                    "messages": [response] if state['messages'] else messages + [response],
                    "fallback_triggered": state.get('fallback_triggered', False),
                }
            except LLMResilienceError:
                #fall through to deterministic tool dispatch
                pass

        #deterministic local simulation when no openai key is configured
        if not has_tool_outputs:
            simulated_call = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"call_hist_{state['case_id']}",
                        "name": "check_user_history_mock",
                        "args": {"user_id": state["user_id"]},
                    },
                    {
                        "id": f"call_pol_{state['case_id']}",
                        "name": "lookup_policy_docs",
                        "args": {"query": state["alert_summary"]},
                    },
                ],
            )
            return {"messages": messages + [simulated_call],
                    "fallback_triggered": live_mode or simulate_llm_failure}

        return {
            "messages": [
                AIMessage(content="Evidence gathered from feature store and compliance policy index.")
            ],
            "fallback_triggered": state.get("fallback_triggered", False),
        }

    def should_continue_tools(state: AgentInvestigationState) -> Literal["tools", "synthesize"]:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
            return "tools"
        return "synthesize"

    def structured_synthesizer(state: AgentInvestigationState) -> dict:
        """Synthesizes strict TriageDisposition with exponential backoff + deterministic fallback."""
        if live_mode and not state.get("fallback_triggered", False):
            synthesis_prompt = state["messages"] + [
                HumanMessage(
                    content="Synthesize all tool findings into the final TriageDisposition structured output."
                )
            ]
            try:
                def _call_structured():
                    if simulate_llm_failure:
                        raise ValidationError.from_exception_data(
                            "TriageDisposition", []
                        )
                    disp = structured_llm.invoke(synthesis_prompt)
                    if not isinstance(disp, TriageDisposition):
                        disp = TriageDisposition.model_validate(disp)
                    return disp

                disposition = invoke_with_exponential_backoff(
                    _call_structured, max_retries=3, base_delay=0.2
                )
                return {"disposition": disposition, "fallback_triggered": False}
            except LLMResilienceError as err:
                disposition = deterministic_rule_fallback(
                    ml_risk_score=state["ml_risk_score"],
                    messages=state["messages"],
                    fallback_reason=f"Deterministic fallback activated ({err})",
                )
                return {"disposition": disposition, "fallback_triggered": True}

        reason = (
            "Deterministic fallback activated after simulated LLM timeout/validation failure"
            if simulate_llm_failure
            else "Deterministic local rule synthesizer"
        )
        disposition = deterministic_rule_fallback(
            ml_risk_score=state["ml_risk_score"],
            messages=state["messages"],
            fallback_reason=reason,
        )
        return {
            "disposition": disposition,
            "fallback_triggered": simulate_llm_failure,
        }

    def confidence_and_severity_router(state: AgentInvestigationState) -> Literal["auto_enforce", "human_review_queue"]:
        disp = state["disposition"]
        if disp is None:
            return "human_review_queue"
        if disp.confidence_score < 0.80 or disp.severity == 'high':
            return "human_review_queue"
        return "auto_enforce"

    def auto_enforce(state: AgentInvestigationState) -> dict:
        return {"route_decision": "auto_enforce"}

    def human_review_queue(state: AgentInvestigationState) -> dict:
        disp = state['disposition']
        reasons = []
        if disp and disp.confidence_score < 0.80:
            reasons.append(f"confidence={disp.confidence_score:.2f} < 0.80")
        if disp and disp.severity == 'high':
            reasons.append("severity == 'high'")
        note = state.get("human_reviewer_notes") or f"Queued for Trust & Safety analyst ({', '. join(reasons)})"
        return {
            "route_decision": "human_review_queue",
            "human_reviewer_notes": note,
        }

    #build graph
    workflow = StateGraph(AgentInvestigationState)
    workflow.add_node("investigator_agent", investigator_agent)
    workflow.add_node("tools", tool_node)
    workflow.add_node("synthesize", structured_synthesizer)
    workflow.add_node("auto_enforce", auto_enforce)
    workflow.add_node("human_review_queue", human_review_queue)

    workflow.add_edge(START, "investigator_agent")
    workflow.add_conditional_edges(
        "investigator_agent",
        should_continue_tools,
        {"tools": "tools", "synthesize": "synthesize"},
    )
    workflow.add_edge("tools", "investigator_agent")
    workflow.add_conditional_edges(
        "synthesize",
        confidence_and_severity_router,
        {
            "auto_enforce": "auto_enforce",
            "human_review_queue": "human_review_queue",
        },
    )
    workflow.add_edge("auto_enforce", END)
    workflow.add_edge("human_review_queue", END)

    checkpointer = MemorySaver() if enable_hitl_interrupt else None
    interrupt_nodes = ["human_review_queue"] if enable_hitl_interrupt else None
    return workflow.compile(checkpointer=checkpointer, interrupt_before=interrupt_nodes)

#4. Verification of code
if __name__ == "__main__":
    policies_path = (
        "fintech_hybrid_rag_agent/policies"
        if os.path.exists("fintech_hybrid_rag_agent/policies")
        else "policies"
    )
    chunks = load_and_chunk_policies(policies_path)
    retriever = CachedHybridPolicyRetriever(chunks, cache_maxsize=256)

    # 1. Standard Graph (tests Sprint 3 routing: auto_enforce vs. human_review_queue)
    agent = build_resilient_triage_graph(retriever, use_live_llm=True)

    cases = [
        {
            "case_id": "CASE-3001",
            "user_id": "usr_8841",
            "alert_summary": "30-day-old Tier-1 account had an ACH deposit bounce for insufficient funds after buying crypto within 15 minutes.",
            "ml_risk_score": 0.79,
        },
        {
            "case_id": "CASE-3002",
            "user_id": "usr_3092",
            "alert_summary": "User turned off two-factor authentication from a brand-new phone and wants to cash out immediately.",
            "ml_risk_score": 0.92,
        },
        {
            "case_id": "CASE-3003",
            "user_id": "usr_9910",
            "alert_summary": "Employee submitted an international flight and hotel meal receipt exceeding travel meal caps.",
            "ml_risk_score": 0.12,
        },
    ]

    print("\n=== CONDITIONAL ROUTING & HITL ESCALATION ===")
    for c in cases:
        print("=" * 50)
        out = agent.invoke(
            {
                **c,
                "messages": [],
                "disposition": None,
                "route_decision": None,
                "fallback_triggered": False,
                "human_reviewer_notes": None,
            }
        )
        disp: TriageDisposition = out["disposition"]
        print(f"Case ID      : {out['case_id']} | Route: {out['route_decision'].upper()}")
        if out["human_reviewer_notes"]:
            print(f"HITL Queue   : {out['human_reviewer_notes']}")
        print(disp.model_dump_json(indent=2))

    # 2. Sprint 4 Resilience Test: Simulated LLM API Timeout / Schema Failure -> Backoff + Fallback
    print("\n=== EXPONENTIAL BACKOFF & DETERMINISTIC FALLBACK TEST ===")
    resilient_agent = build_resilient_triage_graph(
        retriever, use_live_llm=True, simulate_llm_failure=True
    )
    t0 = time.perf_counter()
    failover_out = resilient_agent.invoke(
        {
            "case_id": "CASE-4001-FAILOVER",
            "user_id": "usr_3092",
            "alert_summary": "User turned off two-factor authentication from a brand-new phone and wants to cash out immediately.",
            "ml_risk_score": 0.92,
            "messages": [],
            "disposition": None,
            "route_decision": None,
            "fallback_triggered": False,
            "human_reviewer_notes": None,
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"Failover Completed in {elapsed_ms:.1f} ms | fallback_triggered={failover_out['fallback_triggered']}")
    print(f"Route: {failover_out['route_decision'].upper()} | {failover_out['human_reviewer_notes']}")
    print(failover_out["disposition"].model_dump_json(indent=2))