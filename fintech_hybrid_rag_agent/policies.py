from pathlib import Path

POLICIES_DIR = Path("fintech_hybrid_rag_agent/policies")
POLICIES_DIR.mkdir(parents=True, exist_ok=True)

DOCS : dict[str, str] ={
    "01_aml_transaction_monitoring.md": """# Policy Manual 01: Anti-Money Laundering (AML) & Transaction Monitoring

## [POL-AML-101] Currency Transaction Reporting (CTR) & Large Value Thresholds
* **Scope:** All fiat deposits, wire transfers, and stablecoin redemptions settled through company omnibus accounts.
* **Rule:** Any single transaction or aggregated series of settled transactions by the same beneficial owner exceeding **$10,000.00 USD** (or CAD equivalent) within a single UTC calendar day (`00:00–23:59 UTC`) requires mandatory FinCEN CTR / FINTRAC LCTR filing within **15 calendar days**.
* **Automated Action:** Transactions `>= $10,000.00` execute normally if the user holds `Tier-2` or `Tier-3` KYC status, but emit an asynchronous `AML_CTR_QUEUE` event to the compliance ledger.

## [POL-AML-102] Structuring & Smurfing Detection (Split-Transaction Aggregation)
* **Scope:** Retail and commercial accounts executing multiple sub-threshold deposits or withdrawals.
* **Rule:** If an account—or a cluster of accounts sharing a device fingerprint (`device_hash`), funding card BIN+last4, or residential IP subnet (`/24`)—executes **3 or more transactions** individually between **$2,000.00 and $9,999.99 USD** whose rolling **24-hour cumulative sum exceeds $9,500.00 USD**, flag for suspected structuring (`SAR-FORM-111` review).
* **Automated Action:** Place outbound withdrawals on `HOLD_AML_REVIEW` (`SLA: 4 hours`) and freeze linked P2P transfer privileges until a Level-2 AML Investigator clears the cluster.

## [POL-AML-103] Travel Rule & Virtual Asset Service Provider (VASP) Attribution
* **Scope:** Outbound on-chain cryptocurrency withdrawals (`BTC`, `ETH`, `USDC`, `USDT` on ERC-20, TRC-20, and Solana).
* **Rule:** Pursuant to FATF Recommendation 16 and FinCEN Travel Rule guidelines, any outbound crypto transfer valued at **$3,000.00 USD or greater** (or **$1,000.00 CAD** for Canadian-domiciled users) requires verified originator and beneficiary VASP metadata (legal name, account/wallet identifier, and beneficiary jurisdiction) prior to broadcast.
* **Self-Hosted Wallet Exception:** Withdrawals to unhosted/self-custody wallets `>= $3,000.00 USD` require cryptographic signature proof of wallet ownership (`Satoshi test` micro-deposit or EIP-4361 Sign-In with Ethereum message) before release.

## [POL-AML-104] Rapid Fiat-to-Crypto Pass-Through Velocity
* **Scope:** Newly funded fiat balances converted to transferable digital assets.
* **Rule:** Accounts that deposit fiat via ACH, Interac e-Transfer, or debit card and convert **> 85% of the deposited value** into privacy-adjacent assets or cross-chain bridges within **30 minutes** of settlement trigger `RULE_RAPID_PASSTHROUGH`.
* **Automated Action:** Enforce a mandatory **24-hour withdrawal escrow hold** on the converted crypto balance if the account age is under **60 days**.

## [POL-AML-105] High-Risk On-Chain Mixer & Darknet Exposure
* **Scope:** All inbound and outbound blockchain addresses screened via KYT (Know-Your-Transaction) graph analytics.
* **Rule:** Direct (1-hop) exposure to sanctioned mixers (e.g., Tornado Cash pools), darknet marketplaces, or ransomware clusters (`KYT_RISK_SCORE >= 85`) results in immediate asset quarantine. Indirect (2-to-3 hop) exposure `>= 15%` of transaction value triggers Enhanced Due Diligence (EDD).
* **Automated Action:** Block outbound broadcast (`DECISION: BLOCK`), quarantine inbound funds in a segregated suspense wallet, and file a Suspicious Activity Report (`SAR`) within **5 business days**.

## [POL-AML-106] Peer-to-Peer (P2P) Circular Wash Trading & Mule Rings
* **Scope:** Internal off-chain P2P transfers and OTC escrow trades.
* **Rule:** Any closed-loop transfer graph (`A -> B -> C -> A`) occurring within **72 hours** where net value retained by intermediate nodes is `< 2%` indicates mule layering or promotional rebate farming.
* **Automated Action:** Suspend P2P marketplace access for all nodes in the cycle and revoke promotional fee rebates.
""",

    "02_ato_account_security_sop.md": """# Policy Manual 02: Account Takeover (ATO) & Step-Up Authentication SOP

## [POL-ATO-201] Risk-Tiered Step-Up Authentication Matrix
* **Scope:** Login sessions, API key creation, and sensitive account mutations.
* **Rule:** Dynamic authentication step-up is governed by the real-time ATO risk score (`ato_score` in `[0.0, 1.0]`):
  * `ato_score < 0.25`: Allow passive session with valid device token (`TTL: 7 days`).
  * `0.25 <= ato_score < 0.65`: Require single-factor challenge (`TOTP` or `FIDO2/WebAuthn` passkey).
  * `ato_score >= 0.65`: Require **phishing-resistant MFA** (`FIDO2/WebAuthn` hardware key or biometric passkey) plus email confirmation link; **SMS-OTP is strictly prohibited** for scores `>= 0.65` due to SIM-swap vulnerability.

## [POL-ATO-202] Credential Stuffing & Distributed Brute-Force Mitigation
* **Scope:** Public authentication endpoints (`/v1/auth/login`, `/v1/auth/token`).
* **Rule:** Any single Autonomous System Number (`ASN`) or `/24` IP block generating **> 50 failed login attempts** across **10 or more distinct user accounts** within a rolling **5-minute window** with a credential-stuffing ratio `> 80%` triggers automated edge rate-limiting and CAPTCHA challenge escalation.
* **Account-Level Lockout:** After **5 consecutive failed password attempts** on a single account, lock password login for **15 minutes** and require email challenge on next valid login.

## [POL-ATO-203] Impossible Travel & Session Hijacking (AitM / Infostealer Defense)
* **Scope:** Active authenticated sessions (`session_id`) across web and mobile clients.
* **Rule:** If an active session token is presented from two geolocations requiring travel speed **> 800 km/h** (excluding known corporate VPN exit nodes) OR if `TLS JA4` fingerprint and `User-Agent` OS family change mid-session (`COOKIE_REPLAY_DETECTED`), immediately revoke the active refresh token and all child access tokens.
* **Automated Action:** Force global logout across all devices and display `ERR_SESSION_INVALIDATED_SECURITY`.

## [POL-ATO-204] Post-Security-Mutation Withdrawal Cooldown (72-Hour Lock)
* **Scope:** Outbound fiat withdrawals, crypto transfers, and P2P sends following credential or 2FA resets.
* **Rule:** Any account that performs a **password reset**, **2FA/TOTP unbinding**, **phone number change**, or **passkey deletion** from an unrecognized device (`is_new_device = True`) is subject to an unconditional **72-hour outbound withdrawal freeze**.
* **Fast-Track Override:** Users may shorten the 72-hour freeze to **4 hours** only by completing live **3D biometric liveness verification** matched against their on-file KYC government ID photo.

## [POL-ATO-205] Programmatic API Key Privilege & IP Whitelisting
* **Scope:** REST and WebSocket trading/withdrawal API keys (`API_KEY_MGMT`).
* **Rule:** Newly generated API keys default to `READ_ONLY` scope. Enabling `WITHDRAW` permission on an API key requires:
  1. `FIDO2/WebAuthn` or `TOTP` verification at creation time.
  2. Explicit CIDR IP allowlisting (`max 20 IPs`). Unwhitelisted API keys with `WITHDRAW` scope automatically expire after **14 days** of inactivity.

## [POL-ATO-206] Sim-Swap & Carrier Port-Out Detection
* **Scope:** Accounts still enrolled in legacy `SMS-OTP` recovery.
* **Rule:** Prior to dispatching an `SMS-OTP` for high-risk actions, query the telecom carrier HLR/porting API. If `last_sim_change_hours < 48`, block SMS delivery, suppress SMS-based password recovery, and route the user to biometric video verification (`QUEUE_ATO_MANUAL`).
""",

    "03_chargeback_merchant_risk.md": """# Policy Manual 03: Payment Fraud, Chargebacks & Merchant Risk Policy

## [POL-PAY-301] Card Testing & Microtransaction Probe Velocity
* **Scope:** Credit/debit card authorization attempts (`$0.00` zero-auth, `$0.01` to `$10.00` micro-charges).
* **Rule:** Card testing attacks frequently probe stolen PANs using low-value authorizations before executing high-ticket purchases. Trigger `RULE_CARD_TESTING` if:
  * A single account attempts **>= 4 distinct card BINs** within **1 hour**, OR
  * A single card fingerprint incurs **>= 3 microtransactions (`<= $10.00`)** within **10 minutes**, OR
  * Issuer decline rate (`Do Not Honor` `05`, `Invalid CVV` `N7`) exceeds **40%** across `>= 10` attempts from the same device.
* **Automated Action:** Block subsequent card linking for **24 hours** and route any borderline transaction (`0.50 <= fraud_score <= 0.75` and `Amount <= $10.00`) to `STEP_UP_REVIEW` (3DS2 challenge) rather than hard-blocking legitimate micro-purchases.

## [POL-PAY-302] Prohibited & Restricted Merchant Category Codes (MCC)
* **Scope:** Acquiring, corporate card issuance, and payment gateway settlement.
* **Rule:** Transactions and merchant onboarding are governed by strict MCC restrictions:
  * **Hard Prohibited (Auto-Decline):** `MCC 7995` (Online Gambling/Betting), `MCC 5967` (Direct Marketing - Inbound Teleservices), `MCC 7273` (Dating/Escort Services), and `MCC 5122` (Unlicensed Pharmaceuticals).
  * **Restricted / Enhanced Approval Required:** `MCC 6051` (Non-Financial Institutions - Foreign Currency, Non-Fiat Currency / Quasi-Cash) and `MCC 4829` (Wire Transfer Money Orders) require `Tier-3` KYC and a rolling 30-day spend cap of **$15,000.00 USD** unless exempted by Risk Governance.

## [POL-PAY-303] Visa Dispute Monitoring Program (VDMP) & Mastercard ECM Thresholds
* **Scope:** All sub-merchants and platform payment facilitators.
* **Rule:** Sub-merchants must maintain monthly chargeback-to-transaction ratios below card network early-warning thresholds:
  * **Warning Tier (`0.65%` ratio AND `>= 75` disputes/month):** Issue formal remediation notice; require 3D Secure 2.0 (`3DS2`) on all transactions `> $50.00`.
  * **Excessive Tier / Visa VDMP (`0.90%` ratio AND `>= 100` disputes/month):** Impose a **10% rolling reserve** (`180-day` hold) on daily settlement payouts and suspend instant payout eligibility.
  * **Termination Tier (`>= 1.50%` ratio for 2 consecutive months):** Offboard merchant immediately and report to Mastercard MATCH / VMAS list.

## [POL-PAY-304] Chargeback Representment & Evidence Submission SLA
* **Scope:** Incoming retrieval requests and first-chargeback notifications (`Reason Code 10.4` Fraud - Card Absent, `13.1` Merchandise/Services Not Received).
* **Rule:** Operations analysts must compile and submit representment evidence packets within **10 calendar days** of dispute receipt (or **5 calendar days** for Amex/Discover).
* **Compelling Evidence 3.0 (`CE 3.0`) Standard:** For Visa `10.4` disputes, automatically attach at least **two prior undisputed transactions** older than **120 days** sharing the same `device_id` and `ip_address` as the disputed charge to shift liability back to the issuing bank.

## [POL-PAY-305] First-Party Fraud ("Friendly Fraud") & Refund Abuse
* **Scope:** Retail accounts disputing settled, delivered digital goods or completed crypto purchases.
* **Rule:** Any user who files a chargeback on a transaction where `3DS2` liability shift succeeded (`ECI 05` / `02`) and server logs confirm IP/device continuity from onboarding is classified as `FIRST_PARTY_ABUSE`.
* **Automated Action:** Permanently restrict fiat card deposits (`PAYMENT_METHOD_BAN`), deduct the disputed principal plus **$25.00 dispute fee** from any remaining platform balance, and submit `CE 3.0` representment.

## [POL-PAY-306] ACH / Interac Return & Insufficient Funds (NSF) Controls
* **Scope:** Bank-to-bank pull deposits (`ACH`, `EFT`, `Interac`).
* **Rule:** Instant purchasing power on un-cleared ACH deposits is capped at **$1,000.00 USD** for accounts `< 90` days old. If an ACH pull returns with `R01` (Insufficient Funds) or `R10` (Customer Advises Not Authorized), revoke instant-deposit privileges for **180 days** (`R01`) or permanently (`R10`).
""",

    "04_sanctions_onboarding_kyc.md": """# Policy Manual 04: KYC Tiers, Sanctions Screening & Onboarding Policy

## [POL-KYC-401] Customer Due Diligence (CDD) Verification Tiers & Limits
* **Scope:** All individual retail users at onboarding and limit-upgrade requests.
* **Rule:** Transaction velocity limits are strictly bound to verified KYC tier:
  * **Tier-0 (Unverified Email Only):** `$0` fiat deposit, `$0` withdrawal, read-only market access.
  * **Tier-1 (Basic CDD — Full Name, DOB, Residential Address, SSN/SIN last-4):** Up to **$2,000.00 USD/month** cumulative deposit/withdrawal; lifetime cap **$10,000.00 USD**.
  * **Tier-2 (Full KYC — Government Photo ID + Active Biometric Liveness + Address Verification):** Up to **$25,000.00 USD/day** and **$100,000.00 USD/month**.
  * **Tier-3 (Enhanced Due Diligence — Source of Funds / Wealth Documentation + Tax Return or Bank Statement):** Up to **$250,000.00 USD/day**; required for `MCC 6051` quasi-cash exemptions.

## [POL-KYC-402] OFAC, UN, EU & Canadian Sanctions List Screening
* **Scope:** All users at onboarding, daily batch re-screening (`02:00 UTC`), and counterparty payment screening.
* **Rule:** Screen legal names, aliases, DOBs, and wallet addresses against **OFAC SDN**, **UN Security Council**, **EU Consolidated**, and **Canadian SEMA** sanctions lists using Jaro-Winkler + phonetic fuzzy matching:
  * **Exact / High-Confidence Match (`match_score >= 0.95` + DOB/country match):** Auto-block onboarding or freeze existing account immediately (`SANCTIONS_TRUE_HIT`); escalate to BSA Officer within **2 hours** for OFAC blocking report (`10-business-day` statutory window).
  * **Potential Fuzzy Match (`0.85 <= match_score < 0.95`):** Place account in `PENDING_COMPLIANCE_CLEARANCE` (`SLA: 24 hours`). Analysts must verify middle names, national ID numbers, and nationality before clearing false positives.

## [POL-KYC-403] Prohibited Jurisdictions & IP/GPS Geolocation Evasion
* **Scope:** All web, mobile, and API traffic.
* **Rule:** Service is strictly prohibited for residents of or connections originating from comprehensively sanctioned jurisdictions: **North Korea (KP), Iran (IR), Syria (SY), Cuba (CU), and the Crimea, Donetsk, and Luhansk regions**.
* **Proxy / VPN Evasion Control:** If a user's `IP_COUNTRY` resolves to a prohibited jurisdiction OR if GPS/timezone/SIM MCC conflicts with a non-sanctioned IP (`VPN_GEO_MISMATCH`), block transaction execution (`ERR_GEO_RESTRICTED`) and require fresh proof-of-address documentation dated within **90 days**.

## [POL-KYC-404] Politically Exposed Persons (PEP) & Adverse Media Escalation
* **Scope:** Domestic and foreign PEPs, Heads of International Organizations (HIOs), and close associates/family members.
* **Rule:** Any applicant matching a `Tier-1 PEP` or `Tier-2 PEP` watchlist entry (`confidence >= 0.88`) or exhibiting verified adverse media involving financial crime, bribery, or fraud cannot be auto-approved.
* **Approval Requirement:** Requires mandatory `Tier-3` Source of Wealth (SoW) verification and written sign-off from both the **Head of Compliance** and **Chief Risk Officer (CRO)** prior to account activation.

## [POL-KYC-405] Synthetic Identity & Document Tampering Detection
* **Scope:** Government ID OCR, NFC chip read, and biometric liveness checks during `Tier-2` onboarding.
* **Rule:** Reject onboarding applications (`DOC_TAMPER_REJECT`) if automated forensics detect:
  1. Photoshop/EXIF editing metadata or screen-moire recapture artifacts (`SCREEN_REPLAY_SCORE > 0.70`),
  2. Facial embedding cosine similarity `< 0.82` between the ID portrait and the live selfie frame, OR
  3. Credit bureau / identity graph signals indicating a **thin-file SSN/SIN issued after 2011** paired with an applicant age `> 30` (`SYNTHETIC_ID_ALERT`).

## [POL-KYC-406] Beneficial Ownership (UBO) & Corporate KYB Standards
* **Scope:** Institutional, merchant, and corporate entity onboarding (`KYB`).
* **Rule:** Pursuant to FinCEN CDD Final Rule requirements, corporate applicants must disclose and verify `Tier-2` KYC identity for **every natural person owning or controlling `>= 25%` equity** (Ultimate Beneficial Owners) plus at least **one Control Person** (CEO, CFO, or Managing Member). Entities utilizing bearer shares or anonymous shell structures in non-cooperative jurisdictions are auto-declined.
"""
}

for filename, content in DOCS.items():
    filepath = POLICIES_DIR / filename
    filepath.write_text(content.strip() + '\n', encoding="utf-8")
    print(f"Wrote {filepath} ({len(content.splitlines())} lines)")