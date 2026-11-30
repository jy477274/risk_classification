# Policy Manual 03: Payment Fraud, Chargebacks & Merchant Risk Policy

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
