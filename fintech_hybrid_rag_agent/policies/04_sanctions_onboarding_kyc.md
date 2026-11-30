# Policy Manual 04: KYC Tiers, Sanctions Screening & Onboarding Policy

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
