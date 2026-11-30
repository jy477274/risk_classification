# Policy Manual 02: Account Takeover (ATO) & Step-Up Authentication SOP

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
