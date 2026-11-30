# Policy Manual 01: Anti-Money Laundering (AML) & Transaction Monitoring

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
