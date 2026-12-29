# Failed questions per configuration

Read from the saved full-test outputs (k = 4). Checks:
- **Retrieval**: expected page not in the top 4 (77 questions have an expected page).
- **LLM judge**: Claude judged the answer incorrect (all 89 questions).
- **I don't know**: expected "I don't know" but the answer was not exactly that sentence (12 questions).

## Vector search, reranker off, decomposition off
File: `test_full.txt`

**Retrieval failed (13):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q8: Which tool generated the client traffic in the layered TLS 1.3 study?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q26: Which project and funding programme supported the layered TLS study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q47: How can operators keep the server flight below the initial congestion window?
- Q55: Which two cryptocurrencies are in the portfolio study's asset universe?

**LLM judge said no (25):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q8: Which tool generated the client traffic in the layered TLS 1.3 study?
- Q10: How is Glass's delta calculated in the layered TLS study?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q21: What is the client key_share size for MLKEM1024?
- Q26: Which project and funding programme supported the layered TLS study?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q35: What hardware and OpenSSL version were used in the slow and lossy networks study?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q40: What was the median PQ-ML-DSA handshake time on the slow network with the short certificate chain?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q47: How can operators keep the server flight below the initial congestion window?
- Q48: What initial window size would already hold the full ML-DSA flight according to the model?
- Q49: What does the slow and lossy networks study suggest for a migration to post-quantum TLS?
- Q53: What period does the portfolio backtest cover?
- Q55: Which two cryptocurrencies are in the portfolio study's asset universe?
- Q63: What risk-free rate is used in the portfolio study?
- Q72: What were HRP's net volatility and CVaR95?

**"I don't know" failed (0):** none

## Vector search, reranker off, decomposition on
File: `test_full_decompose_norerank.txt`

**Retrieval failed (17):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q8: Which tool generated the client traffic in the layered TLS 1.3 study?
- Q12: Which key exchange groups were compared in the layered TLS study?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q17: What was the median (p50) TCP-to-TLS overhead factor for x25519_MLKEM768?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q26: Which project and funding programme supported the layered TLS study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q35: What hardware and OpenSSL version were used in the slow and lossy networks study?
- Q41: How long did building the ClientHello take for Classical and Hybrid on the normal network in the slow and lossy networks study?
- Q47: How can operators keep the server flight below the initial congestion window?
- Q55: Which two cryptocurrencies are in the portfolio study's asset universe?

**LLM judge said no (29):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q8: Which tool generated the client traffic in the layered TLS 1.3 study?
- Q10: How is Glass's delta calculated in the layered TLS study?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q17: What was the median (p50) TCP-to-TLS overhead factor for x25519_MLKEM768?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q21: What is the client key_share size for MLKEM1024?
- Q26: Which project and funding programme supported the layered TLS study?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q35: What hardware and OpenSSL version were used in the slow and lossy networks study?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q39: How many bytes does PQ-ML-DSA send with the full certificate chain and by how much does this exceed the first window?
- Q40: What was the median PQ-ML-DSA handshake time on the slow network with the short certificate chain?
- Q41: How long did building the ClientHello take for Classical and Hybrid on the normal network in the slow and lossy networks study?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q47: How can operators keep the server flight below the initial congestion window?
- Q48: What initial window size would already hold the full ML-DSA flight according to the model?
- Q49: What does the slow and lossy networks study suggest for a migration to post-quantum TLS?
- Q53: What period does the portfolio backtest cover?
- Q55: Which two cryptocurrencies are in the portfolio study's asset universe?
- Q61: At what rates does the portfolio study tax short- and long-term equity gains?
- Q63: What risk-free rate is used in the portfolio study?
- Q67: Which asset had the lowest return and the largest drawdown?

**"I don't know" failed (0):** none

## Vector search, reranker on, decomposition off
File: `test_full_rerank.txt`

**Retrieval failed (11):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q26: Which project and funding programme supported the layered TLS study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q32: What packet loss was applied in the lossy network condition?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q47: How can operators keep the server flight below the initial congestion window?

**LLM judge said no (20):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q8: Which tool generated the client traffic in the layered TLS 1.3 study?
- Q10: How is Glass's delta calculated in the layered TLS study?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q26: Which project and funding programme supported the layered TLS study?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q40: What was the median PQ-ML-DSA handshake time on the slow network with the short certificate chain?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q47: How can operators keep the server flight below the initial congestion window?
- Q49: What does the slow and lossy networks study suggest for a migration to post-quantum TLS?
- Q55: Which two cryptocurrencies are in the portfolio study's asset universe?
- Q63: What risk-free rate is used in the portfolio study?
- Q69: What were the net total return and Sharpe ratio of XGBoost-MVO at the 15% cap?

**"I don't know" failed (0):** none

## Hybrid search, reranker off, decomposition off
File: `test_full_hybrid_norerank.txt`

**Retrieval failed (15):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q26: Which project and funding programme supported the layered TLS study?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q32: What packet loss was applied in the lossy network condition?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q46: How long does one SLH-DSA-128f signing operation take?
- Q47: How can operators keep the server flight below the initial congestion window?

**LLM judge said no (21):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q2: How many requests were made in the layered TLS 1.3 study per performance test and in total?
- Q6: When did Google Chrome enable hybrid post-quantum key exchange by default?
- Q8: Which tool generated the client traffic in the layered TLS 1.3 study?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q16: How could a TLS library reduce the post-quantum TCP-to-TLS overhead?
- Q18: What share of total end-to-end connection time did the post-quantum cryptographic penalty account for in the layered TLS study?
- Q26: Which project and funding programme supported the layered TLS study?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q31: What are the delay and round-trip time of the slow network in the post-quantum TLS study?
- Q35: What hardware and OpenSSL version were used in the slow and lossy networks study?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q40: What was the median PQ-ML-DSA handshake time on the slow network with the short certificate chain?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q46: How long does one SLH-DSA-128f signing operation take?
- Q47: How can operators keep the server flight below the initial congestion window?
- Q55: Which two cryptocurrencies are in the portfolio study's asset universe?
- Q63: What risk-free rate is used in the portfolio study?
- Q69: What were the net total return and Sharpe ratio of XGBoost-MVO at the 15% cap?
- Q74: Which policy had the smallest loss during the COVID-19 crash?

**"I don't know" failed (1):**
- Q78: What was the median end-to-end latency of pure MLKEM768 in the layered TLS study?

## Hybrid search, reranker on, decomposition off
File: `test_full_hybrid_rerank.txt`

**Retrieval failed (3):**
- Q32: What packet loss was applied in the lossy network condition?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?

**LLM judge said no (10):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q22: Why is the server-side cost of ML-KEM key exchange small in TLS 1.3?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q40: What was the median PQ-ML-DSA handshake time on the slow network with the short certificate chain?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q63: What risk-free rate is used in the portfolio study?
- Q69: What were the net total return and Sharpe ratio of XGBoost-MVO at the 15% cap?

**"I don't know" failed (1):**
- Q78: What was the median end-to-end latency of pure MLKEM768 in the layered TLS study?

## Hybrid search, reranker on, decomposition on
File: `test_full_hybrid_rerank_decompose.txt`

**Retrieval failed (3):**
- Q32: What packet loss was applied in the lossy network condition?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?

**LLM judge said no (11):**
- Q1: Which organizations are the authors of the layered TLS 1.3 performance analysis paper affiliated with?
- Q4: What are the five layers used to decompose HTTP-over-TLS latency in the layered analysis?
- Q14: What was the median TCP-to-TLS delay for x25519 and x25519_MLKEM768 with a 4 KB response?
- Q15: What was the p95 TLS handshake latency of MLKEM512 with a 4 KB response in the layered TLS study?
- Q22: Why is the server-side cost of ML-KEM key exchange small in TLS 1.3?
- Q30: What are the five configurations compared in the slow and lossy networks study?
- Q37: What was the median handshake time for PQ-ML-DSA and PQ-SLH-DSA on the slow network?
- Q40: What was the median PQ-ML-DSA handshake time on the slow network with the short certificate chain?
- Q44: What was the interaction between delay and loss for PQ-SLH-DSA?
- Q63: What risk-free rate is used in the portfolio study?
- Q69: What were the net total return and Sharpe ratio of XGBoost-MVO at the 15% cap?

**"I don't know" failed (1):**
- Q78: What was the median end-to-end latency of pure MLKEM768 in the layered TLS study?

## Vector search, reranker on, decomposition on
Not available: no full test was run for this configuration.

## Hybrid search, reranker off, decomposition on
Not available: no full test was run for this configuration.
