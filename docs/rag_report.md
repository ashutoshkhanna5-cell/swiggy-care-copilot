# RAG Report (Part D)

## Chunking
- Section chunker: 12 chunks, one per policy P01 to P12, each keeping its policy ID.
- Fixed-size chunker: 15 chunks of 200 characters.

Three fixed-size chunks that begin or end in the middle of a word or sentence:

- F001: "# Care Policy Handbook

## P01 - Late Delivery Compensation
When an order arrive...et credit. When it arrives 60 minutes or"
- F201: " more after the promised ETA, the credit is 100 INR. Credits are added automatic...ved refunds go back to the original paym"
- F401: "ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, a...d is approved, not when the order was pl"

Cutting in the middle of a word or sentence breaks meaning because the chunk loses the start or end of the rule. A number or condition can be separated from the sentence it belongs to, so retrieval can return a fragment that does not answer the question.

## Embeddings and similarity
Both chunk sets were embedded with all-MiniLM-L6-v2. Section matrix shape: (12, 384), fixed matrix shape: (15, 384), both 384 columns asserted in code.
cosine_sim was checked against sklearn cosine_similarity on 24 vector pairs. Largest absolute difference: 1.43e-07.

Section store saved to data/processed/policy_store.json with chunk ID, text and vector for every entry. retrieve returns top k sorted by descending cosine score.

## Retrieval evaluation

|   # | question                                                              | correct   | semantic_top1   | fixed_top1   | keyword_top1   |
|----:|:----------------------------------------------------------------------|:----------|:----------------|:-------------|:---------------|
|   1 | My food reached after an hour, do I get anything for the wait?        | P01       | P04             | P03          | P04            |
|   2 | How long until the money is back in my bank account after cancelling? | P02       | P02             | P02          | P02            |
|   3 | They forgot to include my raita                                       | P03       | P03             | P02          | P01            |
|   4 | The biryani was stone cold and soggy when it arrived                  | P04       | P04             | P03          | P04            |
|   5 | Amount debited from my UPI but the order did not go through           | P05       | P05             | P04          | P02            |
|   6 | Can I pay by cash for a 3000 rupee order?                             | P06       | P06             | P06          | P02            |
|   7 | I changed my mind right after placing the order, any charge?          | P07       | P07             | P07          | P07            |
|   8 | Can I use two coupons together?                                       | P08       | P08             | P07          | P06            |
|   9 | I got a new SIM and need to update my registered number               | P09       | P09             | P08          | P09            |
|  10 | The app freezes whenever I open the cart                              | P10       | P10             | P10          | P02            |
|  11 | Do Gold members pay delivery fee on small orders?                     | P11       | P11             | P06          | P11            |
|  12 | Nobody solved my issue for three days, who do I talk to?              | P12       | P03             | P12          | P12            |

- Semantic section chunks: hit@1 10/12 (83.3 percent), hit@3 11/12 (91.7 percent)
- Semantic fixed-size chunks: hit@1 5/12 (41.7 percent), hit@3 8/12 (66.7 percent)
- Keyword baseline: hit@1 6/12 (50.0 percent), hit@3 10/12 (83.3 percent)

Failure notes:
- Q1 (P01): semantic top-1 was P04. Likely reason: the question is close in meaning to another policy, so embeddings rank that policy higher.
- Q3 (P03): keyword failed, semantic succeeded. Vocabulary gap: the question uses different words than the policy heading/body, so exact word counting missed it.
- Q5 (P05): keyword failed, semantic succeeded. Vocabulary gap: the question uses different words than the policy heading/body, so exact word counting missed it.
- Q6 (P06): keyword failed, semantic succeeded. Vocabulary gap: the question uses different words than the policy heading/body, so exact word counting missed it.
- Q8 (P08): keyword failed, semantic succeeded. Vocabulary gap: the question uses different words than the policy heading/body, so exact word counting missed it.
- Q10 (P10): keyword failed, semantic succeeded. Vocabulary gap: the question uses different words than the policy heading/body, so exact word counting missed it.
- Q12 (P12): semantic top-1 was P03. Likely reason: the question is close in meaning to another policy, so embeddings rank that policy higher.

## Prompt, mock LLM and hallucination check
build_prompt has Goal, Context, Constraint, Format and Example sections, with policy IDs in the context and two worked examples. Static part saved in prompts/system_prompt.md. mock_llm is deterministic, parses the Context section, answers only from the first chunk and ends with its source tag. It never calls a network service.

MIN_SCORE = 0.207. Evidence: lowest in-scope top-1 score is 0.2763, highest out-of-scope top-1 score is 0.1381, so the threshold was set from those real scores to separate them.

In-scope answers (10/12 return the correct policy ID, 0 wrongly refused):

| question                                                              | correct   | top1   |   top1_score | answer                                                                                                                                                                                                                                        |
|:----------------------------------------------------------------------|:----------|:-------|-------------:|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| My food reached after an hour, do I get anything for the wait?        | P01       | P04    |       0.446  | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]       |
| How long until the money is back in my bank account after cancelling? | P02       | P02    |       0.534  | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]                                                                 |
| They forgot to include my raita                                       | P03       | P03    |       0.308  | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                      |
| The biryani was stone cold and soggy when it arrived                  | P04       | P04    |       0.2763 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]       |
| Amount debited from my UPI but the order did not go through           | P05       | P05    |       0.519  | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]            |
| Can I pay by cash for a 3000 rupee order?                             | P06       | P06    |       0.5507 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06]                                                                                                                                |
| I changed my mind right after placing the order, any charge?          | P07       | P07    |       0.4088 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07]                                                    |
| Can I use two coupons together?                                       | P08       | P08    |       0.4246 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08]                                                                                                                        |
| I got a new SIM and need to update my registered number               | P09       | P09    |       0.4905 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| The app freezes whenever I open the cart                              | P10       | P10    |       0.5306 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                 |
| Do Gold members pay delivery fee on small orders?                     | P11       | P11    |       0.6623 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                            |
| Nobody solved my issue for three days, who do I talk to?              | P12       | P03    |       0.3322 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                      |

Out-of-scope answers (3/3 correctly refused):

| question                                   | top1   |   top1_score | answer                             |
|:-------------------------------------------|:-------|-------------:|:-----------------------------------|
| What is the capital of Australia?          | P11    |       0.0207 | No policy found for this question. |
| Recommend a good laptop under 60000 rupees | P10    |       0.1381 | No policy found for this question. |
| How do I invest in mutual funds?           | P02    |       0.0462 | No policy found for this question. |

## RAG versus fine-tuning
Retrieval suits a care policy handbook because policies change often, for example the 30-minute and 60-minute delay limits in P01.
With RAG, updating the handbook text and re-embedding is enough, and the answer can cite the exact policy ID.
Fine-tuning would need new training data and retraining for every small policy change, and the model could still invent a rule.
Retrieval also makes checking easy because a human can open the retrieved chunk and verify the answer.
A trained model is better for the Part B refund-risk prediction, because that task learns a pattern from thousands of labelled orders.
There is no document to quote for a risk probability, so retrieval cannot do that job.
