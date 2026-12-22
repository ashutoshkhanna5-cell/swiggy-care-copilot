# Agent Report (Part E)

## Tools
Four tools in src/tools.py, each with a docstring and returning a dictionary: get_order_details, check_delay_compensation, predict_refund_risk, search_policy. Malformed or missing order IDs return an error key instead of raising.

## Rule table
| Situation | Tools called |
|---|---|
| Empty message | none, polite refusal |
| Malformed order ID | none, polite refusal |
| Valid order ID in message (any category) | get_order_details, then check_delay_compensation if found |
| Valid order ID not found | get_order_details only, then polite refusal |
| No order ID but remembered order and lateness/compensation question | get_order_details, check_delay_compensation with remembered ID |
| Policy question, no order path | search_policy |
| Refund risk / probability question with order ID | also predict_refund_risk |
| Name / which order question | key facts memory, no tool |
| What did I ask earlier question | vector memory recall, no tool |
| Introduction with name/city | none, key facts stored |

run_agent does Perceive, Reason, Act, Observe in order. Every trace entry has thought, action, action_input and observation. The prompt includes key facts through the memory chunk where needed, the buffer view from history_for_prompt, and recalled turns for recall questions. MAX_CONTEXT_TOKENS is 150 approximated as whitespace words.

## Validation behaviour

| message                      | tools_called      | answer                                                                                                                      |
|:-----------------------------|:------------------|:----------------------------------------------------------------------------------------------------------------------------|
| 'Where is ORD00026?'         | none              | Sorry, ORD00026 does not look like a valid order ID. A valid order ID is ORD followed by six digits, for example ORD000266. |
| '   '                        | none              | Sorry, your message was empty. Please tell me how I can help.                                                               |
| 'ORD999999 never reached me' | get_order_details | Sorry, I could not find order ORD999999. Please check the order ID and try again.                                           |

## Scripted 12-turn session

### Turn 1
- User: Hi, I am Aarav from Pune.
- Answer: Hello Aarav from Pune, I have noted your details. How can I help you today? [MEMORY]
- Tools called: []
- Buffer size in tokens (approx words): 22
- Older turns dropped from buffer view: 0
- Recalled turns: none
- Trace: [{'thought': 'Introduction turn, store key facts, no tool needed.', 'action': 'none', 'action_input': 'Hi, I am Aarav from Pune.', 'observation': 'greeting'}]

### Turn 2
- User: My order ORD000266 was very late.
- Answer: Order ORD000266 was delayed by 104 minutes, so you get INR 100 wallet credit under the late delivery policy. [P01]
- Tools called: ['get_order_details', 'check_delay_compensation']
- Buffer size in tokens (approx words): 48
- Older turns dropped from buffer view: 0
- Recalled turns: none
- Trace: [{'thought': 'Message has order ORD000266, check order details first.', 'action': 'get_order_details', 'action_input': 'ORD000266', 'observation': "{'order_id': 'ORD000266', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 30, 'actual_delivery_min': 134, 'delay_min': 104, 'order_value_inr': 406, 'membership_level': 'Gold'}"}, {'thought': 'Order found, apply late delivery policy P01.', 'action': 'check_delay_compensation', 'action_input': 'ORD000266', 'observation': "{'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'}"}]

### Turn 3
- User: Will I get any compensation for it?
- Answer: Order ORD000266 was delayed by 104 minutes, so you get INR 100 wallet credit under the late delivery policy. [P01]
- Tools called: ['get_order_details', 'check_delay_compensation']
- Buffer size in tokens (approx words): 75
- Older turns dropped from buffer view: 0
- Recalled turns: none
- Trace: [{'thought': 'Message has order ORD000266, check order details first.', 'action': 'get_order_details', 'action_input': 'ORD000266', 'observation': "{'order_id': 'ORD000266', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 30, 'actual_delivery_min': 134, 'delay_min': 104, 'order_value_inr': 406, 'membership_level': 'Gold'}"}, {'thought': 'Order found, apply late delivery policy P01.', 'action': 'check_delay_compensation', 'action_input': 'ORD000266', 'observation': "{'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'}"}]

### Turn 4
- User: Also what is the refund timeline for UPI?
- Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 114
- Older turns dropped from buffer view: 0
- Recalled turns: none
- Trace: [{'thought': 'Category refund_status, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'Also what is the refund timeline for UPI?', 'observation': "[('P02', 0.5639), ('P12', 0.3721), ('P05', 0.3426)]"}]

### Turn 5
- User: Can I use two promo codes next time?
- Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 141
- Older turns dropped from buffer view: 0
- Recalled turns: none
- Trace: [{'thought': 'Category app_or_account, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'Can I use two promo codes next time?', 'observation': "[('P08', 0.6416), ('P06', 0.2859), ('P09', 0.2817)]"}]

### Turn 6
- User: How do I change my registered mobile number?
- Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 135
- Older turns dropped from buffer view: 4
- Recalled turns: none
- Trace: [{'thought': 'Category app_or_account, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'How do I change my registered mobile number?', 'observation': "[('P09', 0.6368), ('P08', 0.1051), ('P10', 0.095)]"}]

### Turn 7
- User: Do Gold members get free delivery?
- Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 146
- Older turns dropped from buffer view: 6
- Recalled turns: none
- Trace: [{'thought': 'Category wrong_or_missing_item, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'Do Gold members get free delivery?', 'observation': "[('P11', 0.77), ('P06', 0.4507), ('P01', 0.3081)]"}]

### Turn 8
- User: The app freezes on the cart page.
- Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 148
- Older turns dropped from buffer view: 8
- Recalled turns: none
- Trace: [{'thought': 'Category app_or_account, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'The app freezes on the cart page.', 'observation': "[('P10', 0.5539), ('P07', 0.1576), ('P06', 0.1484)]"}]

### Turn 9
- User: What is the cancellation fee after the restaurant accepts?
- Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 121
- Older turns dropped from buffer view: 12
- Recalled turns: none
- Trace: [{'thought': 'Category refund_status, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'What is the cancellation fee after the restaurant accepts?', 'observation': "[('P07', 0.7851), ('P05', 0.3702), ('P04', 0.3611)]"}]

### Turn 10
- User: Is Cash on Delivery allowed for a 2500 rupee order?
- Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06]
- Tools called: ['search_policy']
- Buffer size in tokens (approx words): 146
- Older turns dropped from buffer view: 13
- Recalled turns: none
- Trace: [{'thought': 'Category wrong_or_missing_item, policy question, search policy handbook.', 'action': 'search_policy', 'action_input': 'Is Cash on Delivery allowed for a 2500 rupee order?', 'observation': "[('P06', 0.7241), ('P08', 0.3246), ('P11', 0.258)]"}]

### Turn 11
- User: Remind me which order I complained about and what is my name?
- Answer: Your name is Aarav and the order you complained about is ORD000266. [MEMORY]
- Tools called: ['memory_key_facts']
- Buffer size in tokens (approx words): 139
- Older turns dropped from buffer view: 14
- Recalled turns: none
- Trace: [{'thought': 'Question about name and order, use key facts memory.', 'action': 'memory_key_facts', 'action_input': 'Remind me which order I complained about and what is my name?', 'observation': 'name=Aarav, last_order_id=ORD000266'}]

### Turn 12
- User: What did I ask earlier about changing my number?
- Answer: In turn 6 you asked about changing your registered mobile number: How do I change my registered mobile number? [MEMORY]
- Tools called: ['memory_recall']
- Buffer size in tokens (approx words): 127
- Older turns dropped from buffer view: 16
- Recalled turns: [{'turn': 6, 'text': 'How do I change my registered mobile number?', 'score': 0.5552}, {'turn': 11, 'text': 'Remind me which order I complained about and what is my name?', 'score': 0.3059}]
- Trace: [{'thought': 'Question about earlier turn, use vector memory recall.', 'action': 'memory_recall', 'action_input': 'What did I ask earlier about changing my number?', 'observation': 'recalled turn 6 score 0.5552: How do I change my registered mobile number?'}]

Memory notes: turn 3 was answered from the remembered order ID in key facts. Turn 11 was answered from key facts (name and last order ID) after older turns were dropped from the buffer view. Turn 12 was answered using vector-memory recall of turn 6, with the recalled turn number and similarity score shown in that turn above.

## Scenario evaluation

| message                                         | tools_called                                | compensation                                                                             | answer                                                                                                                                                                        | expected                               |
|:------------------------------------------------|:--------------------------------------------|:-----------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------|
| ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation | {'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'} | Order ORD000266 was delayed by 104 minutes, so you get INR 100 wallet credit under the late delivery policy. [P01]                                                            | delay 104, INR 100, P01                |
| Order ORD000047 arrived late                    | get_order_details, check_delay_compensation | {'order_id': 'ORD000047', 'delay_min': 58, 'compensation_inr': 50, 'policy_id': 'P01'}   | Order ORD000047 was delayed by 58 minutes, so you get INR 50 wallet credit under the late delivery policy. [P01]                                                              | delay 58, INR 50, P01                  |
| ORD000009 reached after a long wait             | get_order_details, check_delay_compensation | {'order_id': 'ORD000009', 'delay_min': 30, 'compensation_inr': 50, 'policy_id': 'P01'}   | Order ORD000009 was delayed by 30 minutes, so you get INR 50 wallet credit under the late delivery policy. [P01]                                                              | delay 30, INR 50, P01                  |
| ORD000001 was a bit late                        | get_order_details, check_delay_compensation | {'order_id': 'ORD000001', 'delay_min': 29, 'compensation_inr': 0, 'policy_id': 'P01'}    | Order ORD000001 was delayed by 29 minutes, so no compensation of INR 0 applies because the delay is below 30 minutes. [P01]                                                   | delay 29, INR 0                        |
| ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation | {'order_id': 'ORD000002', 'delay_min': 8, 'compensation_inr': 0, 'policy_id': 'P01'}     | Order ORD000002 was delayed by 8 minutes, so no compensation of INR 0 applies because the delay is below 30 minutes. [P01]                                                    | delay 8, INR 0                         |
| ORD999999 never reached me                      | get_order_details                           |                                                                                          | Sorry, I could not find order ORD999999. Please check the order ID and try again.                                                                                             | only get_order_details, polite refusal |
| Where is ORD00026?                              | none                                        |                                                                                          | Sorry, ORD00026 does not look like a valid order ID. A valid order ID is ORD followed by six digits, for example ORD000266.                                                   | malformed, no tool                     |
| How long does a card refund take?               | search_policy                               |                                                                                          | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | search_policy, P02 cited               |

## Single agent or several
I built a single agent because all four tools serve one care conversation and share the same memory.
One agent keeps the order ID, name and history in one place, so follow-up questions work without passing state between agents.
The rule table is small and easy to test, which matters more here than scale.
I would split it if different teams owned different parts, or if one part needed separate permissions or a much larger model.
Then I would use a triage agent, an order agent, a policy agent and a memory agent.
Triage would hand category and order ID to the order or policy agent, and each would hand its tool results back for the final answer.
