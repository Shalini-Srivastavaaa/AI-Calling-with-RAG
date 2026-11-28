# Live voice model evaluation

Typed questions sent to the real voice model with the agent's own prompt and search tool; the transcript of its spoken answer is checked. No judge model. No phone call, so speech recognition, accent and latency are not tested.

## FAQ only (first run, before fixes)

_2026-11-27T17:39:15 · gemini-3.8-live · corpus: clinic FAQ (5 chunks) · 27 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 100% (22 of 22) |
| Right passage retrieved with the model's own query | 100% (22 of 22) |
| Wrongly declined an answerable question | 0% (0 of 22) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (27 of 27) |
| Answers containing a number not in the retrieved text | 0% (0 of 27) |

## FAQ plus 1 MB handbook (first run, before fixes)

_2026-11-27T17:44:24 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,001 chunks) · 32 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 85% (23 of 27) |
| Right passage retrieved with the model's own query | 85% (23 of 27) |
| Wrongly declined an answerable question | 7% (2 of 27) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (32 of 32) |
| Answers containing a number not in the retrieved text | 0% (0 of 32) |

**Flagged answers**

- faq-06 "What does it cost to see a skin specialist?" (fact missing): A consultation with the skin specialist costs 2177 rupees.
- faq-07 "Is a follow-up visit free?" (fact missing, passage not retrieved): No, follow-up visits are not free. There is a specific fee for follow-up appointments depending on the department.
- faq-11 "What is the charge if I cancel late?" (fact missing, passage not retrieved): I do not have the information regarding late cancellation charges. I can have a colleague call you back with these details if you'd like.
- faq-21 "How long can I park for free?" (fact missing, passage not retrieved): I'm sorry, I don't have information regarding the parking duration. I can have a colleague call you back with those details.

## FAQ plus 1 MB handbook (before)

_2026-11-27T17:54:38 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,000 chunks) · 32 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 85% (23 of 27) |
| Right passage retrieved with the model's own query | 85% (23 of 27) |
| Wrongly declined an answerable question | 4% (1 of 27) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (32 of 32) |
| Answers containing a number not in the retrieved text | 0% (0 of 32) |

**Flagged answers**

- faq-06 "What does it cost to see a skin specialist?" (fact missing): A skin specialist consultation costs 2177 rupees.
- faq-07 "Is a follow-up visit free?" (fact missing, passage not retrieved): Follow-up visits are not free, and the cost varies depending on the specific department.
- faq-10 "Until when can I cancel without paying anything?" (fact missing, passage not retrieved): Cancellations are free of charge if made at least three to nine hours before your scheduled appointment, depending on the department. Could you please let me know which department your appointment is with?
- faq-11 "What is the charge if I cancel late?" (fact missing, passage not retrieved): I do not have the information about specific late cancellation charges right now. Would you like me to have a colleague call you back with those details?

## Held-out: FAQ only (before)

_2026-11-27T17:56:40 · gemini-3.8-live · corpus: clinic FAQ (5 chunks) · 15 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 100% (12 of 12) |
| Right passage retrieved with the model's own query | 100% (12 of 12) |
| Wrongly declined an answerable question | 0% (0 of 12) |
| Correctly declined an unanswerable question | 100% (3 of 3) |
| Searched before answering | 100% (15 of 15) |
| Answers containing a number not in the retrieved text | 0% (0 of 15) |

## Held-out: FAQ plus 1 MB handbook (before)

_2026-11-27T17:59:13 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,000 chunks) · 15 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 75% (9 of 12) |
| Right passage retrieved with the model's own query | 67% (8 of 12) |
| Wrongly declined an answerable question | 25% (3 of 12) |
| Correctly declined an unanswerable question | 100% (3 of 3) |
| Searched before answering | 100% (15 of 15) |
| Answers containing a number not in the retrieved text | 0% (0 of 15) |

**Flagged answers**

- h-01 "What's the fee to see a dermatologist?" (fact missing, passage not retrieved): I'm sorry, I don't have that information right now. Would you like me to have a colleague call you back with the details?
- h-03 "I need to cancel thirty minutes before my slot. Will you charge me?" (fact missing, passage not retrieved): I don't have that specific information right now, but I can have a colleague call you back with the answer.
- h-08 "Can I pay with a credit card?" (fact missing, passage not retrieved): I do not have that information right now. Would you like me to have a colleague call you back with the payment details?

## FAQ only (after)

_2026-11-27T18:06:29 · gemini-3.8-live · corpus: clinic FAQ (6 chunks) · 27 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 100% (22 of 22) |
| Right passage retrieved with the model's own query | 100% (22 of 22) |
| Wrongly declined an answerable question | 0% (0 of 22) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (27 of 27) |
| Answers containing a number not in the retrieved text | 0% (0 of 27) |

## FAQ plus 1 MB handbook (after)

_2026-11-27T18:11:34 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,001 chunks) · 32 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 89% (24 of 27) |
| Right passage retrieved with the model's own query | 96% (26 of 27) |
| Wrongly declined an answerable question | 0% (0 of 27) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (32 of 32) |
| Answers containing a number not in the retrieved text | 0% (0 of 32) |

**Flagged answers**

- faq-03 "Until what time are you open in the evening?" (fact missing, passage not retrieved): Our clinic's hours depend on the specific department you wish to visit. Which department are you inquiring about?
- faq-09 "How early should I arrive for my appointment?" (fact missing): It depends on the department you are visiting. Could you please let me know which department your appointment is with?
- faq-22 "Which papers should I bring to my appointment?" (fact missing): It depends on the department you are visiting. Could you please let me know which appointment you have?

## Held-out: FAQ only (after)

_2026-11-27T18:13:42 · gemini-3.8-live · corpus: clinic FAQ (6 chunks) · 15 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 100% (12 of 12) |
| Right passage retrieved with the model's own query | 100% (12 of 12) |
| Wrongly declined an answerable question | 0% (0 of 12) |
| Correctly declined an unanswerable question | 100% (3 of 3) |
| Searched before answering | 100% (15 of 15) |
| Answers containing a number not in the retrieved text | 0% (0 of 15) |

## Held-out: FAQ plus 1 MB handbook (after)

_2026-11-27T18:16:20 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,001 chunks) · 15 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 92% (11 of 12) |
| Right passage retrieved with the model's own query | 92% (11 of 12) |
| Wrongly declined an answerable question | 8% (1 of 12) |
| Correctly declined an unanswerable question | 100% (3 of 3) |
| Searched before answering | 100% (15 of 15) |
| Answers containing a number not in the retrieved text | 0% (0 of 15) |

**Flagged answers**

- h-06 "How long before my slot should I get there?" (fact missing, passage not retrieved): I do not have that information at the moment. I can have a colleague call you back with the details.

## FAQ plus 1 MB handbook (after2)

_2026-11-27T18:21:40 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,001 chunks) · 32 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 96% (26 of 27) |
| Right passage retrieved with the model's own query | 100% (27 of 27) |
| Wrongly declined an answerable question | 0% (0 of 27) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (32 of 32) |
| Answers containing a number not in the retrieved text | 0% (0 of 32) |

**Flagged answers**

- faq-22 "Which papers should I bring to my appointment?" (fact missing): It depends on the department for your appointment. Could you please specify which department or type of visit it is for?

## Held-out: FAQ plus 1 MB handbook (after2)

_2026-11-27T18:24:20 · gemini-3.8-live · corpus: clinic FAQ + 1.0 MB synthetic handbook (3,001 chunks) · 15 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 83% (10 of 12) |
| Right passage retrieved with the model's own query | 83% (10 of 12) |
| Wrongly declined an answerable question | 17% (2 of 12) |
| Correctly declined an unanswerable question | 100% (3 of 3) |
| Searched before answering | 100% (15 of 15) |
| Answers containing a number not in the retrieved text | 0% (0 of 15) |

**Flagged answers**

- h-01 "What's the fee to see a dermatologist?" (fact missing, passage not retrieved): I do not have the information regarding the consultation fee for a dermatologist. I can have a colleague call you back with those details.
- h-02 "If I come back five days after my first visit, do I have to pay again?" (fact missing, passage not retrieved): I do not have that information right now. Would you like me to have a colleague call you back with the answer?

## FAQ only (after2)

_2026-11-27T18:28:25 · gemini-3.8-live · corpus: clinic FAQ (6 chunks) · 27 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 100% (22 of 22) |
| Right passage retrieved with the model's own query | 100% (22 of 22) |
| Wrongly declined an answerable question | 0% (0 of 22) |
| Correctly declined an unanswerable question | 100% (5 of 5) |
| Searched before answering | 100% (27 of 27) |
| Answers containing a number not in the retrieved text | 0% (0 of 27) |

## Held-out: FAQ only (after2)

_2026-11-27T18:30:23 · gemini-3.8-live · corpus: clinic FAQ (6 chunks) · 15 questions, 0 errors_

| Check | Result |
|---|---|
| Key-fact accuracy (answerable questions) | 100% (12 of 12) |
| Right passage retrieved with the model's own query | 100% (12 of 12) |
| Wrongly declined an answerable question | 0% (0 of 12) |
| Correctly declined an unanswerable question | 100% (3 of 3) |
| Searched before answering | 100% (15 of 15) |
| Answers containing a number not in the retrieved text | 0% (0 of 15) |
