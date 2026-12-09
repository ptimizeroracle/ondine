# Carried labels, live: faithfulness (loose prompt), openrouter/openai/gpt-oss-20b -> openrouter/openai/gpt-oss-120b

200 rows of the golden faithfulness dev split; `re_ask=0` and early stop off in both runs. Run A is the weak model. Run B is the weak model with an escalation to the strong one.
A is certified from a blind review. B is exported with `carry=` A's review and certified from the labels A paid for plus labels for the rows that are new. Both reviews were filled from the dataset's labels, looking up only the rows on a sheet.
True accuracy is the share of delivered rows whose value equals the dataset's label, over every delivered row.

| run | delivered | right | true accuracy | cost | time |
|---|---:|---:|---:|---:|---:|
| A: weak | 84 | 65 | 77.4% | $0.0414 | 279 s |
| B: weak + escalation | 200 | 161 | 80.5% | $0.0412 | 334 s |

Total cost of the runs: $0.0826. The reviews cost nothing: no model was asked.

| review | sample | labelled on its sheets | carried from A | range | covers true accuracy |
|---|---|---:|---:|---|---|
| A | 84 of 84 delivered rows (census) | 84 | 0 | 77.4% to 77.4% | yes (true 77.4%) |
| B | 200 of 200 delivered rows (census) | 116 | 84 | 80.5% to 80.5% | yes (true 80.5%) |

B carried 84 rows and labelled 116 new; this is certificate 2 on A's labels.
Concentration test: 4 rows changed since A, 4 inside A's sample; not testable (A's sample is every row A delivered).
Prompt: unchanged since A (checked).

## Checks

- ok: A: only A's sampled rows were looked up
- ok: B: only rows not carried from A were looked up (B's sheets hold no carried row)
- ok: B: carried rows and rows labelled new are exactly B's sample
- ok: B: every carried row was labelled in A's review
- ok: B: the export counted the carried rows the certificate reports

## Certificate A

```
Certificate: accuracy against blind human labels, on every delivered row
  Basis:  sample of 84 of 84 delivered rows (census: all 84 delivered rows)

  answer (labels)
    Accuracy: 77.4% (exact: every delivered row compared)
    Compared: 84 of 84 delivered rows; 0 unresolved; compared as allowed values, after the contract's normalisation and aliases
    Labellers: 2 (one sheet each); 17 rows labelled twice: agree on 17 (100.0%, few rows), kappa 1.00 on 17 single-answer rows; 0 split on the delivered value (unresolved)
    Not delivered, not certified: 116 rejected
    By status: repaired 77.4% (65/84)
    By model: openrouter/openai/gpt-oss-20b 77.4% (65/84)
    By value:
      consistent 78.3% (65/83)
      inconsistent 0.0% (0/1)
    Confusions: consistent → inconsistent (18); inconsistent → consistent (1)
    Wrong rows (19): 0, 3, 23, 24, 27, 31, 53, 63, 68, 75 … 9 more
  Method: exact hypergeometric 95% range; unresolved rows counted wrong for the low end, right for the high end
  Bound to: run c3515e76…, delivered values d9e2d765…, contract 60a7fe0e…, seed 15471675632184116609, sheet 473da6
```

## Certificate B (carries A's labels)

```
Certificate: accuracy against blind human labels, on every delivered row
  Basis:  sample of 200 of 200 delivered rows (census: all 200 delivered rows)
  Carried: 84 of 200 sampled rows keep labels from review 473da6 (run c3515e76…), 116 labelled new; certificate 2 carrying these labels
  Changes since review 473da6: 4 rows, 4 inside its sample; not testable (its sample is every row it delivered)
  Checked: prompt unchanged since review 473da6
  Range not adjusted for 2 certificates carrying these labels; if you keep the best of several runs, its range is optimistic

  answer (labels)
    Accuracy: 80.5% (exact: every delivered row compared)
    Compared: 200 of 200 delivered rows; 0 unresolved; compared as allowed values, after the contract's normalisation and aliases
    Labellers: 2 on the 84 carried rows (review 473da6), 2 on the 116 new rows; 41 rows labelled twice: agree on 41 (100.0%), kappa 1.00 on 41 single-answer rows; 0 split on the delivered value (unresolved)
    By status: repaired 80.5% (161/200)
    By model: openrouter/openai/gpt-oss-120b 82.5% (104/126) · openrouter/openai/gpt-oss-20b 77.0% (57/74)
    By value:
      consistent 75.7% (84/111)
      inconsistent 86.5% (77/89)
    Confusions: consistent → inconsistent (27); inconsistent → consistent (12)
    Wrong rows (39): 0, 2, 3, 5, 8, 9, 23, 24, 25, 31 … 29 more
  Method: exact hypergeometric 95% range; unresolved rows counted wrong for the low end, right for the high end
  Bound to: run 4da59b96…, delivered values 06aee9cc…, contract 60a7fe0e…, seed 13254583310401310370, sheet 6331cf
```
