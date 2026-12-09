# Carried labels, live: faithfulness (loose prompt), openrouter/openai/gpt-oss-20b -> openrouter/openai/gpt-oss-120b

200 rows of the golden faithfulness dev split; `re_ask=0` and early stop off in both runs. Run A is the weak model. Run B is the weak model with an escalation to the strong one.
A is certified from a blind review. B is exported with `carry=` A's review and certified from the labels A paid for plus labels for the rows that are new. Both reviews were filled from the dataset's labels, looking up only the rows on a sheet.
True accuracy is the share of delivered rows whose value equals the dataset's label, over every delivered row.

| run | delivered | right | true accuracy | cost | time |
|---|---:|---:|---:|---:|---:|
| A: weak | 68 | 54 | 79.4% | $0.0264 | 454 s |
| B: weak + escalation | 199 | 161 | 80.9% | $0.0360 | 783 s |

Total cost of the runs: $0.0623. The reviews cost nothing: no model was asked.

| review | sample | labelled on its sheets | carried from A | range | covers true accuracy |
|---|---|---:|---:|---|---|
| A | 40 of 68 delivered rows | 40 | 0 | 70.6% to 86.8% | yes (true 79.4%) |
| B | 40 of 199 delivered rows | 28 | 12 | 71.9% to 93.5% | yes (true 80.9%) |

B carried 12 rows and labelled 28 new; this is certificate 2 on A's labels.
Concentration test: 5 rows changed since A, 3 inside A's sample (2.9 expected by chance, p=0.6669; refused below 0.01).
Prompt: unchanged since A (checked).

## Checks

- ok: A: only A's sampled rows were looked up
- ok: B: only rows not carried from A were looked up (B's sheets hold no carried row)
- ok: B: carried rows and rows labelled new are exactly B's sample
- ok: B: every carried row was labelled in A's review
- ok: B: the export counted the carried rows the certificate reports

## Certificate A

```
Certificate: accuracy against blind human labels, on a sample Ondine drew
  Basis:  sample of 40 of 68 delivered rows (40 rows)

  answer (labels)
    Accuracy: 80.0% (95% range 70.6%–86.8%)
    Compared: 40 of 68 delivered rows; 0 unresolved; compared as allowed values, after the contract's normalisation and aliases
    Labellers: 2 (one sheet each); 8 rows labelled twice: agree on 8 (100.0%, few rows), kappa 1.00 on 8 single-answer rows; 0 split on the delivered value (unresolved)
    Not delivered, not certified: 132 rejected
    By status: repaired 80.0% [70.6%–86.8%] (n=40)
    By model: openrouter/openai/gpt-oss-20b 80.0% [70.6%–86.8%] (n=40)
    By value:
      consistent 80.0% [70.6%–86.8%] (n=40)
    Confusions: consistent → inconsistent (8)
    Wrong rows (8): 0, 3, 23, 31, 138, 141, 166, 182
  Method: exact hypergeometric 95% range; unresolved rows counted wrong for the low end, right for the high end
  Bound to: run 47e7f89c…, delivered values 75023fdd…, contract 60a7fe0e…, seed 17713521184940046552, sheet 1f661b
```

## Certificate B (carries A's labels)

```
Certificate: accuracy against blind human labels, on a sample Ondine drew
  Basis:  sample of 40 of 199 delivered rows (40 rows)
  Carried: 12 of 40 sampled rows keep labels from review 1f661b (run 47e7f89c…), 28 labelled new; certificate 2 carrying these labels
  Changes since review 1f661b: 5 rows, 3 inside its sample (2.9 expected by chance, p=0.67)
  Checked: prompt unchanged since review 1f661b; changes not concentrated on its sampled rows (p=0.67)
  Range not adjusted for 2 certificates carrying these labels; if you keep the best of several runs, its range is optimistic

  answer (labels)
    Accuracy: 85.0% (95% range 71.9%–93.5%)
    Compared: 40 of 199 delivered rows; 0 unresolved; compared as allowed values, after the contract's normalisation and aliases
    Labellers: 2 on the 12 carried rows (review 1f661b), 2 on the 28 new rows; 9 rows labelled twice: agree on 9 (100.0%, few rows), kappa 1.00 on 9 single-answer rows; 0 split on the delivered value (unresolved)
    Not delivered, not certified: 1 failed
    By status: repaired 85.0% [71.9%–93.5%] (n=40)
    By model: openrouter/openai/gpt-oss-120b 77.8% [59.7%–90.3%] (n=27) · openrouter/openai/gpt-oss-20b 100.0% [78.2%–100.0%] (n=13, few rows)
    By value:
      consistent 85.7% [66.7%–95.2%] (n=21)
      inconsistent 84.2% [62.8%–95.7%] (n=19, few rows)
    Confusions: inconsistent → consistent (3); consistent → inconsistent (3)
    Wrong rows (6): 5, 9, 48, 98, 163, 190
  Method: exact hypergeometric 95% range; unresolved rows counted wrong for the low end, right for the high end
  Bound to: run fc34568e…, delivered values 86c1e075…, contract 60a7fe0e…, seed 15974443801986456430, sheet 7bcb51
```
