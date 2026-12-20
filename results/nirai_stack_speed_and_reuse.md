# Stack: accuracy vs partners, speed, and reuse of the triage overlap pass (Klebsiella mixes, 60 pathogen reads each)

Identity = identity of the aligned part against the pathogen reference.

## Accuracy (kleb_r6 / kleb_r20, partners limited to the first m per read)
- Single read 79.2 / 79.1. All partners 84.9 / 86.3. Dorado fast 90.2 / 90.4. Dorado hac 96.7 / 96.9.
- Curve flattens at ~2.6-2.8 partners per window because `max_partners=3` in `nirai/stack.py` (model tested with 3). It does NOT show that more partners stop helping.
- Partners: same-species 84.0, other-species 82.5, triage-kept 84.5, triage-skipped 82.2 (r6).

## Speed (CPU)
- Profile, 119k-sample read, 197 windows: GRU 2.3 s, banded DTW 2.05 s (8 partners aligned per window, 3 kept), conv 0.11 s.
- Network alone, 16 threads: 35 ms/window at batch 1, 2.6 ms at batch 197. 4 threads, batch 32: 0.4 s per read.
- Fair test, same 4 cores, 98k-sample read: Dorado fast 0.40 s; Stack as shipped 3.76 s; Stack batched + threaded DTW 0.87 s (align 0.30, network 0.57). Synthetic partners (3 noisy copies), 5 reads. Partner search not included.

## Reuse of triage's overlap pass (scripts/stack_reuse_test.py, stack_reuse_acc.py)
- Triage `add_reads` already does the embed/search/chain; it drops slope and intercept. Keeping them (subclass `SeederStack`) removes Stack's own search.
- 2,997 reads, 4 cores: triage pass 0.11 s/read vs separate `partners()` 0.54 s/read. Pair agreement on 30 reads: 86% of partners() pairs found, 93% of reuse pairs in both; slope diff median 0.003, intercept diff median 10 bases.
- 26.6% of pairs with S>=0.5 have S<1.0 (median overlap 1.5 kb vs 4.3 kb).
- Accuracy with triage-pass partners (kleb_r6): S>=0.5 84.78%, S>=1.0 84.53%, weak pairs only 81.33%, separate search 84.91%.
- Caveats: 60 reads, one mix, one run each; not yet checked that triage's S>=1.0 list is identical to the original `add_reads` output.
