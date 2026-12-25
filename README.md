# Nirai

**Nirai** (Tamil: fullness, sufficiency; developed within the thusumbu project). Pre-basecalling triage for nanopore sequencing: use only the raw signal (all-vs-all raw-signal overlaps, no basecalls, no reference) to decide which reads to basecall first, and when a region has enough reads, so that basecalling compute, energy and storage are spent where they add information. Aimed at low-resource settings (clinic laptops, space missions).

Scope: ONT R10.4.1 chemistry (5 kHz, 400 bps) and newer. Status: research prototype, not a released tool.

## Idea

1. Overlap each incoming read (POD5) against earlier reads with Rawsamble / RawHash2 in online mode (growing index).
2. From the overlaps, estimate per-window depth of the new read using earlier kept reads.
3. Basecall the read only if its depth deficit against a target D is at least tau (default D = 3-10, tau = 0.25, 1 kb windows). Causal: each decision uses only earlier reads.
4. Reads shorter than about 1 kb are not triaged: they are always basecalled. Raw-signal overlaps are almost never found for them, so their depth cannot be estimated, and they hold only a small part of the bases (9% in RDH275, 1.5% in KPC2).

## Evidence so far (K. pneumoniae KPC2, four R10.4.1 flow cells, one isolate)

All numbers are from `results/`. Variant calling uses minimap2 + bcftools (a general-purpose caller, not nanopore-trained) against the NanoVarBench truth set.

- Variant calling, first ~8,000 reads per flow cell (8-14x): triage at D=3 or D=5 beats first-come and random subsets of the same number of bases on SNP F1 in all four flow cells (`*_variant_downstream.txt`).
- Pooled 31,222 reads (44.6x, `kpc2_pooled_depth_stopping_test.txt`): SNP F1 plateaus by about 15x; indel F1 keeps rising to about 30x. Triage at D=10 keeps 70% of the bases with indel F1 92.1 against 92.4 for all reads. The margin over first-come is small at this depth.
- The overlap-based depth estimate is about 0.7x the true same-strand depth and is weak for reads under 3 kb.
- Prefix-only (first 0.5-2 s) reference-free rejection is only weakly feasible with current RawHash2 settings (`*_prefix_rejection_replay.txt`).
- Signal-only assembly graphs (miniasm on Rawsamble overlaps) cover less of the genome than basecalled same-strand overlaps, which cover less than both strands (`*_signal_assembly_test.txt`).
- A signal-noise quality gate showed no downstream benefit (`triage_quality_r10.txt`, variant files).
- DNA ladder (60,000 reads; `ladder_leakage_audit.txt`, `ladder_triage_scoring.txt`): the decisions do not depend on anything they should not see (causality, prefix and shuffled-target checks pass), and triage keeps only 15 to 20% of the bases while every fragment type stays at the target depth. This is not evidence of benefit: the ladder is one dominant fragment, so first-come and random subsets of the same size do just as well.
- RDH275 (Melbourne; 1.79 Mb genome, stream about 34x deep): the original triage rule was about equal to first-come, not better (`triage_length_fix_rdh275.txt`). Cause: 66% of its reads are under 2 kb and Rawsamble sees only 5% (under 1 kb) to 57% (2-4 kb) of their true depth, so the rule keeps reads it does not need (`triage_underperformance_check_rdh275_vs_kpc2.txt`). It is not a kit effect: at equal read length RDH275 and KPC2 behave alike.
- Length-corrected depth estimate (recall by read length frozen from KPC2; `triage_length_fix_rdh275_and_kpc2.txt`): at D=10 it keeps 9 to 15 points fewer bases and beats first-come at the same bases by 1.5 to 5.8 points of genome at >=10x (RDH275, KPC2). At D=3 it hurts (KPC2 -9 points). Use D of about 10 or more with it.

## Merge and one-command run (22 Dec 2026)

The package here is now the same code as the release repo (github.com/GomathiNayagam/nirai, 0.6.0). `nirai run POD5 -o out --dorado PATH --model fast` does gate, triage, Dorado on the kept reads and merge; `nirai merge` does the last step alone. Merge = overlapping reads vote on each other's base calls, with partners found by the seeder. It replaces Stack as the way to use overlaps (Stack 85.9%, fast + merge 95-96%, hac + merge 99.3-99.5% on 40 deep KPC2 reads; 91.6 -> 95.0% vs hac 97.6% on a shallow 10,000-read strep mix). Results: `results/nirai_merge_calls_and_small_nets.txt`, `results/nirai_merge_e2e_strep10k.txt`. Not measured yet: variant calling, energy.

**Update 24 Dec 2026 (0.7.0): partners from both strands.** Fast's repeated mistakes mostly depend on the strand, so merge now compares the called letters of all reads with minimap2 and lets both strands vote (`--strands same` = old way). KPC2, D=10, 15,458 reads: fast 90.95%, old merge 95.37%, both strands 97.34%, hac 97.32% (median read: hac still ahead, 98.21 vs 97.75%); hac + merge 99.71%. Assembly is not solved: wrong letters fall (48 to 29 per 100 kb), indels rise (86 to 123; hac 0.4). In a mix of two related *Streptococcus* species the rarer one can take letters from the common one; a filter on read-to-read difference removes most of this, not all (93 of 1,510 reads, against 4 with the old way). Results: `results/nirai_merge_both_strands.txt`. Closing the remaining gap to hac is an open research goal.

**Against sup (24 Dec 2026).** Public hac and sup calls of the same reads (NanoVarBench, SRA), next to our own newer hac calls. *K. pneumoniae* 44x, triage D=10, the same 14,968 reads in each row; assembly = Flye, one run per row.

| Reads | Identity per read | Errors per 1,000 letters | Reads without any error | Assembly errors per 100 kb |
|---|---|---|---|---|
| public hac | 96.36% | 36.4 | 0.2% | 3.0 |
| our hac | 97.32% | 26.8 | 0.6% | 0.5 |
| public sup | 97.88% | 21.2 | 1.4% | **0.2** |
| fast + merge | 97.40% | 26.0 | 0% | 152 (before the filter was added, 16 partners) |
| **public hac + merge** | **99.49%** | **5.1** | 3.8% | 6.3 |
| **our hac + merge** | **99.72%** | **2.8** | 14.0% | 2.0 |
| public sup + merge | 99.79% | 2.1 | 24.4% | 0.9 |

- Per read, hac + merge has about 4 times fewer errors than sup (both public), because merge combines several reads and sup sees only one.
- **This does not carry over to assemblies.** Merging first made the assembly slightly worse for all three (hac 0.5 to 2.0, sup 0.2 to 0.9). The assembler already combines the reads itself.
- 95% of these reads had 6 or more partners. For the 586 reads without a partner, sup is slightly better (88.75 vs 88.41%).
- One genome. The public sup calls may come from an older model than today's sup.

Results: `results/nirai_merge_vs_sup_kpc2.txt`.

**Closely related species, second test (24 Dec 2026).** *K. pneumoniae* + *K. variicola* (about 95% identical), fast reads, one species common and 2,500 reads of the other. Neither species was used to choose the cutoff, and it was not changed (0.70).

| Rare species | | fast | merge, no filter | merge, released filter | hac |
|---|---|---|---|---|---|
| *K. variicola*, 1,857 reads | identity | 92.46% | 95.07% | **96.36%** | 98.24% |
| | worse than fast by more than 0.5 points | - | 4.7% | **0.9%** | 0.2% |
| | closer to the other species | 2% | 31% | **11%** | 2% |
| *K. pneumoniae*, 1,705 reads | identity | 90.72% | 93.87% | **94.83%** | 97.10% |
| | worse than fast by more than 0.5 points | - | 5.9% | **0.7%** | 0.2% |
| | closer to the other species | 2% | 42% | **13%** | 2% |

The cutoff holds on this mix (0.80 and 0.60 were both worse on average identity), and the common species loses at most 0.06 points. The problem is reduced, not solved: 11 to 13% of the rare reads still end up closer to the wrong species. hac + merge was not tested on this mix.

Results: `results/nirai_merge_related_species_klebsiella.txt`.

**Related work.** Correcting reads from their overlaps is an established idea ([Canu](https://github.com/marbl/canu), [Racon](https://github.com/isovic/racon), [HERRO](https://github.com/lbcb-sci/herro), which is also in Dorado as `dorado correct`). Merge is a small, training-free version of it that runs on a CPU. The new part of Nirai is the overlap search in raw signal before basecalling.

## Assembly: eleven read sets, one genome (23 Dec 2026)

The 44x *K. pneumoniae* KPC2 run (Dorado hac reads), assembled with Flye `--nano-hq` at the same settings and compared with the known genome (one chromosome, three plasmids). Random and first-come sets hold the same number of bases as the triage set they are compared with. One Flye run per set. Results: `results/nirai_triage_assembly_11way_kpc2.txt`; scripts: `scripts/triage_assembly_11way*.py`.

| Reads | Bases (Mb) | Chromosome closed | Plasmids closed (of 3) | Genome covered | Errors per 100 kb | *S. aureus* contigs |
|---|---|---|---|---|---|---|
| All | 270.7 | yes | 3 | 100% | 0.5 | 0 |
| **Triage `-D 5`** | 135.8 | yes | 1 | 100% | 2.2 | **14 (0.77 Mb)** |
| Random 1 | 135.8 | yes | 2 | 100% | 1.1 | 0 |
| Random 2 | 135.8 | yes | 2 | 100% | 2.4 | 0 |
| Random 3 | 135.8 | yes | 2 | 99.96% | 1.1 | 0 |
| First-come | 135.8 | yes | 3 | 100% | 0.8 | 0 |
| **Triage `-D 3`** | 109.8 | yes | 3 | 100% | 1.0 | **19 (1.12 Mb)** |
| Random 1 | 109.9 | yes | 3 | 100% | 2.5 | 1 (0.02 Mb) |
| Random 2 | 109.9 | yes | 2 | 99.97% | 2.1 | 0 |
| Random 3 | 109.9 | yes | 2 | 100% | 1.9 | 0 |
| First-come | 109.9 | yes | 3 | 100% | 1.5 | 0 |

- **For the main genome, triage does no clear harm and gives no clear gain.** Half the data is enough here however it is picked, and the differences in errors and plasmids go both ways (worse than most at D=5, best at D=3).
- **Triage keeps rare DNA.** This public run holds a little DNA from other bacteria, mostly *Staphylococcus aureus* (probably reads from other samples on the flow cells; not confirmed). Triage at D=5 kept 47% of the KPC2 bases but about 99% of the bases that match no KPC2 sequence, without being told which is which.
- **It is not only an effect of the assembler's settings.** Normal Flye drops low-depth DNA, so the main sets were repeated with `--meta`, which does not. *S. aureus* sequence recovered: all reads 0.56 Mb, triage 1.11 Mb (D=5) and 0.86 Mb (D=3), random halves 0.10 to 0.13 Mb (D=5) and 0 to 0.09 Mb (D=3). These are partial genomes (about 2.8 Mb in full) at only 3 to 8x, so expect errors in them.
- **For a pure isolate this is a side effect to watch:** contamination becomes easier to see in the assembly, so check small low-depth contigs. Kept reads also no longer show the true species proportions.

## Install and use

```
pip install -e .            # needs numpy pandas scikit-learn pod5 joblib
nirai train-gate --pass-dir PASS_POD5_DIR --fail-dir FAIL_POD5_DIR --prefix 0.4s -o gate.joblib
nirai gate --model gate.joblib reads/*.pod5 -o decisions.tsv        # basecall or skip each read, from the first 0.4 s of signal
nirai triage --paf online.paf -D 5 --gate decisions.tsv -o chosen.tsv   # redundancy rule on Rawsamble/RawHash2 --online overlaps
```

- **Gate:** classifies a read as likely pass or fail from signal features (noise level, signal spread, outlier fraction) of its first 0.4 to 4 s (no basecalls, no reference). Train it on pass/fail folders of a run with known labels. The saved threshold keeps 95% of held-out pass reads.
- **Triage:** causal redundancy rule (see Idea). Input is the PAF from `rawhash2 -x ava-sensitive --r10 --online`, reads in arrival order. A gate file makes reads marked `skip` ineligible.
- The gate and triage are software steps on recorded POD5 files. Ejecting a read while it is in the pore needs the sequencer's Read Until interface and is not implemented.
- The package reproduces the replay rule used in `scripts/`; `tests/` has unit tests (`pytest`).

### Seeder triage: the setting to use (frozen v4, kept as the default on 5 Dec 2026)

Instead of Rawsamble overlaps, the redundancy rule can take overlaps from the learned seeder (weights `models/overlap_seeder/overlap_enc_v4.pt`, frozen, tag `seeder-v4-frozen`). It needs raw signal only: no reference, no basecalls, no organism label. The code is in the scripts; the `nirai` command line does not call the seeder yet. Worked examples: `scripts/mockmix_saur.py` (embedding, search, pair scoring, triage) and `scripts/kpc2_regions.py` (region test).

| Step | Setting |
|---|---|
| Chunks | 2000 samples, stride 500, median/MAD normalised, clipped to +-4 |
| Search | exact inner-product search (faiss) of each new read's chunks against the chunks of all earlier reads; 10 neighbours, keep rank < 3 and similarity >= 0.70 |
| Crowd filter | drop a query chunk when its 10th neighbour is within 0.08 of its best (ON) |
| Pair | at least 3 chunk matches that chain on a line with slope 0.55 to 1.8 (tolerance 0.1, slack 600); pair score S = sum of clip(similarity - 0.70, 0) over the chain |
| Rule | **S >= 1.0** reports an overlap; no fan-out term, no length correction |
| Triage | `nirai.triage.triage(..., D=5, tau=0.25, length_correct=False)`; reads under about 1 kb are always basecalled. **Pass `length_correct=False` explicitly**: the function turns it on by default when D >= 5. |
| D | 5 by default; 10 when the variant caller needs more depth |

Why this setting (all zero-shot with the frozen weights; results in `results/`):
- KPC2, 44x pooled: D=5 saves 43 to 53% of bases and D=10 saves 24 to 35%, with SNP F1 within 0.02 of all reads and indel F1 at or above first-come at the same bases (`nirai_triage_seeder_assembly_kpc2_v4.txt`, `nirai_triage_seeder_payoff_kpc2_v4.txt`).
- Mock mix with a rare genome (S. aureus at 6x and 20x added to KPC2): it keeps the rare genome near its full depth where first-come and random lose part of it (`nirai_mockmix_saur.txt`).
- Region test (KPC2, 11x base plus three regions at 21.6x, `nirai_kpc2_regions.txt`): at D=5 it keeps 77% of the reads in the over-covered regions and 92% of the others (first-come keeps both at 93%) and loses no coverage.
- Not tuned per organism: fixed S >= 1.0 gives pair precision 91 to 98% on bacteria and 72% on real human chr20 (`nirai_fan_norm_test.txt`). A fan-out rule fitted on human did not transfer to bacteria and is not part of the setting.

Known limits of this setting:
- It finds about half of the true overlaps and shortens the ones it finds, so the depth estimate is about half the true depth (reads of 1 kb and longer: 53% of true overlap bases). It therefore thins less than perfect overlaps would: D=5 saved 6.7% of bases in the region test against 32% for the oracle. The errors are on the safe side (extra reads kept, not lost).
- The rule counts same-strand overlaps only, so D=5 means about 5 per strand, roughly 10x in total.
- Yeast zero-shot (30,000 reads): pair precision is 86% on nuclear reads, but recall of overlaps of 4 kb and longer is 29% against about 85% on bacteria and human (`nirai_seeder_yeast.txt`). The cause is not known yet.
- Human repeats give false pairs (precision 72% at S >= 1.0 on real chr20, 41% on simulated signal).

## To do

### Top priority (added 6 Dec 2026): a light-weight basecaller that uses the seeder's overlap information

Idea: after Nirai chooses reads, spend less on basecalling them by using the depth and overlap information the seeder already has. Three options the user wants, in order (the fourth, overlap-guided decoding, is not planned):
1. **Cheap model plus consensus.** Where the seeder says a region has at least D reads, call with the fast model and let depth average out the errors, instead of hac on every read. Test: variant F1 of fast calls on the chosen reads against hac calls on the same reads (script `scripts/kpc2_fast_vs_hac.py`, queued 6 Dec 2026, result `results/nirai_kpc2_fast_vs_hac.txt`).
2. **Tiered basecalling.** Fast model for reads in well-covered regions, hac (or sup) only for reads in thin regions or with low confidence; the seeder's depth estimate decides the tier (the same script has a tiered arm, deficit >= 0.6 goes to hac).
3. **Shared front end.** Train a new model whose first convolution layers serve both the seeder (chunk embedding) and a light basecaller, so the encoder work (75% of the seeder's time) is not paid twice. Needs new training; the frozen v4 weights stay untouched. Design first, after 1 and 2 show that fast calls plus depth are good enough.
Open questions: fast-model accuracy at these depths (homopolymers, methylation contexts that consensus cannot fix), cost of the uncapped chain step, and a clinical endpoint (species call, resistance-gene detection) on the chosen reads.

**Status (7 Dec 2026), measured, single runs:**
- Options 1 and 2 do not work with the fast model (`results/nirai_kpc2_fast_vs_hac.txt`, KPC2 44x chosen reads): indel F1 fast 22.5 (D=5) / 26.5 (D=10) vs hac 89.8 / 92.8; tiered 75.4 / 82.4. Fast calls pooled at 30x do not fix indels (recall 13 to 15%), so the errors are systematic. SNP F1 is fine.
- Option 3 (shared front end) is not worth building: Dorado's front-end convolutions are about 7% of fast and 0.5% of hac compute (`results/nirai_dorado_frontend_share.txt`, arithmetic from the model configs, not a timing).
- **Run-once encoder (7 Dec 2026):** run the frozen v4 conv layers once per read and pool windows from the frame features (v4 weights untouched; now the DEFAULT in the release repo (`Seeder(run_once=False)` gives the per-window encoder; commit `acb2eca`, 8 Dec)). Encoder alone 3.4x faster on 300 KPC2 reads, embeddings match v4 at cosine 0.997 (`results/nirai_trunk_once_test.txt`). Quality (`results/nirai_runonce_validation.txt`, single runs): yeast and KPC2 triage match v4 (KPC2 D=5 48.8% saved, indel F1 90.12 vs 49.4%, 89.78); simulated human precision 40.6% vs 41.1%; **real human chr20 precision 70.2% vs 72.2% (misses the 1-point limit) with recall up to 6 points higher.** **End-to-end time (preliminary, 20,000 melb2 reads, 4 cores, 8 GB, exact search): 734 s per-window vs 750 s run-once, no gain.** The encoder falls from 256 s to 106 s, but with exact search it is only 35% of the seeder, and the rest (search, voting) grew from 478 s to 644 s for a reason not yet known. Peak memory 6.8 GB vs 1.6 GB. So the earlier estimate of about 2x end to end (seeder at ~24% of Dorado fast) is NOT supported; both modes run at about 34 kb/s against Dorado fast's 22 kb/s. Repeat runs with RAPL energy are still running (`signal_poc/timing/timing.txt`). The larger lever is the search step (approximate or compact index), not the encoder.
- **Signal-consensus basecaller (new idea, proof of concept, `results/nirai_signal_consensus_poc.txt`):** merge the signals of overlapping reads first, then basecall once. Alignment of overlapping signals works (median error 0.44 bases from a coarse start). Naive sample averaging makes fast-model basecalling worse (error 10.4% single read, 13.6% for 3 reads, 19.6% for 8). Variants tried 7 Dec: an alignment-quality filter helps (3 reads 11.9% vs 13.6%) but still loses to the single read, and a step-like chunk-mean merge cannot be basecalled at all (even the single read chunked fails). Next: noise-restored merge, hac, real seeder anchors, and a learned multi-read basecaller (aligned stack of N signals as N input channels, CTC training, needs GPU).

**To do, in order:**
**Update 8 Dec 2026 (measured):** the slow part was nearest-neighbour search (69 to 85% of seeder time), not the encoder. One exact search per 400-read block gives identical overlaps and makes the seeder 2.6x faster (20,000 melb2 reads, 4 cores: 861 s to 329 s with run-once; Dorado fast 1,071 s). At full depth exact search grows with the bank (KPC2 271 Mb: 9,994 s on 16 threads); optional HNSW (`hnsw_ef=256`) is 3.3x faster there with the same overlaps (265,396 vs 265,375 pairs; KPC2 D=5 saves 48.8%, indel F1 90.12; yeast identical) but needs 8.1 GB at 271 Mb. Stride-normalised score removes the human precision gap (run-once S>=1.04: 71.3% vs 72.2%; matched count: 73.2% vs 72.2%). Run-once with the normalised score is now the default (KPC2 final check: D=5 saves 48.5%, indel F1 90.40 vs first-come 88.82; D=10 29.2%, 92.16 vs 91.25). Against Dorado fast on 4 CPU cores the break-even is only about 5% at D=5 and a loss at D=10, so the case is hac/sup (not measured). Details: HANDOFF.md section 10.
**Partial-read triage (8 Dec 2026) rejected:** basecalling only the under-covered stretches of chosen reads does not help: at the same threshold it basecalls more bases than whole-read triage (145 vs 139 Mb at D=5), and a stricter version (129 Mb) loses 2.9 indel F1 points (87.20 vs 90.12) and scores no better than first-come at the same bases (`results/nirai_partial_read_triage_kpc2.txt`).
1. Cut HNSW memory (compact index) and measure full-run energy (read RAPL every few minutes: the counter wraps). Measure Dorado hac/sup time and energy on the same reads (later, 50 GB cap, idle machine).
2. Signal-consensus proof of concept: event-level merge and alignment filter (running), then hac, then anchors from the real seeder instead of truth positions.
3. If any merge variant beats the single read: write the learned multi-read basecaller as a funded aim (training data: move-table labels and references already exist for KPC2, melb2, HG002, yeast).

### Research goal (added 24 Dec 2026): a bigger role for the seeder

Seeder overlaps already help after basecalling. Identity per read on *K. pneumoniae* (44x, D=10, 15,458 reads):

| | no correction | seeder overlaps (same strand, found in raw signal) | minimap2 overlaps (both strands, found in called letters) |
|---|---|---|---|
| fast | 90.95% | 95.37% | 97.34% |
| hac | 97.32% | 99.18% | 99.71% |

For hac, the seeder's overlaps alone remove about 70% of the errors, and minimap2's about 90%. minimap2 does better because it sees both strands and works on finished letters. The seeder sees one strand and finds about half of the true overlaps, but it does so before any basecalling. The question is **how much can be learned from raw-signal overlaps before basecalling?** These are ideas, not results:

1. **Both strands from signal.** The two strands of one piece of DNA give different signals, so this needs new training on reads from both strands with known positions. If it works, one search could serve both triage and merge, and triage would see the full depth instead of about half. It may fail. The present seeder weights stay as they are.
2. **Choose the basecalling model per read.** The seeder knows the depth before basecalling, so well-covered reads could get a cheaper model plus merge, and reads with few partners a better one.
3. **Correct reads during the run,** with the overlaps triage has already found.

### Research goal (added 24 Dec 2026): the seeder on a GPU

**Why.** Dorado runs on GPUs, but Nirai's own steps run on the CPU. Every time and energy saving reported here is for a CPU. By our estimate from published GPU speeds, hac on a small GPU is so fast that today's CPU triage would cost more than it saves.

**What has to move.** Per read, the seeder's network takes about 28 ms and its search index about 24 ms on 4 cores. The network is the easy part. The index (HNSW in FAISS) has no GPU version and grows with every read.

**Plan.**
1. Test an IVF index, which FAISS supports on GPUs and which can take new reads. On the CPU, with 10,000 *K. pneumoniae* reads, it gave the same decision as HNSW for 98.5% of reads. Its groups must be fixed once from the training species and never refitted to a run or organism.
2. Move the network and the index to the GPU, then measure time and energy next to Dorado on the same GPU.
3. **Pass mark:** the full 44x *K. pneumoniae* stream (31,422 reads) in under about 3 minutes and 12 kJ on a T4-class GPU, against about 26 minutes and 138 kJ on 4 CPU cores (both CPU figures scaled from another run). Above that, running hac on every read is cheaper.

### Research project (added 24 Dec 2026): voting with the raw signal to fix run-length errors

**Problem.** Fast calls merged across overlapping reads still get the length of same-letter runs wrong (AAAA read as AAAAA). On KPC2 at D=10, voting with partners from both strands fixes most wrong letters in the assembly (48 -> 29 per 100 kb) but not the extra or missing ones (86 -> 123; hac 0.4). In a vote of all fast reads at each position, 71% of the mistakes left are in runs of four or more. Letters alone do not hold the answer there; the signal might.

**Idea.** Keep the letter vote everywhere, and go back to the raw signal of the overlapping reads, from both strands, only at the doubtful spots.

**First try: no gain.** We added up the Dorado fast network's own scores over the partners at each doubtful spot. Errors per 1,000 letters, letter vote -> with signal: 10.78 -> 10.90 (8 same-strand partners), 2.89 -> 2.94 (4 + 4 from both strands), 1.18 -> 2.07 (8 + 8). Likely reason, not tested: the scores come from the same network, so they repeat its mistakes. Limits: one genome, 101 reads, partners placed with the true genome, and our rebuilt decoder agrees with Dorado's letters at 95.9%.

**What the project would do.**
1. Train a small network for this one question: how long is this run, given the signal of several reads from both strands? Train on several organisms and test on organisms it has never seen; no reference and no setting per organism at run time.
2. Compute it only at doubtful spots (about 30-40 per 1,000 letters in this test) and measure time and energy against hac.
3. Judge it on assembly indels, genes with an intact reading frame and resistance genes, not only on accuracy per read.

**Stop if** it does not clearly lower assembly indels against polished fast reads, or if it costs as much as hac. Needs the raw signal kept until merging is done. Until then, use triage + hac for assembly, variants and genes.

### Planned (added 30 Nov 2026): energy and time of the seeder against Dorado hac and sup

Measured so far (`results/nirai_seeder_vs_dorado_melb2.txt`): on 4 cores and 8 GB, for 20,000 melb2 reads, Dorado **fast** needs 1,071 s and 39.9 kJ above idle; seeder v2 with search needs 558 s and 21.9 kJ (55% of fast). Triage skips 19 to 34% of bases, so against `fast` it is a net loss. Open: the same test with Dorado **hac** (and sup), same reads, same 4 cores, RAPL energy, seeder at stride 500 and 250. Dorado hac on CPU needs more than 38 GB of memory, so run it alone with a 50 GB cap. Net saving = share of basecalling skipped minus seeder cost as a share of basecalling cost. Also test GPU: encoder and gate on a GPU next to a GPU basecaller (no GPU on this machine yet; needs a cluster or cloud node).

### Top priority: find likely-fail reads in real time

**What and why.** Some reads are of low quality and end up in the "fail" folder. Today the sequencer decides pass or fail only after the read is basecalled, so the basecalling work is already spent and then thrown away. In the RDH275 run, fail reads were about 36% of all bases. If we can tell from the raw signal alone that a read is likely to fail, we can skip basecalling it. This needs no reference and no basecalls, and it works for any sample. It saves compute, energy and storage, which matters most on small machines in clinics and in space.

**What we know so far.**
- The signal of the first 0.4 seconds (about 160 bases) already shows if a read is likely to fail. It uses three simple numbers: how noisy the signal is, how spread out it is, and how many outlier samples it has.
- On the training run (RDH275, files held out), the gate rejects about 80% of fail reads and keeps 95% of pass reads (AUC 0.946).
- It is fast: about 330 reads per second on one CPU process, which is enough for a MinION. A PromethION would need several processes.
- On other runs it rarely throws away good reads (95% to 99% of pass reads kept on KPC2, RDH275 other chunks, and the ladder). It catches fewer bad reads, though: only about 50% of fail reads on the ladder.
- Median current is not used because it depends on the sample (its base composition) and broke the threshold on a new run.

**Update 22 Nov 2026: leave-one-run-out tests with our own labels** (`results/nirai_gate_*`). Labels: a read is "low quality" if its mean Q from our Dorado hac basecalls (E. coli run: from its public basecalls) is below 10, the same everywhere. Each run is tested with a model trained on the other runs; the ladder is never used for training.
- The three simple numbers (noise, spread, outliers) rank fail reads only weakly across runs: AUC about 0.66 to 0.74, about 15 to 30% of low-quality reads caught while keeping 93 to 97% of good reads. A longer look (0.5 to 1.0 s) and median pA (run-relative) add little (AUC +0.01 to +0.03).
- A small 1D CNN on the first 0.4 s of raw signal (34,000 parameters, about 0.7 ms per read on one CPU thread, so cheap) does clearly better. Pooled over all runs with the library kit as an input (`nirai_gate_kit_pooled_kit_0.4s.txt`): mean AUC 0.81; on the five native-barcode (NBD114) runs AUC 0.81 to 0.88, 26 to 64% of low-quality reads caught (mean 44%), 90 to 98% of good reads kept (mean 94%). The same CNN at 1.0 s: AUC 0.86. A first-fold-only check at 0.6 s (RDH275) gave AUC 0.89 against 0.85 at 0.4 s; not completed.
- It does not work on the one rapid-barcode (RBK114) run (AUC 0.64, only 60% of good reads kept), and there is no second rapid-barcode or ligation-kit run with enough low reads to train on. Claims are limited to R10.4.1 native-barcode MinION runs for now.
- The threshold carried over from the training runs is unstable (good reads kept 90 to 98%). Setting it from the first few hundred reads of the new run is the next fix.
- A quick liquid-network (LNN) version was clearly worse on its first fold (AUC 0.58 against 0.73) and was dropped.
- Low-quality reads are short (median about 1 s) and rare in these runs (1 to 4% of reads, under 1% of the signal time), so in pass-heavy runs the gate saves under 1% of basecalling. Its value needs fail-heavy runs. 20,000 real RDH275 fail reads are being basecalled to retrain and test on one.

**What is not done.**
- The simple-feature model is trained on one run only. This is why the catch rate drops from about 80% to about 50% on a new run.
- It works on recorded POD5 files, after each read has ended. It does not yet run live while the read is in the pore.
- We have not measured how much basecalling it saves on a whole run, or whether skipped reads would have mattered for variant calls or assembly.

**Next steps, in order.**
0. (Added 22 Nov) Retrain the CNN with the real RDH275 fail reads, holding out whole files; set the threshold from the first reads of a new run; add rapid-barcode and ligation-kit runs (or our own MinION runs) before claiming anything outside native barcode.
1. Train on several runs (different organisms, flow cells and dates) that have pass and fail folders. Test each time on a run that was not used for training. Report the share of fail reads caught and the share of pass reads kept.
2. Re-test median current (pA) as a feature. It is left out now because it moved the threshold on new runs (KPC2: 85% of pass reads kept instead of 95%; ladder: 8%), and it added only about 2 points of fail catch rate within the training run. Test two versions with leave-one-run-out on several runs: the absolute value, and a run-relative value (median pA minus the running median of earlier reads in the same run, which needs no labels). Add it back as an option only if it helps on most held-out runs. First result (train RDH275, test ladder and KPC2; `results/nirai_gate_median_pa_relative_test.txt`): the run-relative version fixes the threshold shift (ladder 99% of pass kept, KPC2 92%, against 5% and 84% for the absolute value) but adds little over leaving it out (ladder AUC 0.854 against 0.839; fail reads caught 47% against 49% at the training threshold; KPC2 pass kept 92% against 95%). Left out for now; repeat on more runs.
3. Find out the pass/fail quality threshold behind our labels, because the labels are only as meaningful as that threshold. Pass/fail is a cut on the basecalled read's mean Q-score (Dorado: reads below `--min-qscore` are written to `fail`; if the option is not set the default is 0 and every read passes; MinKNOW and Guppy defaults reported elsewhere are about 7 to 10 depending on the model). So a "fail" label depends on the settings used for each run. For each training and test run (RDH275, KPC2, ladder), find the threshold and basecaller used, and check it against the basecalled Q-scores of our own reads. If a run's labels are not usable, relabel from our Dorado Q-scores with one fixed threshold. Also note that no ONT source found so far describes a signal-only quality rejection: adaptive sampling in MinKNOW decides from basecalled bases (about the first 450) aligned to a reference.
4. Pick a threshold that keeps at least 95% of pass reads on a new run, and check that it stays stable.
5. Split "fail" into its causes (low quality, blocked pore, adapter only) and see which ones the gate catches.
6. Measure the saving on a full run: basecalling time and bases skipped, and check variant calls and assembly against basecalling everything.
7. Add a directory-watching mode so the gate runs on POD5 files as the sequencer writes them.
8. Add Read Until support so a failing read can be ejected from the pore after about 0.4 s (this also saves sequencing time; it needs a sequencer).

### Gate details
- [ ] Train on several runs and chemistry versions, and report held-out-run accuracy (RDH275 alone: AUC 0.95 at 0.4 s with files held out; trained on RDH275 and tested elsewhere: ladder AUC 0.85, see `results/nirai_gate_*`).
- [x] First cross-run test (train RDH275, test ladder pass/fail and KPC2 pass-only). Median pA does not transfer, so the gate uses sd, MAD of differences and outlier fraction. Result: KPC2 95% of pass kept, ladder 99% pass kept but only 50% of fail rejected (AUC 0.85).
- [ ] Test on KPC2 or other runs that have a fail folder, and on a different flow cell type.
- [ ] Separate causes of fail (low quality, blocked pore, adapter-only) and report accuracy per cause.
- [ ] Measure how much basecalling the gate saves on a whole run, and whether it removes any reads that matter downstream (variant calls, assembly). (Variant calling on melb2 at 10.7x: no measurable harm, see Done; assembly and a full-run saving measurement still open.)
- [ ] Check the pass/fail threshold definition used by MinKNOW for the kit version in use.
- [ ] Apply the proper offset in the picoampere conversion and retrain (the experiments used scale only).
- [ ] Threshold rule: the rolling keep-fraction threshold skips a fixed ~2% of reads, so it follows real quality decline instead of catching it. On melb2 (whole run, 509k labelled reads) a fixed threshold set from the first 300 reads caught 30.2% of low-quality reads at 99.2% good kept, against 16.1% for the 1,000-read rolling window. Now available as an option: `nirai gate --keep 0.98 --anchor median` (see Done). Still open: make it the default only after more runs that actually drift (only melb2 and E. coli do here), and a second whole-run organism; the 3,000-read warm-up was chosen on the same five runs, so the gain is probably a little optimistic.
- [ ] Train with other data (which data to add is still to be decided).
- [ ] Channel-aware gate: feed each channel's recent gate scores into the decision (melb2: AUC 0.855 to 0.865, low reads caught at 98% good kept 40.6% to 43.4% in the second half of the run; history is 8x sparser in the thinned data), and check whether MinKNOW/Read Until lets software change channel or mux state before proposing any pore-level action.

Redundancy triage
- [ ] Improve overlap sensitivity for reads under 3 kb and noisy reads (largest measured gap to the oracle: Nirai captures about a quarter of the oracle saving on KPC2, and is worse than first-come on RDH275).
- [ ] Find out why RDH275 is worse than first-come (short or unmapped reads selected?); test the gate in front of the triage.
- [ ] Calibrate the depth estimate (about 0.7x the true same-strand depth on KPC2) and turn it into a stopping rule.
- [ ] Index growth and a rule for when to stop adding reads to the index (open problem named in the Rawsamble paper).
- [ ] Ladder test with a reference-free evaluation (basecalls of all reads as scoring truth; Nirai never sees them).
- [x] RDH275 variant-calling test with frozen parameters (done 23 Nov 2026, see Done below).
- [ ] Reverse-strand overlaps (measured gain is small: same-strand and both-strand oracles differ by 0.6 to 1.8 points).

System
- [ ] Measure wall-clock time and energy on low-resource hardware (no measurements yet).
- [ ] Directory-watching interface for live POD5 output.
- [ ] Read Until integration for mid-read rejection.
- [ ] Pooled and multi-isolate benchmark and a second variant caller (only bcftools so far).
- [ ] Add a LICENSE.

## Done

Recent items, newest first. Numbers come from the files in `results/`; scripts are in `scripts/`.

> **Work in progress (26 Nov 2026 backup snapshot).** Weights are in `models/overlap_seeder/`. Triage payoff on melb2 (first 50k reads, v2, shorts always basecalled): at D=3 it keeps 36.8 Mb of 56.1 Mb (oracle with true overlaps 36.1 Mb, Rawsamble rule 48.1 Mb), SNP/indel F1 98.33/72.11 vs first-come at the same bases 97.10/69.52; at D=5 45.2 Mb (oracle 44.9, Rawsamble 46.5), F1 99.39/76.01 vs 98.90/74.11. KPC2 zero-shot: recall far above Rawsamble but precision lower (58.0% vs 66.6%). Crowd-filter arms and an assembly check are still running; this note and the numbers will be replaced by a final write-up (`results/nirai_triage_seeder_payoff_melb2.txt`, `results/nirai_overlap_seeder_kpc2*.txt`).

- [x] **Learned overlap seeder for short reads, first version (25 Nov 2026)** (`scripts/overlap_prep.py`, `overlap_train.py`, `overlap_pairs.py`, `overlap_probe.py`; results `results/nirai_overlap_seeder_pairs_melb2.txt`, `nirai_overlap_seeder_probe_melb2.txt`; weights not pushed yet). Motivation: Rawsamble reports almost none of the short overlaps (0.4% of true overlaps under 0.5 kb, 11% at 0.5 to 1 kb, 46% at 1 to 2 kb on melb2), and a perfect overlap finder would save 25 to 36% of bases at D=3 (3 to 11% at D=5, ~11x stream; `results/nirai_triage_ceiling_melb2.txt`). A learned decision on top of Rawsamble's output did not help (`results/nirai_triage_learned_melb2.txt`). **Model:** 333k-parameter 1D CNN; input a 2000-sample signal chunk (about 160 bases, median/MAD normalised); output a 64-number unit vector. Trained so chunks of different reads at the same reference position (same strand) match and other positions do not (InfoNCE; hard negatives from the same read 300 to 800 bases away). Labels: Dorado fast v5.2.0 with move tables gives the signal position of every called base; minimap2 gives the reference position. Training uses basecalls and a reference only for labels; the finished model needs raw signal only. **Test:** the last 25% of chromosome_1 of melb2 (46,250 reads, first 50,000 of the run) is never used for training. Chunk retrieval on held-out reads: top-1 83 to 85%, top-10 92%, top-50 95.5% (chance 0.012%). Pair level (8,481 held-out reads, 55,123 true overlapping pairs, bank = earlier reads only, like a live run): with 3 neighbours per chunk and 3 consistent chunk matches, precision 92.9% (Rawsamble 88.2%) and recall 55% (300 to 500 bases), 81% (500 to 1,000), 94% (1 to 2 kb), 98% (over 2 kb) against Rawsamble 1%, 11%, 46%, ~85 to 90%. It reports about 27,000 pairs against Rawsamble's 6,180. **Weak spots (probe):** extra noise breaks it (recall@1 85% to 8% at noise sd 0.3 of the signal spread), slow pores (16 to 22 samples per base: 60%), repeat regions (40% vs 88%); fine across GC, homopolymers and position in the read. **Not shown yet:** a different organism or chemistry, benefit for triage (bases kept, variant F1), speed and memory on a laptop, a repeat on other data. **Second version (v2, 25 Nov 2026):** same model trained 6,000 steps with augmentation (random speed change 0.8x to 1.3x, extra noise, gain and offset jitter). Clean held-out retrieval is unchanged (top-1 82.6%, top-10 91.5%; probe top-1 85.6% vs 85.3%). It fixes the noise problem: recall@1 with added noise of 0.3 / 0.6 / 1.0 (of the signal spread) is 77% / 46% / 9% (v1: 8% / 0.1% / 0%), and with a 0.8x time stretch 79% (v1 68%). Slow pores improve only a little (16 to 22 samples per base: 64.5% vs 60.3%; above 22: 27% vs 23%) and repeat regions not at all (39% vs 88% elsewhere), so a fixed 2000-sample window is probably the limit for slow pores and the multi-chunk rule is what handles repeats. Pair test at 3 neighbours, 3 consistent matches, tolerance 0.1: precision 93.0%, recall 54.7% / 82.0% / 95.3% / 98.0% for overlaps of 300 to 500 / 500 to 1,000 / 1 to 2 kb / over 2 kb (v1: 92.9%, 54.9 / 81.0 / 94.3 / 97.6). Weights `overlap_enc.pt` (v1) and `overlap_enc_v2.pt` are in `melb2/moves/` and not in the repo yet.
- [x] **PromethION / ligation test, transfer to MinION, and what the gate looks at (24 Nov 2026)** (`results/nirai_gate_hg002_promethion.jsonl` = 3 seeds x 6 epochs, `results/nirai_gate_hg002_promethion_quick.jsonl`, `results/nirai_gate_probe_hg002_melb2.txt`, `results/nirai_gate_probe2_spectrum_misses.txt`, `results/nirai_gate_probe_features.txt`; scripts `gate_hg002_extract.py`, `gate_hg002_eval.py`, `gate_probe.py`, `gate_probe2.py`, `gate_probe_feat.py`). Data: 64 HG002 pod5 files (8 pass + 8 fail per run, spread over each run, 43 GB) from 4 ONT open-data runs on 2 PromethION flow cells (PAO89685: 0424, 0428; PAO83395: 0429, 0503; FLO-PRO114M, SQK-LSK114). Label = the pass/fail folder (about 50% fail by design, so only ranking numbers are given, no precision); splits are by flow cell. **Mean AUC over 3 seeds:** a model that never saw HG002 0.80 to 0.90 on the four runs; trained on the other flow cell's HG002 0.81 to 0.93; mixed with MinION data 0.83 to 0.93 (melb2 0.88 to 0.90). Training on HG002 adds little over zero-shot (+0.00 to +0.03, seed sd up to 0.04). **This replaces the first test (AUC 0.57 to 0.62 on the 6 smallest files), which was too weak; the claim "does not transfer" is withdrawn.** **PromethION-only models on MinION data:** AUC melb2 0.85 to 0.86, C. jejuni 0.83 to 0.84, L. ivanovii 0.91 to 0.92, S. aureus 0.82 to 0.83, Salmonella 0.90 to 0.92, M. tuberculosis 0.69 to 0.72 (MinION-trained models: 0.83 to 0.94); the kit input made no difference. **Caveats:** start time alone predicts the pass/fail folder in my HG002 sample with AUC 0.89 to 0.91 (pass and fail files were picked at different run positions, and quality drifts); inside matched time bins the model still scores 0.82 to 0.92, so it is not only reading time. Fixed thresholds on PromethION were not tested. **What the model looks at (probes on the shipped model):** the waveform does the work (HG002 AUC 0.878 full, 0.889 with the summary numbers neutral, 0.595 with the waveform flat); the signal is spread over the whole second (flattening any 0.1 s slice shifts bad-read scores about equally); the best single clue is sample-to-sample jitter (AUC 0.69 HG002, 0.79 melb2; 0.75 to 0.86 on MinION species, against 0.84 to 0.94 for the CNN); bad reads have more power above 800 Hz (AUC 0.65 to 0.74) and less at 50 to 200 Hz. The high-frequency share is weaker than jitter on MinION but more stable across devices (good reads flagged 1.3% to 4.6% with a carried threshold, against 0.2% to 11.1% for jitter). The reads the model misses look normal in the first second (same jitter and spectrum as good reads), so they probably go bad later or by another route. Correlation, not cause: a blocked pore cannot be told from a degraded strand. Open: waveform-only and frequency-feature retrains (`scripts/gate_probe_wave.py`), 2 s window, thresholds on PromethION.
- [x] **What are the "no-call" reads? (24 Nov 2026)** (`results/nirai_gate_nocall_reads_melb2.txt`, `scripts/gate_nocall_meta.py`, `scripts/gate_nocall_analysis.py`). 58,655 of 568,000 melb2 reads (10.3%) have no public hac call. They are two groups. **Short (<2 s, 10,740 reads):** fail-like; the gate scores them far lower than called reads of the same length (21 to 25% below the 2nd percentile vs 1.2 to 1.3%), and 79% are in the public sup set with median Q 12 (6.7 for the ones the gate flags). **Long (>=2 s, 47,915 reads, 82%):** gate scores equal to called reads; the no-call share steps up from 3.4% under 2 s to 14% at 2 to 4 s and 23% at 4 to 16 s, and is unrelated to end reason, mux state, open-pore level or channel. 40,090 reads (7.1% of all) are missing from all three public simplex sets (hac, fast, sup; different subsets are missing in each) and almost never appear in duplex read ids (0.1%). **Direct test** (Dorado fast v5.2.0 on CPU, 200 such reads plus 200 controls): with read splitting on, 145 of the 200 lose their original id and are replaced by new child reads (331 children); controls keep theirs (199/200); with splitting off all 400 come out with the same total bases (1.74 vs 1.73 Mb) and the missing group has the same median Q as controls (11.2). So most no-call long reads are not failures: they were basecalled as split pieces, which public per-read labels cannot see. The gate does not penalise them (flag rate 3.5% vs 4.5% for other reads). **Effect on the flagged-read audit:** of the reads flagged by the median-anchored rule, 41.0% are called Q<10, 14.1% are short no-call (fail-like), 29.8% are called Q>=10, 15.1% are long no-call (status unknown, probably mostly fine); so precision is about 55% (bad) with about 15% unknown, and the earlier "up to 70% if every no-call read were bad" bound is too generous. Open: how the gate should treat reads that Dorado would split (skipping a parent loses all its children).
- [x] **Are the reads the gate flags really bad? (24 Nov 2026)** (`results/nirai_gate_flagged_reads_audit_melb2.txt`, `scripts/gate_flag_audit_{a,b,c}.py`). melb2 whole run, keep 0.98, public hac calls as post-hoc labels (no new basecalling). Median-anchored rule flags 4.42% of reads (25,086; 17,758 have a call), rolling quantile 2.22% (12,585; 8,521 with a call). **Q audit:** 58.0% (median-anchored) / 55.1% (rolling) of flagged called reads are Q<10 against a 5.7% base rate (about 10x enrichment); recall of all low-Q reads 35.3% vs 16.1%. The bottom 1% of gate scores are about 90% low-Q, the 2 to 5% band 42%. If every flagged read without a call were bad, precision would be about 70%; those reads are 29% of flagged vs 10% of all reads, so no-call reads are enriched at low scores, but their true status is unknown. **Alignment audit (minimap2 to the reference):** only 26.2% of flagged called reads are usable (query coverage and identity at least 0.8, mapq at least 20) vs 82.4% of size-matched kept reads; median identity 73.7% vs 92.0%. Flagged Q<10 reads: 0.5% usable. Flagged Q 10 to 15: 41.8% usable. Flagged Q at least 15 (15.9% of flagged called reads, about 0.5% of all reads): 93.8% usable, so these are good reads the gate wrongly skips. **Downstream (first 50k reads, 10.7x):** dropping the flagged reads (about 2%) changes SNP F1 99.60 to 99.55 and indel F1 77.92 to 77.87, the same as dropping random reads (SNP 99.54 to 99.57; indel 77.3 to 77.9); oracle Q<10 removal gives indel 78.26. Precision depends on the run phase: 31.7% in the first 50k reads (3.3% low there) vs 58% over the whole run. Assembly was not tested.
- [x] **Median-anchored threshold, final version and code (24 Nov 2026)** (`nirai/gate.py` `CalibratedGate(anchor="median")`, CLI `--anchor median --offset-warmup 3000`, 3 new tests, 14 pass; results in `results/nirai_gate_threshold_rules_median_anchor.txt`). The offset is now learned from the first 3,000 reads, which fixes the over-skipping seen on KPC2 FAX39616 (good kept 96.99% to 98.12%). A skip-rate cap was tried and dropped: it also blocks the extra skipping during real bad periods and brings the catch rate back to the rolling-quantile level. Across the five runs (equal weight) at keep 0.98: low reads caught 26.7% vs 18.9% for the rolling quantile, good kept 98.58% vs 98.42%, lowest run 98.12% vs 97.84%. At every keep from 0.97 to 0.995 it keeps as many or more good reads and catches 5 to 9 points more. Per run the gain sits in the two runs that drift (melb2 +19 and E. coli +24 points caught; melb2 good kept falls 99.20% to 98.45%); on the three quiet runs it catches 1 to 2 points fewer and keeps 0.1 to 0.6 points more good reads. The cutoff moves more than the rolling quantile (per-block skip-rate sd about 2.0 vs 0.5), by design.
- [x] **Median-anchored threshold vs fixed vs rolling quantile (24 Nov 2026)** (`results/nirai_gate_threshold_rules_median_anchor.txt`, `scripts/gate_anchor_test.py`; keep 0.98, warm-up 300; five runs, labels used only for scoring). Rule: cutoff = rolling median of recent scores (logit scale) minus a fixed offset learned from the first 300 reads. melb2 whole run: low reads caught 25.4% vs 16.1% (rolling quantile) vs 30.2% (fixed); good kept 99.43% vs 99.20% vs 99.19%; worst block 99.29% vs 98.65% vs 98.30%. E. coli (11% low): 41.1% vs 14.5% vs 51.3% caught, good kept 98.69% vs 98.53% vs 98.21%. RDH275 and KPC2 FAX76295: about equal to the others. KPC2 FAX39616 (1.1% low, little drift): worse, 96.99% good kept and 3.2% skipped, probably because the offset learned from 300 reads is noisy. Mixed result: a middle route between the two old rules, not yet safe on every run.
- [x] **Channel (pore) effect on low-quality reads (24 Nov 2026)** (`results/nirai_gate_melb2_channel_effect.txt`, `scripts/gate_channel_analysis.py`). On melb2 the per-channel low-quality share varies far more than chance (sd 5.8 points vs 0.74 expected). The worst 10% of channels (51 of 512) hold 26% of all low-quality reads (their low share 19.9% vs 5.7% overall) and stay bad: the worst 10% in the first half have 23% low in the second half vs 8.1% for all channels (Spearman +0.53). Using the previous 20 reads' gate scores on the same channel alongside the read's own score lifts AUC from 0.855 to 0.865 in the second half; history alone gives 0.731. Whether a pore is bad, or something else tied to the channel, is not separated.
- [x] **Score drift study and longer window (24 Nov 2026)** (`results/nirai_gate_melb2_score_drift_and_window.txt`, `scripts/gate_drift_analysis.py`). Labels for the whole melb2 run from the public hac calls (509,345 of 568,000 reads; 5.7% low quality). The gate's P(pass) falls over the run (median 0.975 to 0.913) and the fall tracks real quality: median Q 17.1 to 15.2, low-quality share 2.9% to 7.2% with bursts up to 17.8%; block-median score vs real median Q, Spearman +0.96 (both also trend with time, so this is supporting evidence, not proof). The fall comes from the waveform CNN, not the scalar features (the CNN-only score drifts the same way). Per-block AUC stays 0.80 to 0.92, higher when more low reads are present. Channels the gate flags are persistent (first vs second half Spearman +0.51) and really have more low reads (+0.67). Longer rolling windows (2,000 to 50,000 reads) raise low-read catch from 16.1% to 19.3% and good kept from 99.2% to 99.5%, but none matches a fixed threshold (30.2% / 99.2%), because the rolling keep-fraction rule follows the real decline. The no-call share (reads without a public call) rises from 4% to 22% late in the run, so the late low share is probably higher than measured.
- [x] **Label-free dry run over a whole run (24 Nov 2026)** (`results/nirai_gate_melb2_label_free_dryrun.txt`, `scripts/gate_dryrun_fullrun.py`). 568,000 melb2 reads in arrival order, model trained on other runs only: the rolling gate skips 2.22% of reads (2.41% of signal time); a fixed warm-up threshold would have skipped between 0.8% and 18% per block.
- [x] **Gate on a new held-out run, melb2 (24 Nov 2026)** (`results/nirai_gate_melb2_heldout_q10.txt`, `scripts/gate_melb2_eval.py`). First 50,000 reads, native-barcode kit, Q<10 labels from the public calls. CNN AUC 0.77 to 0.79 (3 seeds); at 98% good kept it catches 17% of low reads, below the 44% mean on earlier native-barcode runs. Extra RDH275 fail reads add about 0.02 AUC, within seed noise.
- [x] **Triage variant-calling test on two more isolates (23 to 24 Nov 2026)** (`results/nirai_triage_variant_policies_rdh275.txt`, `results/nirai_triage_variant_policies_melb2.txt`). RDH275 (first 8,000 reads, 12x) and melb2 / ATCC 17802 (first 50,000 reads, 10.7x, public hac calls): triage is at or above first-come and random at equal bases in every row; margins are small (0.07 to 0.4 SNP F1 points over random on melb2).
- [x] `--index-chosen-only` repeated on R9.4 (D1 E. coli): wall time 287 to 260 s, peak memory 3.26 to 2.69 GB, reads with an overlap 19,673 to 19,635.

## Limits

- Rawsamble overlaps same-strand reads only, so overlap depth is about half of total depth.
- One isolate, one caller. No time or energy measurement on low-resource hardware yet.
- Reads under about 1 kb are almost never overlapped, so they are left out of triage and always basecalled. Triage works best when reads are 2 kb or longer and the target depth is about 10 or more.
- Library kit and run effects are large: the gate is only shown on native-barcode R10.4.1 MinION runs (leave-one-run-out); rapid-barcode failed; the ligation kit on PromethION (HG002) ranks reads with AUC 0.80 to 0.93 without a threshold test (see Done), and the gate was not tested beyond that.
- Pass-heavy runs hold few fail reads, so the gate saves little there. Time and energy savings are not measured yet (RAPL is now readable; the basecall-everything against Nirai comparison is to do).

## Layout

- `nirai/` the package (gate, triage, CLI); `tests/`
- `scripts/` experiment code (paths are absolute and point to the author's machine; set `KROOT` and edit `P`/`REF` constants to rerun).
- `results/` plain-text outputs quoted above.
- `docs/` design notes (`design_light_basecaller_shared_frontend.md`: shared front end for the seeder and a light basecaller).

## Dependencies

RawHash2 / Rawsamble (https://github.com/CMU-SAFARI/RawHash, GPLv3; the online-mode build used here lives on a private fork and is not included), Dorado, minimap2, miniasm, Flye, pysam (bundled samtools/bcftools), numpy, pandas, scikit-learn.

## Related work

Rawsamble (Bioinformatics 2026), HARICOT (bioRxiv 2026, offline raw-signal assembly), TargetCall (pre-basecalling filtering against a target reference), BOSS-RUNS/AEONS (adaptive sampling with basecalled reads).
