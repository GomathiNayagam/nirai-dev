# Design note: a light-weight basecaller that uses the seeder (shared front end)

Status: idea, not built (written 6 Dec 2026). Nothing here is measured unless a result file is named. Frozen v4 seeder weights are never modified; everything below produces NEW models.

## Goal
After Nirai chooses reads, spend less on basecalling them by re-using what the seeder already computes. Three options were chosen (README To do, top):
1. Cheap basecaller (Dorado fast) plus depth: errors average out where the seeder says depth is at least D.
2. Tiered: fast model in well-covered regions, hac/sup only in thin regions or for low-confidence reads.
3. **This note: shared front end** (one trunk, two heads).

Options 1 and 2 are tested first (`scripts/kpc2_fast_vs_hac.py`, result `results/nirai_kpc2_fast_vs_hac.txt`). Option 3 only matters if fast calls plus depth are good enough.

## Why a shared front end
- The seeder encoder is 333k parameters: five stride-2 convolutions (32, 64, 96, 128, 128 channels), pooling to 8 positions, linear layer to 64 numbers. Input: 2000-sample windows at stride 500.
- Encoding is 75% of the seeder's run time (`results/nirai_seeder_vs_dorado_melb2.txt`: encode 419 s of 558 s for 20,000 reads on 4 cores). The whole seeder costs about 52% of Dorado fast in time and 55% in energy above idle, so triage only pays against `fast` when it skips more than about that share of bases.
- Windows overlap: stride 500 with 2000-sample windows means every sample goes through the network about 4 times. A trunk run ONCE over the whole read, with a head that pools features over windows, could cut the encoder work by up to about 4x (estimate, untested). This would make the seeder cheaper even without any basecalling head.
- A basecaller starts with convolutions on the same raw signal. If one trunk feeds both, chosen reads do not repeat that work.

## Design A: new joint model (v6, new weights)
- Trunk: fully convolutional layers over the whole read (a few stride-2 steps; about one frame per base after downsampling).
- Embedding head: pools trunk features over a 2000-sample window and outputs a 64-number unit vector. Loss: the current InfoNCE (same reference position in different reads = positive; same read 300 to 800 bases away = hard negative), same augmentations (stretch 0.65 to 1.6, noise, gain).
- Basecalling head: small recurrent or convolutional layers with a CTC loss. Labels already exist: Dorado move tables plus reference sequence for bacteria (melb2), human (HG002) and yeast (`scripts/overlap_prep.py`, `hg002_label.py`).
- Run time: trunk on every read (needed for the seeder anyway); basecalling head only on chosen reads.
- Constraints: this machine has no GPU. The seeder alone trained in about 11 minutes of CPU for 3,000 steps (v1). A basecaller near Dorado fast quality needs far more data and compute. Likely needs a GPU or cluster.
- Risk: the two losses may pull the shared layers apart and lower overlap recall; the small basecaller may be less accurate than Dorado fast. Mitigation: first build the encoder-only version (trunk plus embedding head) and require it to match v4 before adding the basecalling head.

## Design B: embedding head on a basecaller's own front end
- Train only an embedding head on features from the early layers of an existing basecaller (for example Dorado fast), early layers frozen. No basecaller training.
- Skipped reads would still pay for those early layers, so it pays only if the early layers are cheap compared with the rest of the model. Not measured. Unknown: whether Dorado's model files and internals can be used this way, and under which licence. Check before any work.

## Acceptance tests (in order)
1. Encoder-only trunk vs v4 on the same tests: held-out chunk retrieval, pair precision/recall on KPC2, yeast and human chr20 (`results/nirai_overlap_seeder_kpc2*.txt`, `nirai_seeder_yeast.txt`, `nirai_fan_norm_test.txt`), and triage savings (`results/nirai_kpc2_regions.txt`). Must stay reference-free and organism-agnostic with one setting.
2. Measured encoder time per 1,000 reads against v4 on 4 cores, 8 GB.
3. For Design B: share of Dorado fast run time spent in its front end.
4. Only then: basecalling head, variant F1 on chosen reads against fast and hac (`results/nirai_kpc2_fast_vs_hac.txt` is the baseline to beat).

## Open questions
- Fast-model accuracy at these depths, especially homopolymers and methylation contexts that consensus cannot fix.
- Cost of the uncapped chain step (`MAXM`), and whether the 40-match cap should stay (`results/nirai_triage_seeder_payoff_kpc2_v4_nocap.txt`).
- A clinical endpoint on the chosen reads: species call and resistance-gene detection.
