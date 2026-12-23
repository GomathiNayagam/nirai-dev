# Close-pair mix: summary of kept results (2026-12-17)
Full tables: ~/thusumbu/proposal_nsf_bio_core/11_close_pair_mix_results.md. Raw logs in this folder:
nirai_strepmix.txt, nirai_klebmix.txt (incl. r20 + assembly), nirai_klebmix_polish.txt, nirai_gutmix.txt,
nirai_unlabelled_downstream.txt, nirai_overlap_check_cross_species.txt, nirai_strepmix_ani.txt.

- ANI of abundant/rare pairs: gut 82.1%, strep 89.7%, Klebsiella 94.8%.
- Cross-species overlaps are real shared regions; share of pathogen reads affected: 0.2% (82%), ~6% (90%), 40-43% (95%).
- Strep (90%): triage protects the pathogen (6x, D=5: SNP F1 93.2 vs 79.6-81.9 same bases; 33% saved).
- Klebsiella (95%) 6x: triage is level with random; same-species oracle fully protects (D=5: 13% saved, F1 = all reads).
- Gut (82%): safe, small saving (5.1% at D=5), short reads.
- Klebsiella 20x+20x assembly (Flye, labelled pathogen reads, errors/100kb before -> after Dorado polish):
  all reads 2.0->1.5 | D=5 triage 22.0->8.4 (6 contigs) | D=5 first-come/random 15.7->8.1, 16.1->8.0 | D=5 oracle 2.1->0.7
  | D=10 triage 2.6->0.7 | D=10 first-come/random 3.2->1.2, 2.7->1.0. D=10 + polish matches all reads (15.5% saved); D=5 too thin for assembly.
- Unlabelled downstream (best-hit species split): variant F1 within ~0.4-0.8 SNP points of labelled.
- Caveats: one mix and one seed per pair; species labels used for the assembly; 12x draft error gap (22 vs 16) vanishes after polishing.
- Simulated reference-based adaptive sampling (500-base prefix, depth cap, species from prefix): saves more than Nirai at the same pathogen quality
  (strep 6x: cap 10 saves 59.4%, SNP F1 93.9 vs Nirai D=5 33%, 93.2; Klebsiella 6x: 39.1%, 95.3 vs Nirai 24.7%, 89.8; Klebsiella 20x: 52.3%, 99.81 vs 39.1%, 99.91).
  Optimistic baseline, needs both references, ignores pore-time savings. Full table: 11_close_pair_mix_results.md section 4d.
