#!/bin/bash
export PATH=/home/sgomathi/miniconda3/bin:$PATH PYTHONPATH=/home/sgomathi/nirai:/home/sgomathi/rawsamble_work/pylibs
cd ~/rawsamble_work/energyhac; D=/home/sgomathi/rawsamble_work/dorado_dl/bin/bin/dorado; H=/home/sgomathi/rawsamble_work/dorado_dl/models/dna_r10.4.1_e8.2_400bps_hac@v6.0.0
sleep 60; python3 meter.py idle_before sleep 120
python3 meter.py B_triage_hac taskset -c 0,2,4,6 python3 -c "from nirai.cli import main; main()" run stream.pod5 -o runB -D 5 --model $H --dorado $D --device cpu --gate off --no-merge --threads 4
sleep 120
python3 meter.py A_all_hac taskset -c 0,2,4,6 $D basecaller $H stream.pod5 --device cpu --emit-moves > A.bam 2> A.err
sleep 120; python3 meter.py hac_4cores_after taskset -c 0,2,4,6 $D basecaller $H pilot.pod5 --device cpu --emit-moves > p4b.bam 2> p4b.err
python3 meter.py idle_after sleep 120
echo EXIT 0
