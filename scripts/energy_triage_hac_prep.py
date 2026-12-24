"""first 20,000 K. variicola AJ292 reads of the run (all reads, also those without a public call) in arrival order -> stream.pod5; 200 spread reads -> pilot.pod5"""
import pod5, glob, os
R=os.path.expanduser('~/rawsamble_work/varied/AJ292_KVAR/raw'); fs=glob.glob(R+'/**/*.pod5',recursive=True); o=[]
for f in fs:
    with pod5.Reader(f) as rd: o+=[(r.start_sample,str(r.read_id),r.num_samples) for r in rd.reads()]
o.sort(); o=o[:20000]; want={x[1] for x in o}; rec={}
for f in fs:
    with pod5.Reader(f) as rd:
        ids=[i for i in map(str,rd.read_ids) if i in want]
        if ids:
            for r in rd.reads(selection=ids): rec[str(r.read_id)]=r.to_read()
def w(p,ids):
    if os.path.exists(p): os.remove(p)
    with pod5.Writer(p) as wr:
        for i in range(0,len(ids),500): wr.add_reads([rec[n] for n in ids[i:i+500]])
w('stream.pod5',[x[1] for x in o]); w('pilot.pod5',[x[1] for x in o[50::100]])
L={x[1]:x[2] for x in o}; print('stream',len(o),sum(L.values()),'pilot',len(o[50::100]),sum(L[x[1]] for x in o[50::100]), 'kit', {str(r.run_info.sequencing_kit) for r in rec.values()})
