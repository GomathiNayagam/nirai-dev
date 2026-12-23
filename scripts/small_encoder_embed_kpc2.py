"""student embeddings of all KPC2 reads (run-once, release windows) + encoder speed vs v4 on the same 300 reads (4 threads on CPUs 0-3 = 2 physical cores)"""
import os, sys, time, pickle, numpy as np, pod5, torch
sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.seeder as SD; from student import Student
PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); EM, NS = pickle.load(open(PD + 'moves/emb_run_once_31422.pkl', 'rb'))
S = Student(); S.load_state_dict(torch.load('student_half.pt')); S.eval(); sd = SD.Seeder(threads=12, hnsw_ef=0); T = sd.net; out = {}; X = []; cs = []; t0 = time.time(); sd.net = S
with pod5.Reader(PD + 'pooled.pod5') as rd:
    for r in rd.reads(selection=list(NS), missing_ok=True):
        n = str(r.read_id); x = SD.normalize(r.signal); e, c = sd._embed_once(x); out[n] = e.astype(EM[n].dtype); assert len(e) == len(EM[n]) and len(x) == NS[n]
        if len(X) < 300: X.append(x)
        if len(e) and len(cs) < 5000: cs.append((e * EM[n]).sum(1).mean())
print(f'{len(out)} of {len(NS)} reads embedded in {time.time()-t0:.0f} s; KPC2 cosine to v4: {np.mean(cs):.3f}', flush=True); assert len(out) == len(NS)
pickle.dump((out, NS), open('emb_student.pkl', 'wb')); os.sched_setaffinity(0, {0, 1, 2, 3}); torch.set_num_threads(4)
for rep in range(2):
    for k, net in (('v4', T), ('student', S)):
        sd.net = net; t = time.time(); [sd._embed_once(x) for x in X]; print(f'{k}: whole encoder step {(time.time()-t)/300*1e3:.1f} ms/read (mean {np.mean([len(x) for x in X])/1e3:.0f}k samples)', flush=True)
