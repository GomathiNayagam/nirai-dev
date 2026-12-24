"""meter.py TAG cmd...: wall time + CPU-package energy (RAPL, read every 5 s so the counter never wraps unseen) + peak memory of the command"""
import sys,time,subprocess,resource,json
P='/sys/class/powercap/intel-rapl:0/'; M=int(open(P+'max_energy_range_uj').read()); g=lambda:int(open(P+'energy_uj').read())
tag=sys.argv[1]; e=g(); J=0; t=time.time(); p=subprocess.Popen(sys.argv[2:])
while True:
    try: p.wait(5); done=True
    except subprocess.TimeoutExpired: done=False
    n=g(); J+=(n-e)%M; e=n; print(tag,round(time.time()-t,1),round(J/1e9,4),file=open(f"trace_{tag}.txt","a"))
    if done: break
w=time.time()-t; u=resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps(dict(tag=tag,rc=p.returncode,wall_s=round(w,1),kJ=round(J/1e9,3),W=round(J/1e6/w,1),cpu_s=round(u.ru_utime+u.ru_stime),peakGB=round(u.ru_maxrss/1048576,1))),flush=True,file=open("meter.log","a"))
