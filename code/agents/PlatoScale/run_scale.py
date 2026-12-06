"""One short-lived process per student; six three-core workers share the dedicated H100."""
import argparse, concurrent.futures as cf, ctypes, fcntl, gc, json, os, queue, subprocess, sys, time
from pathlib import Path
A=Path('/home/team06/wg/agents/PlatoScale'); R=Path('/home/team06/wg/results/PlatoScale')

def worker(name,cores):
    os.sched_setaffinity(0,list(map(int,cores.split(','))))
    import torch
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    if (R/'raw'/f'{name}.jsonl').is_file():return
    if os.environ['CUDA_VISIBLE_DEVICES']!='5':raise RuntimeError('wrong GPU')
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(10.5*1024**3/total,0)
    torch.backends.cuda.matmul.allow_tf32=False
    if not name.startswith('ctrl'):
        from scale_train import train_one
        train_one(name,A,R,3); gc.collect(); ctypes.CDLL(None).malloc_trim(0)
    torch.cuda.empty_cache()
    from scale_score import score_one
    score_one(name,A,R,3,'cuda:0');torch.cuda.synchronize()
    print('peak_reserved_GiB',torch.cuda.max_memory_reserved()/1024**3,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--name');p.add_argument('--cores');a=p.parse_args()
    if a.name:return worker(a.name,a.cores)
    jobs=[name for name in ['ctrl135','ctrl360',*json.loads((A/'design.json').read_text())] if not (R/'raw'/f'{name}.jsonl').exists()]
    R.mkdir(exist_ok=True);(R/'workers').mkdir(exist_ok=True)
    unique={}
    for cpu in sorted(os.sched_getaffinity(0)):
        f=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology');k=tuple((f/x).read_text().strip() for x in ('physical_package_id','core_id'))
        unique.setdefault(k,cpu)
    cores=list(unique.values()); assert len(cores)>=18
    pool=queue.Queue()
    for i in range(0,18,3):pool.put(','.join(map(str,cores[i:i+3])))
    def run(name):
        cpus=pool.get();log=R/'workers'/f'{name}.log'
        try:
            with log.open('a') as f:
                code=subprocess.call([sys.executable,'-u',str(A/'run_scale.py'),'--name',name,'--cores',cpus],stdout=f,stderr=f)
            if code:
                error=f'{name} exited {code}: '+log.read_text()[-2400:];print(error,flush=True);raise RuntimeError(error)
            return name
        finally:pool.put(cpus)
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        tasks=[ex.submit(run,name) for name in jobs];done=0
        for task in cf.as_completed(tasks):
            try:name=task.result()
            except Exception:
                for t in tasks:t.cancel()
                raise
            done+=1;print('SCALE DONE',done,'of',len(tasks),name,flush=True)
            if done==10:print('FIRST WAVE READY',flush=True)
    print('SCALE ALL MODELS COMPLETE',flush=True)

if __name__=='__main__':main()
