from pathlib import Path
import subprocess,tarfile,json,hashlib
root=Path('fixed')
root.mkdir(exist_ok=True)
rev='d27162d8b7d006e997cb9de6b719bc5a055479fb'
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
meta=json.load(open('tmp/huiwon.ds'))
assert meta['sha']==rev
for task in tasks:
    path,=[v['rfilename'] for v in meta['siblings'] if v['rfilename'].startswith('target/atomic/'+task+'/') and v['rfilename'].endswith('/lerobot.tar')]
    subprocess.run(['hf','download','huiwon/robocasa365',path,'--repo-type','dataset','--revision',rev,'--local-dir','coffee'],check=True)
    tar=Path('coffee')/path
    with tar.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    print(task,path,sha,flush=True)
    dest=root/task
    if not (dest/'verified').exists():
        dest.mkdir(exist_ok=True)
        with tarfile.open(tar) as t:t.extractall(dest,members=(m for m in t if m.isfile() and m.name.endswith(('.json','.jsonl','.npz','.gz','.mp4','.parquet'))),filter='data')
        (dest/'verified').write_text(sha)
    info=json.load(open(dest/'lerobot/meta/info.json'))
    print(task,info['total_episodes'],info['fps'],flush=True)
