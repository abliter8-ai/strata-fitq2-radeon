#!/usr/bin/env python3
"""Run the same real prompts on each FITQ2 pack and retain per-request results locally."""
import argparse
from decimal import Decimal
import re
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from select_gpu import isolate
from stage import HERE, TIERS, stage, subset

def decoder(path):
    model = json.loads(path.read_text())
    if model['decoder']['type'] != 'ByteLevel':
        raise ValueError('Expected the pinned ByteLevel tokenizer')
    chars = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    remap = {chr(i):i for i in chars}
    remap.update({chr(256+j):i for j,i in enumerate(i for i in range(256) if i not in chars)})
    vocab = {idx:word for word,idx in model['model']['vocab'].items()}
    special = {x['id']:x['content'] for x in model['added_tokens']}
    def decode(ids):
        pieces = []
        for i in ids:
            if i == 2:
                break
            if i in special:
                pieces.append(special[i].encode())
            else:
                pieces.append(bytes(remap[c] for c in vocab[i]))
        return b''.join(pieces).decode('utf-8',errors='replace').strip()
    return decode

def score(case, answer):
    expected=case['expected']
    if expected is None:
        return None
    if case.get('category')=='applied':
        answer=answer.split('\n',1)[0].strip()
    fmt=case.get('format','exact')
    if fmt=='number':
        return bool(re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)',answer)) and Decimal(answer)==Decimal(expected)
    if fmt=='json' or case['id']=='format':
        try:
            target=json.loads(expected) if isinstance(expected,str) else expected
            return json.dumps(json.loads(answer),sort_keys=True)==json.dumps(target,sort_keys=True)
        except ValueError:
            return False
    if fmt=='text':
        return answer.casefold()==expected.casefold()
    return answer==expected

def request(proc, case, limit, decode, seed):
    ids=case['ids']
    start=time.monotonic()
    quality=case['expected'] is not None
    settings=(f'temperature=1 top_k=-1 top_p=1 min_p=0.005 seed={seed}' if quality else 'temperature=0 seed=123')
    proc.stdin.write(f'GEN {limit} {settings} '+','.join(map(str,ids))+'\n')
    proc.stdin.flush()
    first=None
    tokens=[]
    route=paired=None
    for line in proc.stdout:
        parts=line.split()
        if not parts:
            continue
        if parts[0]=='T':
            if first is None:
                first=time.monotonic()
            tokens.append(int(parts[1]))
        elif parts[0]=='PAIRED':
            paired=list(map(int,parts[1:]))
        elif parts[0]=='ROUTING':
            route=list(map(int,parts[1:]))
        elif parts[0]=='DONE':
            if not tokens or first is None or int(parts[1])!=len(tokens) or parts[5]=='stopped' or route is None:
                raise RuntimeError('Incomplete generation or missing routing statistics: '+line)
            elapsed=time.monotonic()-start
            count,n=int(parts[1]),int(parts[2])
            pp_ms,tg_ms=float(parts[3]),float(parts[4])
            acc,drafted,cached=map(int,parts[6:9])
            hits,misses,fetched,reads,look,look_ok=route
            if n!=len(ids) or cached or count>limit or (quality and (not paired or paired[0]!=count)):
                raise RuntimeError('Prompt, cache or sampled output mismatch')
            close=tokens.index(35) if 35 in tokens else None
            if quality and close is not None and close>1024:
                raise RuntimeError('Thinking limit exceeded')
            visible=tokens[close+1:] if close is not None else ([] if tokens[0]==34 else tokens)
            answer=decode(visible)
            correct=score(case,answer)
            if quality:
                correct=correct and tokens[0]==34 and close is not None and parts[5]=='stop'
            return dict(id=case['id'],answer=answer,ids=visible,correct=correct,finish=parts[5],
                        category=case.get('category','quick'),thinking=close if quality else 0,
                        forced_close=bool(paired[1]) if paired else False,
                        prompt=n,cached=cached,generated=count,wall_s=round(elapsed,4),
                        ttft_ms=round((first-start)*1000,2),
                        prefill_tok_s=round(1000*(n-cached)/pp_ms,2) if pp_ms else None,
                        decode_tok_s=round(1000*(count-1)/tg_ms,2) if count>1 and tg_ms>0 else None,
                        mtp_accepted=acc,mtp_attempted=drafted,lookup_drafts=look,lookup_accepted=look_ok,
                        hit_pct=round(100*hits/(hits+misses),2) if hits+misses else None,
                        fetched_bytes=fetched,file_reads=reads)
    raise RuntimeError('The engine closed during '+case['id'])

def run_case(opts, env, tier, bread, depth, cases, decode, out, baseline):
    path=opts.models/tier
    label=f'{tier}-'+('bread' if bread else 'base')+'-d'+str(depth)
    logfile=out/(label+'.log')
    cmd=[str(HERE/'build/strata-nemochonk'),'serve','--model',str(path/('Mistral5-Nemochonk-Nano-FITQ2-'+tier+'.strata')),
         '--ctx',str(opts.context),'--tmax',str(opts.chunk),'--cpu-experts','0','--prefix-cache','0','--no-look','--no-pred']
    if opts.simulate:
        cmd+=['--vram-gib',str(opts.simulate-1),'--ram-gib','0']
    else:
        cmd+=['--vram-reserve-mib','1024','--ram-gib',str(opts.ram_gib)]
    if bread:
        cmd+=['--breadchonk',str(opts.models/'adapter_model.safetensors')]
    if depth:
        cmd+=['--spec','1','--s125',str(path/'s125.strata')]
    else:
        cmd+=['--spec','0','--no-mtp']
    env=dict(env,NCX_S125_DEPTH=str(max(1,depth)),NCX_S125_PCUT='0')
    print('Loading',label,flush=True)
    t0=time.monotonic()
    samples=[]
    with logfile.open('w') as err:
        proc=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                              text=True,bufsize=1)
        try:
            for line in proc.stdout:
                if line.startswith('READY '):
                    if int(line.split()[1]) != opts.context:
                        raise RuntimeError('Engine changed the requested context')
                    break
            else:
                raise RuntimeError('Model load failed')
            load_s=round(time.monotonic()-t0,2)
            diagnostics=logfile.read_text()
            if 'PEFT rank 3 on 0 projections' not in diagnostics:
                raise RuntimeError('Unexpected built-in adapter')
            if not bread and 'BreadChonk rsLoRA loaded' in diagnostics:
                raise RuntimeError('Unexpected BreadChonk attachment')
            if bread and 'BreadChonk rsLoRA loaded 88/88' not in diagnostics:
                raise RuntimeError('Incomplete BreadChonk attachment')
            if 'routing prior loaded' not in diagnostics and 'prior loaded (' not in diagnostics:
                raise RuntimeError('Missing expert routing counts')
            if depth and 's125 MTP ready' not in diagnostics:
                raise RuntimeError('Missing s125 head')
            for line in diagnostics.splitlines():
                if any(s in line for s in ('experts: POOL','FITQ2 cold experts','BreadChonk rsLoRA','s125 MTP ready','PEFT rank')):
                    print(line,flush=True)
            for case in cases:
                row=request(proc,case,opts.tokens if case['expected'] is None else 2048,decode,opts.quality or 101)
                key=(tier,bread,case['id'])
                if case['id']=='long' and depth==0:
                    baseline[key]=row['ids']
                elif case['id']=='long':
                    ref=baseline[key]
                    row['matches_plain']=ref==row['ids']
                    if not row['matches_plain']:
                        row['diverged_at']=next((i for i,(a,b) in enumerate(zip(ref,row['ids'])) if a!=b),
                                                min(len(ref),len(row['ids'])))
                if depth and case['id']!='long' and not row['mtp_attempted']:
                    raise RuntimeError('Expected sampled MTP proposals')
                samples.append(row)
                print(' ',case['id'],repr(row['answer'][:105]),flush=True)
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            if proc.wait(timeout=45):
                raise RuntimeError('Engine shutdown failed')
        except Exception:
            print('See',logfile,file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    entry=dict(label=label,tier=tier,breadchonk=bread,depth=depth,load_s=load_s,samples=samples)
    (out/(label+'.json')).write_text(json.dumps(entry,indent=2)+'\n')
    return entry

def summary(rows):
    if not any(x['id']=='long' for x in rows[0]['samples']):
        lines=['Run | General /36 | Applied /12 | Closed at limit | Incomplete | Drafts accepted/tried',
               '---|---:|---:|---:|---:|---:']
        for run in rows:
            samples=run['samples']
            applied=sum(x['correct'] for x in samples if x['category']=='applied')
            general=sum(x['correct'] for x in samples)-applied
            forced=sum(x['forced_close'] for x in samples)
            incomplete=sum(not x['answer'] or x['finish']!='stop' for x in samples)
            acc=sum(x['mtp_accepted'] for x in samples)
            attempts=sum(x['mtp_attempted'] for x in samples)
            lines.append(f"{run['label']} | {general} | {applied} | {forced} | {incomplete} | {acc}/{attempts}")
        return '\n'.join(lines)+'\n'
    lines=['Run | Correct | Prefill | Decode | TTFT ms | Hit % | MiB/token | File reads | MTP accepted/tried | Greedy match',
           '---|---:|---:|---:|---:|---:|---:|---:|---:|---']
    for r in rows:
        samples=r['samples']
        scored=[a['correct'] for a in samples if a['correct'] is not None]
        x=next(a for a in samples if a['id']=='long')
        draft=f"{x['mtp_accepted']}/{x['mtp_attempted']}"
        match='baseline' if not r['depth'] else ('yes' if x['matches_plain'] else 'NO')
        if r['depth'] and not x['mtp_attempted']:
            match+=' (no long drafts)'
        amount=x['fetched_bytes']/max(1,x['generated']-1)/(1<<20)
        lines.append(' | '.join(map(str,[r['label'],f'{sum(scored)}/{len(scored)}',x['prefill_tok_s'],x['decode_tok_s'],
                                           x['ttft_ms'],x['hit_pct'],round(amount,2),x['file_reads'],draft,match])))
    return '\n'.join(lines)+'\n'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',type=Path,default=HERE/'models')
    parser.add_argument('--tier',choices=list(TIERS))
    parser.add_argument('--breadchonk',action='store_true',help='also run the adapter on each requested tier')
    parser.add_argument('--quality',nargs='?',type=int,const=101,choices=[101,202,303],
                        help='run 36 general and 12 applied questions at one seed (default 101)')
    parser.add_argument('--depths',nargs='+',type=int,choices=[0,1,2])
    parser.add_argument('--context',type=int,choices=[8192,32768,65536,131072,262144,524288,1048576],
                        default=131072,help='allocated context in tokens (default 128K)')
    parser.add_argument('--chunk',type=int,choices=[256,512,1024],default=512)
    parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--prompt-tokens',type=int,default=512)
    parser.add_argument('--ram-gib',type=int,default=33,help='pinned expert ceiling, reduced dynamically to keep 6 GiB free')
    parser.add_argument('--simulate',type=int,choices=[16,24],help='8060S only. Bound GPU memory, omit pinned duplicate')
    parser.add_argument('--heat',action='store_true',help='compare frequency-aware admission with default LRU')
    parser.add_argument('--offline',action='store_true',help='verify staged files without network access')
    a=parser.parse_args()
    if not 16<=a.tokens<=1024 or not 64<=a.prompt_tokens<=min(a.context-a.tokens,65536) or not 0<=a.ram_gib<=64:
        parser.error('Choose 16–1024 output tokens, a prompt that fits the allocated context up to 64K and 0–64 GiB of RAM')
    a.models=a.models.resolve()
    env=os.environ.copy()
    arch,bus,vram=isolate(str(HERE/'build/fitq2-test'),env)
    if (HERE/'build/target').read_text().strip()!=arch:
        parser.error('Engine target differs from selected GPU. Rebuild with GPU_ARCH='+arch)
    if (arch=='gfx1151') != bool(a.simulate):
        parser.error('Use --simulate 16 or --simulate 24 only on the 8060S')
    card_gib=a.simulate or vram/2**30
    if card_gib < 15:
        parser.error('This comparison requires a 16 GB or larger device')
    print(f'Selected {arch}, {card_gib:.1f} GiB, context {a.context:,}',flush=True)
    tiers=[TIERS[a.tier]] if a.tier else list(TIERS.values())
    depths=sorted(set(a.depths or [2])) if a.quality else sorted(set(a.depths or [1,2])|{0})
    if a.prompt_tokens+a.tokens > a.context:
        parser.error('Prompt and completion must fit in the requested context')
    stage(a.models,subset(tiers,a.breadchonk,any(depths)),a.offline)
    env.update(NCX_POOL_HEAT=str(int(a.heat)),NCX_EXL3_COUNTS=str(HERE/'profiles/public_expert_counts.tsv'),
               NCX_FITQ2_STATS='1',NCX_PP_CHUNK='0')
    if a.simulate:
        env['NCX_UMA_CAP']='1'
    if a.quality:
        cases=json.loads((HERE/'quality.json').read_text())
    else:
        cases=json.loads((HERE/'prompts.json').read_text())
        long=next(c for c in cases if c['id']=='long')
        context=json.loads((HERE/'passage.json').read_text())
        pad=a.prompt_tokens-len(long['ids'])
        long['ids']=long['ids'][:2]+(context*(1+pad//len(context)))[:pad]+long['ids'][2:]
    decode=decoder(a.models/'tokenizer.json')
    (HERE/'results').mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='compare-',dir=HERE/'results'))
    print('Writing local results to',out,flush=True)
    engine=subprocess.check_output([str(HERE/'build/strata-nemochonk'),'--version'],env=env,text=True).strip()
    info=dict(arch=arch,reported_gib=round(vram/2**30,2),engine=engine,chunk=a.chunk,context=a.context,
              quality_seed=a.quality or 101,quality_temperature=1.0,quality_top_p=1.0,quality_min_p=0.005,
              quality_top_k=-1,reasoning_effort='high',thinking_limit=1024,output_limit=2048,
              depth_settings=depths,built_in_lora=False,quality_only=bool(a.quality),
              timing_prompt_tokens=None if a.quality else a.prompt_tokens,timing_output_limit=None if a.quality else a.tokens,
              heat=a.heat,ram_ceiling=0 if a.simulate else a.ram_gib,
              simulated_gib=a.simulate,prompt_hash=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest())
    (out/'settings.json').write_text(json.dumps(info,indent=2)+'\n')
    results=[]
    baseline={}
    for bread in ([False,True] if a.breadchonk else [False]):
        for tier in tiers:
            for depth in depths:
                results.append(run_case(a,env,tier,bread,depth,cases,decode,out,baseline))
                (out/'summary.md').write_text(summary(results))
    print(summary(results))
    print('Completed. Review the answers and summary in',out)

if __name__=='__main__':
    main()
