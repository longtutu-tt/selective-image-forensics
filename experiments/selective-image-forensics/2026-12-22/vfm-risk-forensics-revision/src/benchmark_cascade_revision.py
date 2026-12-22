"""Resident-model end-to-end latency on a fixed 5%-fake WeChat stream."""
import sys,os,json,gc,time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
sys.path.insert(0,os.environ.get('VFM_TIMM_PATH',str(Path(__file__).resolve().parent.parent/'deps')))
sys.path.append('D:/source-event-study/venv/Lib/site-packages')
import numpy as np
from revision_common import *
import torch,open_clip
from safetensors import safe_open
from PIL import Image
from degradations import five_native_crops
from run_cascade_revision import uniform

def bigg():
    root=Path('D:/research/cache/pe_core_bigg_448')
    cfg=json.loads((root/'open_clip_config.json').read_text())['model_cfg']
    with torch.device('meta'):full=open_clip.model.CustomTextCLIP(embed_dim=cfg['embed_dim'],vision_cfg=cfg['vision_cfg'],text_cfg=cfg['text_cfg'])
    visual=full.visual;del full
    open_clip.model.convert_weights_to_fp16(visual);visual.to_empty(device='cuda')
    dest=dict(visual.named_parameters());dest.update(dict(visual.named_buffers()));count=0
    with safe_open(str(root/'open_clip_model.safetensors'),framework='pt',device='cpu') as sf:
        for key in sf.keys():
            if key.startswith('visual.') and key[7:] in dest:
                p=dest[key[7:]];p.data.copy_(sf.get_tensor(key).to(device='cuda',dtype=p.dtype));count+=1
    assert count==621
    rope=getattr(getattr(visual,'trunk',None),'rope',None)
    if rope is not None:
        if hasattr(rope,'init_non_persistent_buffers'):rope.init_non_persistent_buffers()
        elif getattr(rope,'pos_embed',None) is not None:
            # timm 1.0.22 constructs this non-persistent buffer on meta.
            # to_empty cannot recover its values from the checkpoint.
            rope.pos_embed=rope._get_pos_embed_values(rope.feat_shape,device='cuda',dtype=rope.pos_embed.dtype)
        else:raise RuntimeError('Unsupported rotary buffer initialization')
    return visual.eval()

@torch.inference_mode()
def infer(model,image,size):
    arr=np.stack([np.asarray(x,dtype=np.uint8) for x in five_native_crops(image,size)])
    x=torch.from_numpy(arr).to('cuda').permute(0,3,1,2).to(torch.float16).div_(255).sub_(.5).div_(.5)
    with torch.autocast('cuda',dtype=torch.float16):z=torch.nn.functional.normalize(model(x).float(),dim=-1).mean(dim=0)
    return torch.nn.functional.normalize(z,dim=0).cpu().numpy()[None,:]

def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=True
    manifest=json.loads((ROOT/'data/real_wechat_200/matched_manifest.json').read_text('utf8'))
    rng=np.random.default_rng(20261222);y=np.array([r['label'] for r in manifest]);ix=np.r_[rng.choice(np.flatnonzero(y==0),76,False),rng.choice(np.flatnonzero(y==1),4,False)];rng.shuffle(ix)
    (REV/'private/latency_indices.json').write_text(json.dumps(ix.tolist()),'utf8')
    plans=json.loads((OUT/'cascade_plans.json').read_text());bs=models();ml=bs[('photo_grouped','pe')][None];mg=bs[('photo_grouped','pebigg')][None]
    cfg={method:plans[f'photo_grouped|None|{method}|0.2|margin'] for method in ['Raw','DiffCal']}
    print('Loading resident models',flush=True);t=time.time();g=bigg();print('bigG loaded',round(time.time()-t,2),flush=True)
    local=next(Path('D:/research/cache/hf/hub/models--timm--PE-Core-L-14-336/snapshots').iterdir())
    full,_,_=open_clip.create_model_and_transforms('local-dir:'+str(local));l=full.visual.to('cuda',dtype=torch.float16).eval();del full;gc.collect();torch.cuda.empty_cache()
    print('Both resident. GPU MB',torch.cuda.memory_allocated()/1e6,flush=True)
    im=Image.open(ROOT/'data/real_wechat_200/images'/manifest[ix[0]]['filename']).convert('RGB')
    for _ in range(3):infer(l,im,336);infer(g,im,448)
    cache=np.load(ROOT/'features/real_wechat_200_all_models.npz');cos=[]
    for i in ix[:3]:
        im=Image.open(ROOT/'data/real_wechat_200/images'/manifest[i]['filename']).convert('RGB')
        cos.append([float(infer(l,im,336)[0]@cache['pe_wx'][i]),float(infer(g,im,448)[0]@cache['pebigg_wx'][i])])
    assert np.min(cos)>.9995,cos
    def zscore(mp,z,method,stage):
        a=0. if method=='Raw' else 1.;p=cfg[method];return float((score(mp,z,a)[0]-p['mu_'+stage])/p['sd_'+stage])
    rows=[];strategies=['PE-L','bigG','Raw-margin20','DiffCal-margin20','DiffCal-random20']
    for pos,i in enumerate(ix):
        r=manifest[i];p=ROOT/'data/real_wechat_200/images'/r['filename']
        for strategy in rng.permutation(strategies):
            torch.cuda.synchronize();start=time.perf_counter()
            with Image.open(p) as image:im=image.convert('RGB')
            method='Raw' if strategy.startswith('Raw') else 'DiffCal';called=False
            if strategy=='bigG':infer(g,im,448);called=True
            else:
                zl=infer(l,im,336)
                if strategy!='PE-L':
                    sl=zscore(ml,zl,method,'l');plan=cfg[method]
                    called=(abs(sl-plan['center'])<=plan['width']) if 'margin' in strategy else uniform([r['sample_id']])[0]<.2
                    if called:sg=zscore(mg,infer(g,im,448),method,'g')
                    else:sg=sl
                    decision=sg>plan['tau']
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            rows.append(dict(strategy=strategy,position=pos,label=int(r['label']),milliseconds=elapsed,called=bool(called)))
        with (REV/'private/latency_recovery.json').open('w') as f:json.dump(rows,f)
        if (pos+1)%10==0:print('Timed',pos+1,'/80',flush=True)
    with (REV/'private/latency_per_image.json').open('w') as f:json.dump(rows,f)
    summ=[]
    for strategy in strategies:
        r=[x for x in rows if x['strategy']==strategy];v=np.array([x['milliseconds'] for x in r])
        summ.append(dict(strategy=strategy,n=80,n_real=76,n_fake=4,mean_ms=float(v.mean()),p50_ms=float(np.percentile(v,50)),p95_ms=float(np.percentile(v,95)),call_rate=float(np.mean([x['called'] for x in r]))))
    writecsv('latency_resident.csv',summ)
    writejson('latency_environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),min_embedding_cosine=float(np.min(cos)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),protocol='5 native crops, batch one image, both vision towers resident, FP16, JPEG decode through decision, load excluded, fixed 76 real / 4 fake reused WeChat images, strategy order randomized per image, 3 warmups per tower.'))
    print(summ,flush=True)

if __name__=='__main__':main()
