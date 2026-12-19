"""DRCT center and corner crops for cohort B. Verify native path against cohort A."""
from extract import *
import torch,timm,torchvision,json

def get_model(weights):
    with weights.open('rb') as stream:
        h=hashlib.file_digest(stream,'sha256').hexdigest()
    assert h=='d3de0fe494bf345cb165334741cc2bc18bed62c3b858bc090ee406bd41d13861'
    model=torch.nn.Module()
    model.model=timm.create_model('convnext_base_in22k',pretrained=False,num_classes=1024)
    model.fc=torch.nn.Linear(1024,2)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    model.eval().requires_grad_(False).cuda()
    return model,h

@torch.inference_mode()
def run(out,root,weights):
    torch.set_num_threads(4)
    model,h=get_model(weights)
    print('loaded',h,flush=True)
    rows=read(out/'manifest.csv')
    m={r['id']:float(r['drct']) for r in rows if r['cohort']=='A'}
    tiles=root/'bfree-frozen-replication-20261212/tiles'
    positions=[(144,144),(0,0),(288,0),(0,288),(288,288)]
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1)
    sd=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    def infer(arr):
        x=torch.from_numpy(np.stack(arr)).permute(0,3,1,2).contiguous()
        x=((x.float()/255.-mean)/sd).cuda()
        pred=model.fc(model.model(x)).float().softmax(1)[:,1]
        return pred.cpu().numpy()
    def crop(raw,j):
        x,y=positions[j]
        return np.frombuffer(raw,np.uint8).reshape(512,512,3)[y:y+224,x:x+224]
    test=[]
    for sub in ['adm-512-0','adm-512-1']:
        buf=next((root/'bfree-drct-native-sizes-20261209'/sub).glob('*.rgb')).read_bytes()
        test+=[buf[i*786432:(i+1)*786432] for i in range(8)]
    yy=infer([crop(b,0) for b in test])
    ref=np.array([m[sha(b)] for b in test])
    err=float(np.max(np.abs(yy-ref)))
    print('reference',err,flush=True)
    assert err<.0002 and np.array_equal(yy>=.5,ref>=.5)
    files={p.stem:p for p in tiles.glob('*/*.rgb')}
    ids=[r['id'] for r in rows if r['cohort']=='B']
    assert set(ids)==set(files) and len(files)==3498
    path=out/'drct-b.csv'
    done=read(path) if path.exists() else []
    assert [r['id'] for r in done]==ids[:len(done)]
    start=time.perf_counter(); times=[]
    with path.open('a',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        if not done:w.writerow(['id','center','tl','tr','bl','br','full'])
        for i in range(len(done),len(ids),12):
            keys=ids[i:i+12]
            raw=[files[k].read_bytes() for k in keys]
            assert [sha(b) for b in raw]==keys
            pred=[]
            for j in range(6):
                tt=time.perf_counter()
                if j<5: arr=[crop(b,j) for b in raw]
                else:arr=[np.asarray(Image.frombytes('RGB',(512,512),b).resize((224,224),Image.Resampling.BICUBIC)) for b in raw]
                pred.append(infer(arr))
                if j==0 and len(raw)==12:times.append(1000*(time.perf_counter()-tt)/12)
            assert np.isfinite(pred).all()
            for k,p in zip(keys,np.stack(pred,1)):w.writerow([k,*[float(x) for x in p]])
            f.flush()
            if i%480==0:print(i,round(time.perf_counter()-start,1),flush=True)
    stats=dict(sha256=h,versions=[torch.__version__,torchvision.__version__,timm.__version__],
        gpu=torch.cuda.get_device_name(),check_n=16,max_difference=err,n=len(ids),new=len(ids)-len(done),
        center_ms_per_image_batch12_p50_p95=np.percentile(times,[50,95]).tolist() if times else None,
        gpu_peak_mib=round(torch.cuda.max_memory_allocated()/1048576,1),elapsed_s=time.perf_counter()-start)
    print(stats)
    (out/'drct-info.json').write_text(json.dumps(stats,indent=2),encoding='utf8')

if __name__=='__main__':run(*(Path(s) for s in sys.argv[1:4]))
