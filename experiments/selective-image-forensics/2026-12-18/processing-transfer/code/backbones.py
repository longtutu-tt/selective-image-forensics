"""Frozen score providers with no threshold fitting. FP16 autocast with FP32 review."""
from infer_new import load_bfree
from drct import get_model
from torchvision import transforms as T
from views import *
from unittest.mock import patch
import torch
DETS=['bfree','drct','dda','resnetnd']
def load_model(name,md,other):
    norm=T.Normalize([.485,.456,.406],[.229,.224,.225])
    if name=='bfree':
        m,trans=load_bfree(md)
        return m,trans,lambda x:m(x).float().flatten().sigmoid()
    if name=='drct':
        m,_=get_model(md/'weights/drct-sdv14/14_acc0.9996.pth')
        trans=T.Compose([T.CenterCrop(224),T.ToTensor(),norm])
        return m,trans,lambda x:m.fc(m.model(x)).float().softmax(1)[:,1]
    if name=='resnetnd':
        sys.path.insert(0,str(md/'resnetnd-official'))
        from resnet50nodown import ResNet,Bottleneck
        m=ResNet(Bottleneck,[3,4,6,3],num_classes=1,stride0=1)
        weight=md/'weights/resnetnd/gandetection_resnet50nodown_progan.pth'
        with weight.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='4c9b97ff7bb51d49e23f72e44437bdacce5219afc5a09bbd0619d79ece2d8461'
        m.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True)['model'])
        trans=T.Compose([T.Resize((256,256)),T.ToTensor(),norm])
    if name=='dda':
        ck=other/'DDA_ckpt.pth'
        with ck.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='b27a31d39374803ddeff02bfabb2be76e190b04300490cddfafb24f683f37e3e'
        sys.path.insert(0,str(other/'dda/Inference'))
        from models.dinov2_models_lora import DINOv2ModelWithLoRA
        fn=torch.hub.load
        def loc(repo,model,*,pretrained):
            assert repo=='facebookresearch/dinov2' and model=='dinov2_vitl14'
            return fn(str(other/'dinov2'),model,source='local',pretrained=False)
        with patch.object(torch.hub,'load',loc):
            m=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
        m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True,mmap=True)['model'],strict=True)
        trans=T.Compose([T.CenterCrop(336),T.ToTensor(),T.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
    m=m.eval().requires_grad_(False).cuda()
    return m,trans,lambda x:m(x).float().flatten().sigmoid()

@torch.inference_mode()
def test(s,md,other,name,tags):
    import gc
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    m,pre,fn=load_model(name,md,other)
    bs={'bfree':16,'drct':24,'dda':12,'resnetnd':8}[name]
    def inputs(blobs):return torch.stack([pre(Image.frombytes('RGB',(512,512),b)) for b in blobs]).cuda()
    ref=s.parent
    avail=list((ref/'phase2/train').glob('*'))
    ref0=read(ref/'manifest.csv')[:4000]
    if name in ['bfree','drct']:check={r['id']:float(r[name]) for r in ref0 if r['dataset']=='imagenet_adm' and r['y']=='0'}
    else:check={r['rgb_sha256']:float(r['original_score']) for r in read(other.parent/'four-detector-multipliers-20261210'/(name+'-512.csv'))}
    pic=sorted([t for t in avail if t.name in check])[:bs];assert len(pic)==bs
    inp=inputs([p.read_bytes() for p in pic])
    refout=fn(inp).cpu().numpy()
    truth=np.array([check[p.name] for p in pic])
    print(name,'validation',np.max(abs(refout-truth)),sum((refout>=.5)!=(truth>=.5)),flush=True)
    assert np.max(abs(refout-truth))<.03 and np.array_equal(refout>=.5,truth>=.5)
    t=time.time()
    with torch.autocast('cuda',dtype=torch.float16):
        for j in range(8):a=fn(inp).cpu().numpy()
    print(name,'ms/pic',round((time.time()-t)*1000/bs/8,2),'fp16diff',round(np.max(abs(a-refout)),5),flush=True)
    for tag in tags:
        rows=read(s/(tag+'-hashes.csv'))
        n=len(rows)
        inp=np.memmap(s/(tag+'-views.rgb'),dtype='uint8',mode='r',shape=(len(OPS)*n,STEP))
        dst=s/f'{tag}-{name}.csv'
        saved=read(dst) if dst.exists() else []
        assert all(r['view']==OPS[i//n] and r['id']==rows[i%n]['id'] for i,r in enumerate(saved))
        start=time.time()
        with dst.open('a',newline='',encoding='utf8') as f:
            w=csv.writer(f,lineterminator='\n')
            if not saved:w.writerow(['id','view','p','fast','fp32'])
            for i in range(len(saved),len(inp),bs):
                buffers=[a.tobytes() for a in inp[i:i+bs]]
                assert all(sha(t)==rows[j%n][OPS[j//n]] for j,t in enumerate(buffers,i))
                x=inputs(buffers)
                with torch.autocast('cuda',dtype=torch.float16):approx=fn(x).cpu().numpy()
                verify=(np.abs(approx-.5)<.10)|(~np.isfinite(approx))|((i//bs)%20==0)
                pred=approx.copy()
                if verify.any():pred[verify]=fn(x[verify]).cpu().numpy()
                assert np.isfinite(pred).all()
                if (i//bs)%20==0:
                    assert not np.any((abs(approx-.5)>=.10)&((approx>=.5)!=(pred>=.5)))
                w.writerows((rows[j%n]['id'],OPS[j//n],float(pred[k]),float(approx[k]),int(verify[k])) for k,j in enumerate(range(i,i+len(x))))
                f.flush()
                if (i//bs)%120==0:print(name,tag,i,len(inp),round(time.time()-start,1),flush=True)
        print('ok',name,tag,len(inp),round(time.time()-start,1),flush=True)
    del m
if __name__=='__main__':
    import gc
    for d in sys.argv[4].split(','):
        test(*map(Path,sys.argv[1:4]),d,sys.argv[5:])
        gc.collect();torch.cuda.empty_cache()
