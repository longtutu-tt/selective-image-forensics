"""Same-image single-query timings for both frozen detectors (batch size 1, CUDA FP32)."""
from drct import *
import yaml
from torchvision import transforms
def bfree(directory):
    base=directory/'weights/bfree-unpacked/BFREE_dino2reg4'
    cfg=yaml.safe_load((base/'config.yaml').read_text(encoding='utf8'))
    ck=base/cfg['weights_file']
    with ck.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='5948ca78f4d94e820c250d24cdf155035b4a85960443800bfe6bb7f06bffe947'
    sys.path.insert(0,str(directory/'bfree-minimal'))
    from networks import get_network
    from utils.normalization import get_list_norm
    m=get_network(cfg['arch'])
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
    m.eval().requires_grad_(False).cuda()
    # On 512x512 all 5 B-Free crop embeddings coincide: retain 1, restore logits.
    def pre(_,args):
        return (args[0][:1],)
    def post(_,args,y):
        return y.repeat(5,1)
    m.model.register_forward_pre_hook(pre)
    m.model.register_forward_hook(post)
    return m,transforms.Compose(get_list_norm(cfg['norm_type']))
@torch.inference_mode()
def bench(root,cache,models,out):
    torch.set_num_threads(4)
    paths={p.stem:p for p in (cache/'bfree-frozen-replication-20261212/tiles').glob('*/*.rgb')}
    timing=read(out/'timing.csv')
    data=[paths[r['id']].read_bytes() for r in timing]
    ref={r['id']:float(r['bfree']) for r in read(root/'manifest.csv')}
    dr={r['id']:float(r['center']) for r in read(root/'drct-b.csv')}
    values=[]
    for det in ['bfree','drct']:
        if det=='bfree':m,prep=bfree(models)
        else:
            m,_=get_model(models/'weights/drct-sdv14/14_acc0.9996.pth')
            prep=transforms.Compose([transforms.CenterCrop(224),transforms.ToTensor(),
                         transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        torch.cuda.reset_peak_memory_stats()
        times=[];diff=[]
        for i in list(range(12))+list(range(len(data))):
            t=time.perf_counter_ns()
            image=Image.frombytes('RGB',(512,512),data[i])
            x=prep(image).unsqueeze(0).cuda()
            p=(m(x).sigmoid().item() if det=='bfree' else m.fc(m.model(x)).softmax(1)[0,1].item())
            dt=(time.perf_counter_ns()-t)/1.e6
            r=timing[i];orig=(ref if det=='bfree' else dr)[r['id']]
            times.append(dt);diff.append(abs(p-orig))
            r[det+'_ms']=dt;r[det+'_observed']=p;r[det+'_archive']=orig
        print(det,'mean, median, p95(ms)',np.mean(times[12:]),np.percentile(times[12:],[50,95]),
              'peak MiB',torch.cuda.max_memory_allocated()/1048576,'max difference',max(diff),flush=True)
        del m,prep
        torch.cuda.empty_cache()
    with (out/'latency.csv').open('w',encoding='utf8',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(timing[0]),lineterminator='\n')
        w.writeheader();w.writerows(timing)

if __name__=='__main__':bench(*(Path(x) for x in sys.argv[1:5]))
