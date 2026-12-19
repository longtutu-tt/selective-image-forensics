from gpu_timing import *
from acquire import dump
def load_bfree(directory):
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
    def pre(_,args):
        return (args[0][:len(args[0])//5],)
    def post(_,args,y):
        return y.repeat(5,1)
    m.model.register_forward_pre_hook(pre)
    m.model.register_forward_hook(post)
    return m,transforms.Compose(get_list_norm(cfg['norm_type']))
@torch.inference_mode()
def main(root,md,tags):
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    bf,bt=load_bfree(md)
    dr,weight=get_model(md/'weights/drct-sdv14/14_acc0.9996.pth')
    dt=transforms.Compose([transforms.CenterCrop(224),transforms.ToTensor(),
                    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def score(buf):
        images=[Image.frombytes('RGB',(512,512),b) for b in buf]
        b=bf(torch.stack([bt(im) for im in images]).cuda()).sigmoid().flatten().cpu().numpy()
        x=torch.stack([dt(im) for im in images]).cuda()
        d=dr.fc(dr.model(x)).softmax(1)[:,1].cpu().numpy()
        assert np.isfinite(b).all() and np.isfinite(d).all()
        return b,d
    sanity=read(root.parent/'final/latency.csv')[:12]
    data_dir=Path(sys.argv[3])/'bfree-frozen-replication-20261212/tiles'
    look={p.stem:p for p in data_dir.glob('*/*.rgb')}
    check=score([look[r['id']].read_bytes() for r in sanity])
    for pred,key in zip(check,['bfree','drct']):
        ref=np.array([float(r[key+'_archive']) for r in sanity])
        print(key,'max error',np.max(abs(ref-pred)),flush=True)
        assert np.max(abs(ref-pred))<.0003 and ((pred>=.5)==(ref>=.5)).all()
    for tag in tags:
        while not (root/(tag+'.csv')).exists():time.sleep(1)
        rows=read(root/(tag+'.csv'))
        path=root/(tag+'-scores.csv')
        saved=read(path) if path.exists() else []
        assert [i['id'] for i in saved]==[i['id'] for i in rows[:len(saved)]]
        raw=np.memmap(root/(tag+'.rgb'),mode='r',dtype=np.uint8,shape=(len(rows),786432))
        tic=time.perf_counter()
        with path.open('a',newline='',encoding='utf8') as f:
            w=csv.writer(f,lineterminator='\n')
            if not saved:w.writerow(['id','bfree','drct'])
            for i in range(len(saved),len(rows),12):
                buf=[x.tobytes() for x in raw[i:i+12]]
                keys=[sha(x) for x in buf]
                assert keys==[r['id'] for r in rows[i:i+12]]
                b,d=score(buf)
                w.writerows(zip(keys,b.astype(float),d.astype(float)));f.flush()
                if i%960==0:print(tag,i,len(rows),round(time.perf_counter()-tic,1),flush=True)
        print(tag,'completed',len(rows),round(time.perf_counter()-tic,1),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[4:])
