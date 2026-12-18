from acquire import *
def run(s):
    rows=read(s/'hold.csv')
    with (s/'hold.rgb').open('rb') as f,(s/'holdjpg.rgb').open('wb') as o:
        for r in rows:
            rgb=f.read(512*512*3)
            assert sha(rgb)==r['id']
            im=Image.frombytes('RGB',(512,512),rgb)
            b=io.BytesIO()
            im.save(b,format='JPEG',quality=92,subsampling=2)
            new=Image.open(b).convert('RGB').tobytes()
            r.update(tag='holdjpg',paired=r['id'],id=sha(new),filehash=sha(b.getvalue()),fmt='JPEG')
            o.write(new)
    assert len(set(t['id'] for t in rows))==len(rows)
    dump(s/'holdjpg.csv',rows)
    print('Q92',len(rows))
if __name__=='__main__':run(Path(sys.argv[1]))
