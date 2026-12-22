from pathlib import Path
import os,requests,concurrent.futures as cf,time,json,sys,collections
from PIL import Image
from urllib.parse import quote
S=Path(sys.argv[1]);(S/'tellif').mkdir(exist_ok=True)
loc=S/'ai_vs_real_image_semantically_similar.json'
if not loc.exists():
 r=requests.get('https://huggingface.co/api/datasets/tellif/ai_vs_real_image_semantically_similar/revision/b4eae15c7fb16dd05d78dd97c49149d1d68be554',timeout=45)
 r.raise_for_status()
 loc.write_bytes(r.content)
info=json.loads((S/'ai_vs_real_image_semantically_similar.json').read_text())
assert info["sha"]=="b4eae15c7fb16dd05d78dd97c49149d1d68be554"
files=[x['rfilename'] for x in info['siblings'] if x['rfilename'].startswith('eval/')]
def get(pair):
 i,name=pair
 path=S/'tellif'/str(i)
 for a in range(3):
  try:
   if not path.exists():
    r=requests.get('https://huggingface.co/datasets/'+info['id']+'/resolve/'+info['sha']+'/'+quote(name),timeout=23)
    r.raise_for_status()
    path.write_bytes(r.content)
   with Image.open(path) as im:return (name.split('/')[1],im.format,min(im.size)>=512)
  except Exception as e:
   if a==2:return type(e).__name__
   time.sleep(1)
with cf.ThreadPoolExecutor(8) as ex:print(collections.Counter(ex.map(get,enumerate(files))))
