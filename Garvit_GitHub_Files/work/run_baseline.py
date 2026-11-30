"""Device-neutral IAN evaluation using unchanged upstream architecture and weights.

Loads the architecture directly to avoid unrelated CUDA-heavy training imports.
Preprocessing follows IAN's MIT loader: probe masking, RGB [-1,1], border crop.
"""
import argparse,csv,hashlib,importlib.util,json,pathlib,platform,time
import numpy as np
import torch
import cv2
from PIL import Image
from refinement import gradient_l1

ROOT=pathlib.Path(__file__).resolve().parent

def load_ian(repo,checkpoint,device='cpu'):
    file=pathlib.Path(repo)/'network/arch/full_model_one2one_woaux_arch.py'
    s=importlib.util.spec_from_file_location('upstream_ian_rgb',file)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    model=m.One2One_noaux().to(device).eval()
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    state=state.get('params',state.get('state_dict',state))
    state={k.removeprefix('module.'):v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    return model

def load_pair(folder,max_side=0):
    folder=pathlib.Path(folder)
    source=np.array(Image.open(folder/'dir_0_mip2.jpg').convert('RGB'))
    target=np.array(Image.open(folder/'dir_17_mip2.jpg').convert('RGB'))
    meta=json.loads((folder/'meta.json').read_text())
    mask=np.ones(source.shape[:2],np.uint8)
    for material in ['chrome','gray']:
        box=meta[material]['bounding_box']
        x0,y0=round(box['x']/4),round(box['y']/4)
        x1,y1=round((box['x']+box['w'])/4),round((box['y']+box['h'])/4)
        mask[y0:y1+1,x0:x1+1]=0
    source[mask==0]=0;target[mask==0]=0
    if source.shape[0]%32 or source.shape[1]%32:
        source=source[4:-4,14:-14];target=target[4:-4,14:-14];mask=mask[4:-4,14:-14]
    if max_side and max(source.shape[:2])>max_side:
        h,w=source.shape[:2];scale=max_side/max(h,w)
        size=(max(32,round(w*scale/32)*32),max(32,round(h*scale/32)*32))
        source=cv2.resize(source,size,interpolation=cv2.INTER_AREA)
        target=cv2.resize(target,size,interpolation=cv2.INTER_AREA)
        mask=cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)
        source[mask==0]=0;target[mask==0]=0
    def tensor(a):return torch.from_numpy(a.astype('float32').transpose(2,0,1)/127.5-1)[None]
    return tensor(source),tensor(target),torch.from_numpy(mask[None,None].astype('float32'))

def uint8(t):return np.clip(np.rint((t.detach().cpu().squeeze(0).permute(1,2,0).numpy()+1)*127.5),0,255).astype('uint8')

def ssim(a,b):
    values=[];win=np.outer(cv2.getGaussianKernel(11,1.5),cv2.getGaussianKernel(11,1.5))
    for c in range(3):
        x,y=a[:,:,c].astype('float64'),b[:,:,c].astype('float64')
        mx,my=cv2.filter2D(x,-1,win)[5:-5,5:-5],cv2.filter2D(y,-1,win)[5:-5,5:-5]
        vx=cv2.filter2D(x*x,-1,win)[5:-5,5:-5]-mx*mx
        vy=cv2.filter2D(y*y,-1,win)[5:-5,5:-5]-my*my
        cov=cv2.filter2D(x*y,-1,win)[5:-5,5:-5]-mx*my
        values.append(np.mean(((2*mx*my+6.5025)*(2*cov+58.5225))/((mx*mx+my*my+6.5025)*(vx+vy+58.5225))))
    return float(np.mean(values))

def metrics(pred,target,mask):
    a,b=uint8(pred),uint8(target)
    error=(a.astype('float64')-b.astype('float64'))/255
    mse=float((error**2).mean());valid=mask.squeeze().cpu().numpy()>0
    valid_mse=float((error[valid]**2).mean())
    return {'psnr':-10*np.log10(max(mse,1e-15)),'ssim':ssim(a,b),
            'rmse':np.sqrt(mse),'valid_psnr':-10*np.log10(max(valid_mse,1e-15)),
            'gradient_mae':float(gradient_l1((pred+1)/2,(target+1)/2))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default=str(ROOT/'data/mit'))
    ap.add_argument('--repo',default=str(ROOT/'IAN'));ap.add_argument('--checkpoint',default=str(ROOT/'IAN/pretrained/MutliIllumination.pth'))
    ap.add_argument('--output',default=str(ROOT.parent/'outputs/baseline'));ap.add_argument('--max-side',type=int,default=512);ap.add_argument('--device',default='cpu',choices=['cpu','cuda','mps'])
    ap.add_argument('--limit',type=int,default=30);ap.add_argument('--lpips',action='store_true');ap.add_argument('--all-scenes',action='store_true');ap.add_argument('--train-only',action='store_true')
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(0)
    out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True)
    model=load_ian(a.repo,a.checkpoint,a.device)
    print('IAN parameter count:',sum(p.numel() for p in model.parameters()),flush=True)
    dirs=sorted(p for p in pathlib.Path(a.data).iterdir() if p.is_dir() and ((not p.name.startswith('everett')) if a.train_only else (a.all_scenes or p.name.startswith('everett'))) and all((p/f).is_file() for f in ['dir_0_mip2.jpg','dir_17_mip2.jpg','meta.json']))[:a.limit]
    if not dirs:raise RuntimeError('No complete source-target-metadata triplets found')
    perceptual=None
    if a.lpips:
        import lpips
        perceptual=lpips.LPIPS(net='alex').eval().to(a.device)
    rows=[]
    for folder in dirs:
        source,target,mask=[t.to(a.device) for t in load_pair(folder,a.max_side)]
        if a.device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():pred=model([source])[0];pred=(pred+1)*mask-1
        if a.device=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        dest=out/folder.name;dest.mkdir(exist_ok=True)
        for name,t in [('input',source),('target',target),('ian',pred)]:Image.fromarray(uint8(t)).save(dest/f'{name}.png')
        np.savez_compressed(dest/'tensors.npz',source=source.cpu().numpy(),target=target.cpu().numpy(),baseline=pred.cpu().numpy(),mask=mask.cpu().numpy())
        for name,t in [('input_unchanged',source),('IAN',pred)]:
            row={'scene':folder.name,'method':name,'height':source.shape[2],'width':source.shape[3],**metrics(t,target,mask),'seconds':seconds if name=='IAN' else 0}
            if perceptual:
                with torch.inference_mode():row['lpips']=float(perceptual(t.clamp(-1,1),target))
            rows.append(row)
        print(folder.name,rows[-1],flush=True)
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={name:{k:float(np.mean([r[k] for r in rows if r['method']==name])) for k in rows[0] if isinstance(rows[0][k],(int,float,np.floating))} for name in ['input_unchanged','IAN']}
    meta={'status':'measured','n_scenes':len(dirs),'max_side':a.max_side,'device':a.device,'platform':platform.platform(),'torch':torch.__version__,
          'checkpoint_sha256':hashlib.sha256(pathlib.Path(a.checkpoint).read_bytes()).hexdigest(),
          'parameter_count':sum(p.numel() for p in model.parameters()),'lighting':'dir_0 to dir_17','metrics':summary,
          'protocol':'Probe masking and border crop follow upstream MIT loader. Optional resize changes benchmark setting. PSNR/SSIM include blacked probes as upstream; valid_psnr excludes probes. Output clipped and rounded to uint8 for PSNR/SSIM. RGB SSIM uses 11x11 Gaussian sigma=1.5.'}
    (out/'summary.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
