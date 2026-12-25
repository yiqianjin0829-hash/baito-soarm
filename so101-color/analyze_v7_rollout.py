"""Offline V7 diagnostics. Only reads the run, the dataset and local checkpoint."""
from pathlib import Path
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from v7_positions import ROOT

HERE=Path(__file__).resolve().parent
RUN=HERE/'results_rollout/v7_020000'
OUT=HERE/'results/v7_020000_audit'
MODEL=Path.home()/'lerobot_outputs/train/smolvla_red_blue_v7_position_hf/checkpoints/020000/pretrained_model'
cv2.setNumThreads(1)
os.environ["HF_HUB_OFFLINE"]="1"

def xy(pic,c):
    # Include the left edge near the tape, outside the original labelling ROI.
    h,s,v=cv2.split(cv2.cvtColor(pic[180:405,200:430],cv2.COLOR_RGB2HSV))
    mask=(((h < 10)|(h > 170)) & (s>112) & (v>45) if c=='r' else
          (h>98)&(h<140)&(s>92)&(v>28))
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    ids=[i for i in range(1,len(stats)) if 250<=stats[i,4]<=2300]
    return centers[max(ids,key=lambda i:stats[i,4])]+[200,180]

def close(q):
    return np.where((q[:-1,5]>=14)&(q[1:,5]<14))[0][0]+1

def features(q):
    # Local smooth approximation to the table projection, conditioned on closure.
    pan,lift,elbow,wrist=q[:,:4].T/30.
    return np.array([np.ones(len(q)),pan,lift,elbow,wrist,pan**2,lift**2,pan*lift]).T

def fit():
    demos=pd.read_parquet(ROOT/'data').sort_values('index')
    labels=pd.read_csv(ROOT/'meta/v7_position_audit.csv').sort_values('episode_index')
    states=[np.stack(g['observation.state']) for i,g in demos.groupby('episode_index') if i>=16]
    x=features(np.stack([s[close(s)] for s in states]))
    y=labels[['x','y']].to_numpy()[16:]
    ids=np.arange(48)//4
    def reg(mask):
        return np.linalg.lstsq(x[mask],y[mask],rcond=None)[0]
    err=np.concatenate([np.linalg.norm(x[ids==i]@reg(ids!=i)-y[ids==i],axis=1) for i in range(12)])
    print('leave-layout-out median/mean/90%/max', np.median(err),err.mean(),np.quantile(err,.9),err.max())
    return reg(ids>=0)

def trials():
    for i,r in pd.read_csv(RUN/'color_trials.csv').iloc[:29].iterrows():
        tag=f'{r.time}-{r.color}-trial{i+1}'
        q=pd.read_csv(RUN/f'color-{tag}.csv').filter(regex='state').to_numpy()
        top,wrist=(cv2.cvtColor(cv2.imread(str(RUN/f'{n}-{tag}.jpg')),cv2.COLOR_BGR2RGB) for n in ['color','wrist'])
        yield i+1,r,tag,q,top,wrist

def position_predictor(model_path=MODEL):
    """Read the saved training head on full initial observations. No rollout or robot."""
    import torch
    from safetensors.torch import load_file
    from train_v7_position import PositionHead,CENTER,SCALE
    from check_v5_offline import TASKS,rgb
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from rollout_color import RENAME
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    model=SmolVLAPolicy.from_pretrained(model_path).to(dev).eval()
    pre,_=make_pre_post_processors(model.config,pretrained_path=str(model_path),preprocessor_overrides={
        'device_processor':{'device':dev}, 'rename_observations_processor':{'rename_map':RENAME}})
    expert=model.model.vlm_with_expert
    head=PositionHead(expert.expert_hidden_size).to(dev).eval()
    head.load_state_dict(load_file(str(model_path/'v7_position.safetensors')))
    orig=expert.forward
    expert.forward=lambda **kw:head(orig,**kw)

    @torch.inference_mode()
    def predict(top,wrist,state,c):
        batch=pre({'observation.state':torch.tensor(state,dtype=torch.float)[None],
                   'observation.images.top':rgb(top)[None], 'observation.images.wrist':rgb(wrist)[None],
                   'task':[TASKS['rb'.index(c)]]})
        # Dummy actions only provide shape. The query cannot attend to them.
        batch['action']=torch.zeros((1,model.config.chunk_size,6),device=dev)
        model.forward(batch)
        return head.prediction.cpu().numpy()[0]*SCALE+np.array(CENTER)
    torch.manual_seed(42)
    return predict

def probe():
    from check_v5_offline import frame
    predict=position_predictor()
    out=[]
    for i,r,tag,q,t,w in trials():
        out.append([i,*predict(t,w,q[0],'r'),*predict(t,w,q[0],'b')])
    pd.DataFrame(out,columns=['trial','head_rx','head_ry','head_bx','head_by']).to_csv(OUT/'probe.csv',index=False)
    eps=pd.read_parquet(ROOT/'meta/episodes').set_index('episode_index')
    data=pd.read_parquet(ROOT/'data').sort_values('index')
    controls=[]
    for i,ep in eps.iterrows():
        t,w=[frame(ROOT,ep,cam,0) for cam in ('top','wrist')]
        state=data.iloc[int(ep.dataset_from_index)]['observation.state']
        target='r' if ' red ' in ep.tasks[0] else 'b'
        controls.append([i,target,*xy(t,'r'),*xy(t,'b'),*predict(t,w,state,target)])
    pd.DataFrame(controls,columns=['episode','target','rx','ry','bx','by','head_x','head_y']).to_csv(OUT/'training.csv',index=False)

def summarize():
    control=pd.read_csv(OUT/'training.csv')
    Z=lambda a,b: np.linalg.norm(np.array(a)-np.array(b),axis=-1)
    all_pts=control[['rx','ry','bx','by']].to_numpy().reshape(-1,2,2)
    targets=all_pts[np.arange(len(control)),(control.target=='b').astype(int)]
    tr=Z(targets,control[['head_x','head_y']])
    print('on train head error median, mean',np.median(tr),tr.mean())
    poses=pd.read_csv(OUT/'probe.csv').set_index('trial')
    reg=fit()
    rows=[]
    for i,r,tag,q,t,w in trials():
        idx=int(r.color=='blue')
        k=close(q)
        block=np.stack([xy(t,c) for c in 'rb'])
        pred=poses.loc[i].to_numpy().reshape(2,2)
        goal,other=block[idx],block[1-idx]
        est=(features(q[[k]])@reg)[0]
        hh=pred[idx]
        dist=Z(all_pts[:,1-idx],other)
        match=int(np.argmin(dist))
        paired=all_pts[match,idx]
        h,s,v=cv2.split(cv2.cvtColor(w,cv2.COLOR_RGB2HSV))
        masks=[((h<10)|(h>170))&(s>112)&(v>45),(h>98)&(h<140)&(s>92)&(v>28)]
        pixels=int(masks[idx].sum())
        hold=float(np.median(q[k+20:k+30,5]))
        rows.append(dict(trial=i,target=r.color[0],result=r.result,rx=block[0,0],ry=block[0,1],bx=block[1,0],by=block[1,1],
                         wx_pixels=pixels,closest_train_target=min(Z(all_pts[:,idx],goal)),near_other=dist[match],paired_episode=match,
                         pair_x=paired[0],pair_y=paired[1],pair_dist=Z(goal,paired),head_x=hh[0],head_y=hh[1],head_goal=Z(hh,goal),
                         head_pair=Z(hh,paired),grip_x=est[0],grip_y=est[1],grip_goal=Z(est,goal),grip_pair=Z(est,paired),
                         grip_other=Z(est,other),first_close=k,grip_lift=hold,held=hold>10,
                         pan=q[k,0],pan_45=q[45,0],cmd_45=pd.read_csv(RUN/f'color-{tag}.csv').iloc[45]['shoulder_pan.action'],
                         trial_seconds=q.shape[0]/30))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(OUT/'trials.csv',index=False,float_format='%.3f')
    print(metrics[['trial','target','result','wx_pixels','closest_train_target','near_other','paired_episode','pair_x','pair_y','head_goal','head_pair','grip_goal','grip_pair','grip_lift']].round(0).to_string(index=False))
    for group in [metrics.target,metrics.wx_pixels>0,metrics.held,metrics.result,metrics.grip_goal<12,metrics.head_goal<15]:
        print(metrics.groupby(group).agg(n=('result','size'),success=('result',lambda x:sum(x=='y')),holding=('held','sum'),med_grip=('grip_goal','median'),med_head=('head_goal','median')))
    for c in ['head_goal','grip_goal']:
        print(c,metrics[c].median(),metrics[c].mean())

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    p=argparse.ArgumentParser()
    p.add_argument('--probe',action='store_true')
    if p.parse_args().probe: probe()
    summarize()
