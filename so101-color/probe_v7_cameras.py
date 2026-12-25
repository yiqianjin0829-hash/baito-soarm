"""Offline camera swaps. First run analyze_v7_rollout.py --probe."""
from analyze_v7_rollout import MODEL, OUT, ROOT, trials
import cv2
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from train_v7_position import PositionHead,CENTER,SCALE
from check_v5_offline import TASKS,rgb,frame
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from rollout_color import RENAME


def main():
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    model=SmolVLAPolicy.from_pretrained(MODEL).to(dev).eval()
    pre,post=make_pre_post_processors(model.config,pretrained_path=str(MODEL),preprocessor_overrides={
        'device_processor':{'device':dev}, 'rename_observations_processor':{'rename_map':RENAME}})
    expert=model.model.vlm_with_expert
    head=PositionHead(expert.expert_hidden_size).to(dev).eval()
    head.load_state_dict(load_file(str(MODEL/'v7_position.safetensors')))
    orig=expert.forward
    def predict(t,w,s,c):
        batch=pre({'observation.state':torch.tensor(s,dtype=torch.float)[None],
                   'observation.images.top':rgb(t)[None], 'observation.images.wrist':rgb(w)[None],
                   'task':[TASKS['rb'.index(c)]]})
        expert.forward=lambda **kw:head(orig,**kw)
        try:
            model.forward(dict(batch,action=torch.zeros((1,model.config.chunk_size,6),device=dev)))
        finally:
            expert.forward=orig
        vals=[]
        for seed in [0,1,2]:
            model.reset()
            torch.manual_seed(seed)
            seq=post(model.predict_action_chunk(batch))[0].cpu().numpy()
            vals.extend(seq[-5:,:2].mean(axis=0))
        return [*(head.prediction.cpu().numpy()[0]*SCALE+np.array(CENTER)),*vals]
    data={i:(q[0],t,w) for i,r,tag,q,t,w in trials()}
    def experiments():
        rows=[]
        for i in range(24,30):
            for j in range(24,30):
                rows.append([i,j,*predict(data[i][1],data[j][2],data[24][0],'b')])
        pd.DataFrame(rows,columns=cols).to_csv(OUT/'swap.csv',index=False)

    def red_wrist():
        # Only red present in the donor wrist view. Blue is visible in the unchanged top view.
        eps=pd.read_parquet(ROOT/'meta/episodes').set_index('episode_index')
        rows=[]
        for j,row in eps.iterrows():
            if j<16: continue
            w=frame(ROOT,row,'wrist',0)
            h,s,v=cv2.split(cv2.cvtColor(w,cv2.COLOR_RGB2HSV))
            r=((h<10)|(h>170))&(s>112)&(v>45)
            b=(h>98)&(h<140)&(s>92)&(v>28)
            if r.sum()<1000 or b.sum()>0: continue
            for i in (24,28):
                rows.append([i,j,*predict(data[i][1],w,data[24][0],'b')])
        pd.DataFrame(rows,columns=cols).to_csv(OUT/'donors.csv',index=False)

    cols=['top','wrist','bx','by','pan0','lift0','pan1','lift1','pan2','lift2']
    OUT.mkdir(exist_ok=True)
    with torch.inference_mode():
        red_wrist()
        experiments()


if __name__ == "__main__":
    main()
