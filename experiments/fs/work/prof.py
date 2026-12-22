import sys, time, random
sys.path.insert(0,'/home/claude/action-vs-object-planning/experiments/fs/orig'); sys.path.insert(0,'/home/claude/action-vs-object-planning/experiments/fs/fsexp')
import torch; torch.set_num_threads(1)
import run, world
from Core import training
P=world.Perception(64); rng=random.Random(0)
t=time.time(); data=run.gen_dataset(P,600,rng); print('data',time.time()-t)
import Core.training as T
t=time.time(); X,Y=T._build_training_pairs(data); print('pairs',time.time()-t, X.shape)
t=time.time(); oi=T.build_object_index(data); Xe,Ye=T._build_object_effect_data(data,oi); print('effect data',time.time()-t, Ye.shape)
t=time.time(); m=training.train_models(data,epochs=50,verbose=False); print('train50',time.time()-t)
t=time.time(); rows=run.build_head_data(data); print('headdata',time.time()-t)
t=time.time(); h=run.train_heads(rows,64,m['config']['max_files'],50); print('heads50',time.time()-t)
