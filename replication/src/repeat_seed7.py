import sys; sys.path.insert(0,'.')
import torch; torch.set_num_threads(1)
from fsagent import Agent
m=Agent("mean",False,128,extra=0).fit(100,200,700,7)
n=[x for x in vars(m).values() if isinstance(x,torch.nn.Module)]
ok,tr=m.run("archive",True); print(ok,[f"{t[0]} {x[0]}" for t,x in tr], [float(sum(p.abs().sum() for p in k.parameters())) for k in n])
