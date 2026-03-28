import torch
import torch.nn.functional as F
"""
Taken from: https://github.com/dydjw9/Efficient_SAM
"""

class SAM(torch.optim.Optimizer):
    def __init__(self,model,params,base_optimizer,rho=0.05,dropout=0,**kwargs):
        assert rho>=0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho,**kwargs)
        super(SAM,self).__init__(params,defaults)

        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        for group in self.param_groups:
            group['rho']=rho
        self.dropout = dropout
        self.model = model
        self.paras = None

    def cal_grad_norm(self):
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm


    def first_step(self,zero_grad=False):
        grad_norm = self.cal_grad_norm()
        for group in self.param_groups:
            scale = group['rho']/(grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is None: continue
                e_w = p.grad*scale.to(p)
                #e_w = F.dropout(e_w,self.dropout)
                with torch.no_grad():
                    p.add_(e_w)
                p.requires_grad = True
                self.state[p]['e_w'] = e_w

        if zero_grad:
            self.model.zero_grad()

    def second_step(self,zero_grad=False):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                with torch.no_grad():
                    p.sub_(self.state[p]['e_w'])
                p.requires_grad = True

        self.base_optimizer.step()

        if zero_grad:
            self.model.zero_grad()

    def step(self,closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        train_bs_inputdata, trunkin, batch_size, imageysize, imagexsize, model, loss_fuse, backward_f,A = self.paras

        loss_total1 = loss_fuse(train_bs_inputdata,model,trunkin,batch_size,imageysize,imagexsize,A)

        backward_f(loss_total1)

        self.first_step(True)

        loss_total2 = loss_fuse(train_bs_inputdata,model,trunkin,batch_size,imageysize,imagexsize,A)
        backward_f(loss_total2)

        self.second_step(True)

        self.loss_total = loss_total2