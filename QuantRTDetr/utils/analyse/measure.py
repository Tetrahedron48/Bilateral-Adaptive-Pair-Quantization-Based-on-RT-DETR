import torch.nn.functional as F

def mse_fuction(fp,q,type): #计算x和y的mse
    if fp.shape != q.shape:
        raise ValueError(f'Can not compute mse loss for tensors with different shape. '
                         f'({fp.shape} and {q.shape})')
    if type == 'sum':
        return F.mse_loss(fp,q, reduction='sum')
    if type == 'mean':
        return F.mse_loss(fp,q, reduction='mean')

def snr_fuction(fp,q,type): #计算x和y的snr
    if fp.shape != q.shape:
        raise ValueError(f'Can not compute mse loss for tensors with different shape. '
                         f'({fp.shape} and {q.shape})')
    if type == 'sum':
        return (fp-q)*(fp-q)/(fp*fp)
    if type == 'mean':
        return ((fp-q)*(fp-q)/(fp*fp)).sum()/len(fp.flatten())