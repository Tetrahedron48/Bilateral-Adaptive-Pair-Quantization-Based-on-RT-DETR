import random
import time

import torch

from .c_adamw import AdamW
from .loss_function import LossFunction
from ..quant_modules import QuantLinear
import torch.nn as nn


import torch.nn.intrinsic.qat as nniqat
import numpy as np

#from ...plot import generate_num_image_total_layer
from QuantRTDetr.utils.data_utils import save_inp_oup_data, save_oup_data, GetLayerInpOut_T, save_grad_data, \
    GetLayerInpOut_train
from ...plot import generate_num_image_total_layer, generate_weight_image

_ADAROUND_SUPPORT_TYPE = (torch.nn.Conv2d, torch.nn.Linear)
_FUSED_TYPE = (nniqat.ConvBnReLU2d, nniqat.ConvBn2d)
_WEIGHTS_MODULE_TYPE = (torch.nn.Conv2d, torch.nn.Linear)

def layer_reconstruction(model, layer, teacher_model, T_module,layer_i,type,device:str,cali_data: torch.Tensor,
                         batch_size: int = 32, iters: int = 20000, weight: float = 0.001, opt_mode: str = 'cs',
                         asym: bool = False, include_act_func: bool = True, b_range: tuple = (20, 2),
                         warmup: float = 0.0, act_quant: bool = False, weight_quant: bool = False, lr: float = 4e-5, p: float = 2.0,
                         multi_gpu: bool = False, last_stage:bool = False,
                         prob: float = 1.0, round_mode: str = 'learned_hard_sigmoid'
                         ):

    # optimizer = AdamW(filter(lambda p: p.requires_grad, layer.parameters()), lr=lr)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, layer.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)


    loss_mode = 'none'

    model = model.to(device)
    teacher_model = teacher_model.to(device)

    # Save data before optimizing the rounding获取的是fpmodel的输出
    cached_inps, cached_outs = save_inp_oup_data(model, layer, teacher_model, T_module,
                                                 cali_data, asym, act_quant, weight_quant, batch_size, last_stage=last_stage)

    if cached_inps == None or cached_outs == None:
        print()#输出换行
        return False

    if opt_mode != 'mse' and opt_mode != 'cs':
        cached_grads = save_grad_data(model, layer, cali_data, act_quant=act_quant,weight_quant=weight_quant, batch_size=batch_size)
    else:
        cached_grads = None

    # if cached_grads== None:
    #     opt_mode = 'mse'

    loss_func = LossFunction(layer, round_loss=loss_mode, weight=weight,
                             max_count=iters, rec_loss=opt_mode, b_range=b_range,
                             decay_start=0, warmup=warmup, p=p)

    print("\n第", layer_i, "层的type:", type," 误差计算方法:", opt_mode)
    start=time.time()
    for i in range(iters):
        idx = torch.randperm(cached_inps.size(0))[:batch_size]

        cur_inp = cached_inps[idx].to(device)
        cur_out = cached_outs[idx].to(device)


        if opt_mode == 'cs' or opt_mode == 'mse':
            cur_grad = None
        else :
            cur_grad = cached_grads[idx]

        optimizer.zero_grad()
        model.eval()
        layer.train()
        out_quant = layer(cur_inp)#进行前向传播，获得量化layer的输出
        err_L = loss_func(out_quant, cur_out, cur_grad)
        err_L.backward(retain_graph=True)
        optimizer.step()
        if scheduler:
            scheduler.step()



        err= err_L
        if i == 0:
            initial_error = err
            print("初始误差:", initial_error.item())
            print(err.item(), end="-->")
            # generate_num_image_total_layer(iters,cur_out, out_quant,layer_i,type)
            # generate_weight_image(iters,layer, layer_i, type)

    print(err.item(),end=' ')


    lr_r= lr
    iter_r= iters
    while initial_error < err and iter_r > 0:  # 如果重构误差没有下降，则进行重构迭代
        iter_r=iter_r//2
        lr_r = lr_r * 0.1
        # optimizer_r= AdamW(filter(lambda p: p.requires_grad, layer.parameters()), lr=lr_r)
        optimizer_r = torch.optim.Adam(filter(lambda p: p.requires_grad, layer.parameters()), lr=lr_r)
        scheduler_r = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_r, T_max=iter_r, eta_min=0.)


        for i in range(iter_r):
            idx = torch.randperm(cached_inps.size(0))[:batch_size]

            cur_inp = cached_inps[idx].to(device)
            cur_out = cached_outs[idx].to(device)

            if opt_mode == 'cs' or opt_mode == 'mse':
                cur_grad = None
            else:
                cur_grad = cached_grads[idx]

            optimizer.zero_grad()
            model.eval()
            layer.train()
            out_quant = layer(cur_inp)  # 进行前向传播，获得量化layer的输出
            err_L = loss_func(out_quant, cur_out, cur_grad)
            err_L.backward(retain_graph=True)
            optimizer_r.step()
            if scheduler_r:
                scheduler_r.step()

            err = err_L
        print("-->"+ str(err.item()), end=" ")
    print("\n最终误差:", err.item())
    # generate_num_image_total_layer(iters,cur_out, out_quant, layer_i, type,after_recon=True)
    # generate_weight_image(iters, layer, layer_i, type,after_recon=True)
    print("该层重构耗时：", time.time()-start, "s")
    torch.cuda.empty_cache()
    return initial_error.item()

def adaround_layer_reconstruction(model, layer, teacher_model, T_module, cali_data: torch.Tensor,
                                  batch_size: int = 32, iters: int = 20000, weight: float = 0.001, opt_mode: str = 'mse',
                         asym: bool = False, include_act_func: bool = True, b_range: tuple = (20, 2),
                         warmup: float = 0.0, act_quant: bool = False, weight_quant: bool = False, lr: float = 4e-5, p: float = 2.0,
                         multi_gpu: bool = False, last_stage:bool = False,
                         prob: float = 1.0, round_mode: str = 'learned_hard_sigmoid'):
    w_para, a_para = [], []
    w_opt, w_scheduler = None, None
    weight_quantizer = layer.w_quantizer
    # assert isinstance(weight_quantizer, adaround_quantizer) is True
    weight_quantizer.init(layer.weight.data, round_mode)
    w_para += [weight_quantizer.alpha]
    a_opt, a_scheduler = None, None  # 因为只优化一层，所以不做激活值的优化
    w_opt = torch.optim.Adam(w_para)

    loss_func = LossFunction(layer, weight=weight, max_count=iters,
                             b_range=b_range,
                             warmup=warmup)

    '''start training'''
    # print('start tuning by adaround')
    # Save data before optimizing the rounding获取的是fpmodel的输出
    cached_inps, cached_outs = save_inp_oup_data(model, layer, teacher_model, T_module,
                                                 cali_data, asym, act_quant, weight_quant, batch_size,
                                                 last_stage=last_stage)
    if cached_inps == None or cached_outs == None:
        print()  # 输出换行
        return False
    cached_grads = None

    if prob < 1.0:
        # cache inps: drop x args x batch x data
        sz = len(cached_inps[0][0])
        num_args = len(cached_inps[0])
    else:
        # cache inps: args x batch x data
        sz = len(cached_inps[0])
        num_args = len(cached_inps)
    device = 'cuda'
    for i in range(iters):  #没考虑qdrop，还没看懂
        idx = torch.randperm(cached_inps.size(0))[:batch_size]
        cur_inp = cached_inps[idx].to(device)
        cur_out = cached_outs[idx].to(device)
        cur_grad = cached_grads[idx] if opt_mode != 'mse' else None
        # idx = np.random.randint(0, sz)
        # cur_args = []
        # for a in range(num_args):
        #     if prob < 1.0:
        #         cur_inp = to_device(cached_inps[0][a][idx], device)
        #         cur_sym = to_device(cached_inps[1][a][idx], device)
        #         cur_inp = torch.where(torch.rand_like(cur_inp) < prob, cur_inp, cur_sym)
        #     else:
        #         cur_inp = to_device(cached_inps[a][idx], device)
        #     cur_args.append(cur_inp)
        # cur_args = tuple(cur_args)
        # cur_out = to_device(cached_outs[idx], device)
        if a_opt:
            a_opt.zero_grad()
        w_opt.zero_grad()
        out_quant = layer(cur_inp)
        err = loss_func(out_quant, cur_out)
        if i == 0:
            print(err.item(), end="-->")
        err.backward()
        w_opt.step()
        if a_opt:
            a_opt.step()
        if w_scheduler:
            w_scheduler.step()
        if a_scheduler:
            a_scheduler.step()
    torch.cuda.empty_cache()
    print(err.item())


    if isinstance(layer, _FUSED_TYPE):
        # We need to do bn fold simulation here.
        weight_quantizer = layer.w_quantizer
        scale_factor = layer.bn.weight / torch.sqrt(layer.bn.running_var + layer.bn.eps)
        merged_rounded_weight = weight_quantizer.get_hard_value(
            layer.weight.data * scale_factor.reshape([-1] + [1] * (len(layer.weight.shape) - 1)))
        layer.weight.data = merged_rounded_weight / scale_factor.reshape(
            [-1] + [1] * (len(merged_rounded_weight.shape) - 1))
        weight_quantizer.adaround = False
    elif isinstance(layer, _ADAROUND_SUPPORT_TYPE):
        assert not hasattr(layer, 'bn'), 'Layer {} with type {} has BN ! Should not reach here.'.format(type(layer))
        weight_quantizer = layer.w_quantizer
        layer.weight.data = weight_quantizer.get_hard_value(layer.weight.data)
        weight_quantizer.adaround = False
    if isinstance(layer, torch.quantization.FakeQuantizeBase):
        layer.prob = 1.0  # recover to promise that drop activation quantization only occurs at reconstruction phase


def block_reconstruction(model, block, teacher_model, T_module, cali_data: torch.Tensor,
                         batch_size: int = 32, iters: int = 20000, weight: float = 0.01, opt_mode: str = 'mse',
                         asym: bool = False, b_range: tuple = (20, 2),
                         warmup: float = 0.0, act_quant: bool = False, weight_quant: bool = False, lr: float = 4e-5,
                         p: float = 2.0,
                         last_stage: bool = False):
    """
    Block reconstruction to optimize the output from each block.
    """

    # set_quant_state(block, input_quant=act_quant, weight_quant=weight_quant)
    #
    # for name, module in block.named_modules():
    #     if isinstance(module, torch.nn.LayerNorm):
    #         module.weight.requires_grad = False
    #         module.bias.requires_grad = False
    #     if isinstance(module, UniformQuantizer):
    #         if hasattr(module, 'delta') and module.delta is not None:
    #             module.delta.requires_grad = False
    #         if hasattr(module, 'zero_point') and module.zero_point is not None:
    #             module.zero_point.requires_grad = False
    #     if isinstance(module, LogSqrt2Quantizer):
    #         if hasattr(module, 'delta') and module.delta is not None:
    #             module.delta.requires_grad = False

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, block.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)

    loss_mode = 'none'
    rec_loss = opt_mode

    loss_func = LossFunction(block, round_loss=loss_mode, weight=weight, max_count=iters, rec_loss=rec_loss,
                             b_range=b_range, decay_start=0, warmup=warmup, p=p)

    # Save data before optimizing the rounding
    cached_inps, cached_outs = save_inp_oup_data(model, block, teacher_model, T_module,
                                                 cali_data, asym, act_quant, weight_quant, batch_size,
                                                 last_stage=last_stage)

    cached_grads = None
    device = "cuda"
    block.train()

    for i in range(iters):
        idx = torch.randperm(cached_inps.size(0))[:batch_size]
        cur_inp = cached_inps[idx].to(device)
        cur_out = cached_outs[idx].to(device)
        cur_grad = cached_grads[idx].to(device) if opt_mode != 'mse' else None

        optimizer.zero_grad()
        out_quant = block(cur_inp)

        err = loss_func(out_quant, cur_out, cur_grad)

        err.backward(retain_graph=True)

        optimizer.step()
        if scheduler:
            scheduler.step()
    block.eval()
    torch.cuda.empty_cache()


def to_device(data, device='cpu'):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        for key in data:
            data[key] = to_device(data[key], device)
        return data
    elif isinstance(data, list):
        for idx, _ in enumerate(data):
            data[idx] = to_device(data[idx], device)
        return data
    else:
        return data