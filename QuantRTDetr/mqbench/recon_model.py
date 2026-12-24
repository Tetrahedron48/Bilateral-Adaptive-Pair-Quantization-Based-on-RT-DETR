from operator import index

import numpy as np
import torch
import torch.nn as nn
from QuantRTDetr.mqbench.fake_quantize import AdaRoundFakeQuantize, QDropFakeQuantize

from QuantRTDetr.mqbench.quant_modules import QuantConv2d, QuantLinear
from QuantRTDetr.mqbench.reconstruction.layer_block_recon import adaround_layer_reconstruction, layer_reconstruction

from QuantRTDetr.rtdetr.misc import dist
from QuantRTDetr.rtdetr.nn.hybrid_encoder import HybridEncoder
from QuantRTDetr.rtdetr.nn.rtdetr_decoder import RTDETRTransformer


def recon_model(solver, model: nn.Module, teacher_model: nn.Module, **kwargs):

    error=[]
    batch_size=2

    device = "cuda" if torch.cuda.is_available() else "cpu"

    q_model = model
    fp_model = teacher_model

    def recon_model(model: nn.Module, teacher_model: nn.Module,layer_i,type):
        for a, b in zip(model.named_children(), teacher_model.named_children()):
            name, module = a
            _, T_module = b
            if isinstance(module, HybridEncoder):
                type='encoder'
            if isinstance(module, RTDETRTransformer):
                type='decoder'
            if isinstance(module, (QuantConv2d,QuantLinear)):
                # if module.ignore_reconstruction is True:
                #     print('Ignore reconstruction of layer {}'.format(name))
                #     continue
                # else:
                if(isinstance(module.w_quantizer,AdaRoundFakeQuantize)#只考虑权重是adaround量化器的情况
                        or isinstance(module.w_quantizer,QDropFakeQuantize) ):#  如果是adaround量化器单独处理
                    print('Adaround Reconstruction for layer {}:'.format(module._get_name()), end=" ")
                    adaround_layer_reconstruction(q_model, module, fp_model, T_module, **kwargs)  # 重构某层的模型
                else:
                    print('\n',layer_i,': Reconstruction for layer {}:'.format(module._get_name()), end=" ")

                    initial_error=layer_reconstruction(q_model, module, fp_model, T_module,layer_i=layer_i,type=type,device=device, **kwargs) # 重构某层的模型
                    error.append(initial_error)
                    layer_i+=1

            # elif isinstance(module, type(q_model.blocks[0])):
            #         print('Reconstruction for block {}'.format(name))
            #         block_reconstruction(q_model, module, fp_model, T_module, **kwargs)
            else:
                layer_i=recon_model(module, T_module,layer_i,type)

        return layer_i


    layer_i=0
    type='backbone'
    recon_model(q_model, fp_model,layer_i,type)

    return error




