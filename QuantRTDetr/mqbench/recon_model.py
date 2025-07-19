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
                    if type=='backbone':
                        inp_Gs=inps_backbone
                        out_Gs=outs_backbone
                    if type=='encoder':
                        inp_Gs=outs_backbone
                        out_Gs=outs_encoder
                    if type=='decoder':
                        inp_Gs=outs_encoder
                        out_Gs=outs_decoder
                    initial_error=layer_reconstruction(q_model, module, fp_model, T_module,inp_Gs,out_Gs,layer_i=layer_i,type=type,device=device, **kwargs) # 重构某层的模型
                    error.append(initial_error)
                    layer_i+=1

            # elif isinstance(module, type(q_model.blocks[0])):
            #         print('Reconstruction for block {}'.format(name))
            #         block_reconstruction(q_model, module, fp_model, T_module, **kwargs)
            else:
                layer_i=recon_model(module, T_module,layer_i,type)

        return layer_i


    inps_backbone = []
    outs_backbone = []

    outs_encoder = []

    outs_decoder = []

    for i in range(int(kwargs.get("cali_data").size(0) / batch_size)):
        inp_backbone= kwargs.get("cali_data")[i * batch_size:(i + 1) * batch_size].to(device)
        teacher_model.eval()
        with torch.no_grad():
            # Backbone
            out_backbone = teacher_model.backbone(inp_backbone)

            # Encoder
            out_encoder = teacher_model.encoder(out_backbone)

            # Decoder
            out_decoder = teacher_model.decoder(out_encoder, None)

            # Gather inputs and outputs
            inps_backbone.append(inp_backbone)

            outs_backbone.append(out_backbone)

            outs_encoder.append(out_encoder)

            outs_decoder.append(out_decoder)




    layer_i=0
    type='backbone'
    recon_model(q_model, fp_model,layer_i,type)

    return error




