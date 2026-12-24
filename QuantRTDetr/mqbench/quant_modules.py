import copy

import torch.nn as nn
import torch.nn.functional as F

from QuantRTDetr.plot import generate_num_image_total, generate_weight_image_calib


class QuantConv2d(nn.Conv2d):
    """
    Class to quantize weights of given convolutional layer
    """
    def __init__(self,
                in_channels: int,
                out_channels: int,
                kernel_size,
                stride=1,
                padding=0,
                dilation=1,
                groups: int = 1,
                bias: bool = True,
                w_quantizer = None,   # 权重的量化器
                a_quantizer = None,   # 激活值的量化器
                skip=False # 是否为豁免层
                 ):
        super(QuantConv2d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        # self.w_quantizer = w_quantizer
        # self.a_quantizer = a_quantizer
        self.w_quantizer = copy.deepcopy(w_quantizer)
        self.a_quantizer = copy.deepcopy(a_quantizer)
        self.skip = skip
    # def __repr__(self):
    #     return super(QuantConv2d, self).__repr__() + self.w_quantizer.extra_repr()+self.a_quantizer.extra_repr()

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    def forward(self, x):
        x1 = self.a_quantizer(x)
        w = self.weight
        w1 = self.w_quantizer(self.weight)
        # generate_num_image_total(self.weight, w1,'weight')
        out = F.conv2d(
            x1,
            w1,
            self.bias, 
            self.stride, 
            self.padding, 
            self.dilation, 
            self.groups
        )
        # out = self.a_quantizer(out)
        # genrate_num_image_total(out, out_q,'activation')
        return out


class QuantLinear(nn.Linear):
    """
    Class to quantize weights of given Linear layer
    """
    def __init__(self,
                 in_features,
                 out_features,
                 w_quantizer=None,  # 权重的量化器
                 a_quantizer=None, # 激活值的量化器
                 skip=False    # 是否为豁免层
                 ):
        super(QuantLinear, self).__init__(in_features, out_features)
        self.w_quantizer = copy.deepcopy(w_quantizer)
        self.a_quantizer = copy.deepcopy(a_quantizer)
        self.skip = skip
    def __repr__(self):
        return super(QuantLinear, self).__repr__() + self.w_quantizer.extra_repr()+self.a_quantizer.extra_repr()

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    def forward(self, x):
        """
        using quantized weights to forward input x
        """
        x1 = self.a_quantizer(x)
        w1 = self.w_quantizer(self.weight)
        out = F.linear(x1, weight=w1, bias=self.bias)
        # out_q = self.a_quantizer(out)
        # generate_num_image_total(out, out_q)
        return out
