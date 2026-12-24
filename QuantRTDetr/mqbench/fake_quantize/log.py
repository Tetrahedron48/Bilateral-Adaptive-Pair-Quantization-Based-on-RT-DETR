import torch
import torch.nn as nn

from QuantRTDetr.mqbench.fake_quantize.quantize_base import QuantizeBase
from QuantRTDetr.plot import generate_weight_image_calib


def lp_loss(pred, tgt, p=2.0, reduction='none'):
    """
    loss function measured in L_p Norm
    """
    if reduction == 'none':
        return (pred-tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred-tgt).abs().pow(p).mean()

def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x

class LogQuantizer(QuantizeBase):
    """
    PyTorch Function that can be used for asymmetric quantization (also called uniform affine
    quantization). Quantizes its argument in the forward pass, passes the gradient 'straight
    through' on the backward pass, ignoring the quantization that occurred.
    Based on https://arxiv.org/abs/1806.08342.
    :param n_bits: number of bit for quantization
    :param channel_wise: if True, compute scale and zero_point in each channel
    """
    def __init__(self,observer,**observer_kwargs):
        super(LogQuantizer, self).__init__(observer, **observer_kwargs)
        assert 2 <= self.bitwidth <= 8, 'bitwidth not supported'
        self.n_levels = 2 ** (self.bitwidth-1)
        self.bias_pos = None
        self.taus_pos = None
        self.bias_neg = None
        self.taus_neg = None
        self.scale_pos = None
        self.scale_neg = None
        self.flag = 0

    def forward(self, x: torch.Tensor):
        if self.observer_enabled[0] == 1 and self.flag == 0:
            self.activation_post_process(x.detach())
            self.bias_pos=self.activation_post_process.bias_pos
            self.taus_pos = self.activation_post_process.taus_pos
            self.bias_neg = self.activation_post_process.bias_neg
            self.taus_neg = self.activation_post_process.taus_neg
            self.scale_pos = self.activation_post_process.scale_pos
            self.scale_neg = self.activation_post_process.scale_neg
            self.flag = 1

        if self.fake_quant_enabled[0] == 1:
            x_pos = x.clone()
            x_neg = x.clone()
            zero_point = self.activation_post_process.zero_point
            # zero_point = torch.median( x)
            mask_pos=x<zero_point
            mask_neg=x>=zero_point
            x_pos_q = self.activation_post_process.quantize(x_pos,self.scale_pos,self.taus_pos,self.bias_pos,zero_point,'pos')
            x_neg_q = self.activation_post_process.quantize(x_neg,self.scale_neg,self.taus_neg,self.bias_neg,zero_point,'neg')
            # x_pos_q = self.quantize(x_pos, self.scale_pos, self.taus_pos, self.bias_pos, zero_point, 'pos')
            # x_neg_q = self.quantize(x_neg, self.scale_neg, self.taus_neg, self.bias_neg, zero_point, 'neg')
            x_pos_q = torch.where(mask_pos, torch.zeros_like(x_pos_q), x_pos_q)
            x_neg_q = torch.where(mask_neg, torch.zeros_like(x_neg_q), x_neg_q)
            x = x_pos_q + x_neg_q
        return x