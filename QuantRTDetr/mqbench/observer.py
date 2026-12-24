import math
from typing import Tuple

import torch
from torch.autograd import grad

from QuantRTDetr.plot import generate_weight_image_calib, generate_activation_image, generate_num_image_total

_version_under_1100 = int(torch.__version__.split('.')[1]) < 10
# from mqbench.fake_quantize.quantize_base import _version_under_1100
# from mqbench.utils import sync_tensor, pot_quantization, is_symmetric_quant
# from mqbench.utils.logger import logger
# from mqbench.utils.hook import PerChannelLoadHook
from torch.quantization.observer import _ObserverBase
from functools import partial


def pot_quantization(tensor: torch.Tensor, mode='round'):
    log2t = torch.log2(tensor)
    if mode == 'round':
        log2t = (torch.round(log2t) - log2t).detach() + log2t
    else:
        assert mode == 'floor'
        log2t = (torch.floor(log2t) - log2t).detach() + log2t
    return 2 ** log2t



def is_symmetric_quant(qscheme: 'torch.qscheme') -> bool:
    return qscheme in [torch.per_tensor_symmetric, torch.per_channel_symmetric]

class PerChannelLoadHook:
    def __init__(self, module, hook_param=["scale", "zero_point"]):
        self.hook = module._register_load_state_dict_pre_hook(partial(self.hook_fn, module=module))
        self.hook_param = hook_param

    def hook_fn(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
                module):
        if module.ch_axis == -1:
            # no per-channel parameters
            return
        for module_key, param in module._parameters.items():
            if module_key not in self.hook_param:
                continue
            candidate = prefix + module_key
            if candidate in state_dict:
                input_param = state_dict[candidate]
                if param.shape != input_param.shape:
                    param.data = torch.ones_like(input_param, dtype=param.dtype, device=param.device)
        for module_key, param in module._buffers.items():
            if module_key not in self.hook_param:
                continue
            candidate = prefix + module_key
            if candidate in state_dict:
                input_param = state_dict[candidate]
                if param.shape != input_param.shape:
                    param.data = torch.ones_like(input_param, dtype=param.dtype, device=param.device)

    def close(self):
        self.hook.remove()


class ObserverBase(_ObserverBase):
    '''
        Support per-tensor / per-channel.
        dtype: quant min/max can be infered using dtype, we actually do not need this.量化时的最小/最大值可以通过数据类型（dtype）推断出来
        qscheme: quantization scheme量化方案（quantization scheme），指定量化的具体策略
        reduce_range: special for fbgemm to avoid overflow特别针对fbgemm（Facebook的GEMM库）以避免溢出
        quant_min: fix point value min定点数的最小值
        quant_max: fix point value max定点数的最大值
        ch_axis: per-channel axis or per-tensor(-1)指定是按通道（per-channel）的轴还是按张量（per-tensor，此时为-1）。
        above is similiar to torch observer.
        pot_scale: indecate wheather scale is power of two.指示比例（scale）是否为2的幂次
        dtype：，实际上我们并不需要这个参数。
    '''

    min_val: torch.Tensor
    max_val: torch.Tensor

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None):
        # Since torch 1.10, function calculate_qmin_qmax is not a member function of observer,
        # but import from utils. It is hard to control. We use try...except here.
        stored_min, sotred_max = quant_min, quant_max
        if quant_max is not None and quant_min is not None and (quant_max - quant_min + 1 > 256):
            quant_min, quant_max = -128, 127
        super(ObserverBase, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max)
        self.quant_min = stored_min
        self.quant_max = sotred_max
        self.quant_min, self.quant_max = self._calculate_qmin_qmax()
        self.ch_axis = ch_axis
        self.pot_scale = pot_scale
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.load_state_dict_hook = PerChannelLoadHook(self)

    @torch.jit.export
    def calculate_qparams(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Calculates the quantization parameters."""
        scale, zero_point = self._calculate_qparams(self.min_val, self.max_val)
        # scale.data = sync_tensor(scale).data
        # zero_point.data = sync_tensor(zero_point).data
        if self.pot_scale:
            scale = pot_quantization(scale)
        return scale, zero_point

    @torch.jit.export
    def _calculate_qmin_qmax(self) -> Tuple[int, int]:
        r"""Calculates actual qmin and qmax based on the quantization range,
        observer datatype and if range is reduced.
        """
        if self.has_customized_qrange:
            quant_min, quant_max = self.quant_min, self.quant_max
        else:
            # Fallback onto default 8-bit qmin and qmax calculation if dynamic range is not used.
            if self.dtype == torch.qint8:
                if self.reduce_range:
                    quant_min, quant_max = -64, 63
                else:
                    quant_min, quant_max = -128, 127
            elif self.dtype == torch.quint8:
                if self.reduce_range:
                    quant_min, quant_max = 0, 127
                else:
                    quant_min, quant_max = 0, 255
            else:
                quant_min, quant_max = 0, 15
        return quant_min, quant_max

    @torch.jit.export
    def extra_repr(self):
        return "min_val={}, max_val={} ch_axis={} pot={}".format(self.min_val if self.ch_axis == -1 else 'List',
                                                                 self.max_val if self.ch_axis == -1 else 'List',
                                                                 self.ch_axis, self.pot_scale)


class MinMaxObserver(ObserverBase):
    '''
    Calculate minmax of whole calibration dataset.
    '''

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None):
        super(MinMaxObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                             ch_axis, pot_scale, factory_kwargs)

    def forward(self, x_orig):
        r"""记录输入张量 x 的运行最小值和最大值，用于量化参数计算。
        
        Args:
            x_orig (torch.Tensor): 原始输入张量
            
        Returns:
            torch.Tensor: 与输入相同的张量 x
        """
        # 如果输入张量为空，直接返回
        if x_orig.numel() == 0:
            return x_orig
            
        # 将输入张量转换为与 min_val 相同的数据类型
        x = x_orig.to(self.min_val.dtype)
        
        # 根据是否为按通道量化选择不同的处理方式
        if self.ch_axis == -1:
            # 全张量量化：计算整个张量的最小值和最大值
            min_val_cur, max_val_cur = torch.aminmax(x)
        else:
            # 按通道量化：重新排列张量以将通道轴移到最前面
            x_dim = x.size()
            # 创建新的轴顺序列表
            new_axis_list = [i for i in range(len(x_dim))]
            # 交换通道轴和第0轴
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            # 重新排列张量维度
            y = x.permute(new_axis_list)
            # 将除第0维外的所有维度展平
            y = torch.flatten(y, start_dim=1)
            # 计算每个通道的最小值和最大值（沿第1维）
            min_val_cur, max_val_cur = torch.aminmax(y, 1)
        
        # 更新运行最小值和最大值
        self.min_val = torch.min(self.min_val, min_val_cur)
        self.max_val = torch.max(self.max_val, max_val_cur)

        return x


class MinMaxFloorObserver(ObserverBase):
    '''
    Calculate minmax of whole calibration dataset with floor but round.
    '''

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None):
        super(MinMaxFloorObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                                  ch_axis, pot_scale, factory_kwargs)
        '''
        The quant_type could be 'input', 'param', 'tensor', the co-responding
        range is 1, 5, 5,
        mth is 2, 3, 2
        '''
        self.quant_type = None


    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        if self.ch_axis == -1:
            min_val_cur, max_val_cur = torch.aminmax(x)
        else:
            #logger.warn('The per-tensor observer does not support per-channel min-max!')
            min_val_cur, max_val_cur = torch.aminmax(x)

        self.min_val = min_val_cur
        self.max_val = max_val_cur
        self._x = x
        return x

    def calculate_qparams(self):
        if self.quant_type is None:
            raise ValueError('You should set the observer type before forward!')
        else:
            scale_range = 1 if self.quant_type == 'input' else 5
            mth = 3 if self.quant_type == 'param' else 2
        scale, zero_point = self._calculate_qparams(self.min_val, self.max_val)
        scale.data = scale.data * 0 + max(self.min_val / self.quant_min, self.max_val / self.quant_max)
        if scale < 2 ** -15:
            max_scale = 0
        else:
            max_scale = 1 / scale
            max_scale = torch.floor(max_scale.log2())
        min_loss = torch.tensor([float('inf')])
        final_scale = max_scale
        max_scale = int(max_scale)
        for s in range(max_scale, max_scale + scale_range):
            _s = 1 / 2 ** s
            if mth == 3:
                new_x = _s * torch.clamp(torch.round(self._x / _s), self.quant_min, self.quant_max)
            elif mth == 2:
                new_x = torch.clamp(self._x / _s, self.quant_min, self.quant_max)
                new_x = torch.where((new_x < 0) & (new_x - new_x.floor() == 0.5), new_x.ceil(), new_x.round())
                new_x *= _s
            loss = ((new_x - self._x)**2).sum()
            min_loss = min_loss.to(loss.device)
            if loss < min_loss:
                min_loss = loss
                final_scale = s
        final_scale = min(final_scale, 12)
        scale = scale.data * 0 + 1 / (2 ** final_scale)
        zero_point = torch.zeros_like(zero_point)
        if not is_symmetric_quant(self.qscheme):
            if self.min_val >= 0.:
                zero_point = self.quant_min - torch.round(self.min_val / scale)
        # sync_tensor(scale)
        # sync_tensor(zero_point)
        return scale, zero_point

    def set_quant_type(self, qtype):
        self.quant_type = qtype


class EMAMinMaxObserver(ObserverBase):
    """Moving average min/max among batches.
    """

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False,
                 quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, ema_ratio=0.9,
                 factory_kwargs=None):
        super(EMAMinMaxObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                                ch_axis, pot_scale, factory_kwargs)
        self.ema_ratio = ema_ratio

    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        if self.ch_axis == -1:
            min_val_cur, max_val_cur = torch.aminmax(x)
        else:
            x_dim = x.size()
            new_axis_list = [i for i in range(len(x_dim))]  # noqa: C416
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            y = x.permute(new_axis_list)
            y = torch.flatten(y, start_dim=1)
            min_val_cur, max_val_cur = torch.aminmax(y, 1)

        if self.max_val.numel() <= 1 and self.max_val.isinf():
            self.min_val = min_val_cur
            self.max_val = max_val_cur
        else:
            self.min_val = self.min_val * self.ema_ratio + min_val_cur * (1.0 - self.ema_ratio)
            self.max_val = self.max_val * self.ema_ratio + max_val_cur * (1.0 - self.ema_ratio)
        return x


class PoTModeObserver(ObserverBase):
    r"""Records the most frequent Potscale of ``x``."""
    """
    Borrow from vitis
    https://github.com/Xilinx/Vitis-AI/blob/master/tools/Vitis-AI-Quantizer/vai_q_pytorch/pytorch_binding/pytorch_nndct/quantization/torchquantizer.py
    """

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False,
                 quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, factory_kwargs=None):
        super(PoTModeObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max, ch_axis, pot_scale, factory_kwargs)
        self.quant_type = None
        self.counter = [0] * 20

    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        if self.ch_axis == -1:
            min_val_cur, max_val_cur = torch.aminmax(x)
        else:
            # logger.warn('The per-tensor observer does not support per-channel min-max!')
            min_val_cur, max_val_cur = torch.aminmax(x)

        self.min_val = min_val_cur
        self.max_val = max_val_cur
        self._x = x
        return x

    def calculate_qparams(self):
        if self.quant_type is None:
            raise ValueError('You should set the observer type before forward!')
        else:
            scale_range = 1 if self.quant_type == 'input' else 5
            mth = 3 if self.quant_type == 'param' else 2
        scale, zero_point = self._calculate_qparams(self.min_val, self.max_val)
        scale.data = scale.data * 0 + max(self.min_val / self.quant_min, self.max_val / self.quant_max)
        if scale < 2 ** -15:
            max_scale = 0
        else:
            max_scale = 1 / scale
            max_scale = torch.floor(max_scale.log2())
        min_loss = torch.tensor([float('inf')])
        final_scale = max_scale
        max_scale = int(max_scale)
        for s in range(max_scale, max_scale + scale_range):
            _s = 1 / 2 ** s
            if mth == 3:
                new_x = _s * torch.clamp(torch.round(self._x / _s), self.quant_min, self.quant_max)
            elif mth == 2:
                new_x = torch.clamp(self._x / _s, self.quant_min, self.quant_max)
                new_x = torch.where((new_x < 0) & (new_x - new_x.floor() == 0.5), new_x.ceil(), new_x.round())
                new_x *= _s
            loss = ((new_x - self._x)**2).sum()
            min_loss = min_loss.to(loss.device)
            if loss < min_loss:
                min_loss = loss
                final_scale = s
        final_scale = min(final_scale, 12)
        self.counter[final_scale + 7] += 1
        final_scale = self.counter.index(max(self.counter)) - 7
        scale = scale.data * 0 + 1 / (2 ** final_scale)
        zero_point = torch.zeros_like(zero_point)
        if not is_symmetric_quant(self.qscheme):
            if self.min_val >= 0.:
                zero_point = self.quant_min - torch.round(self.min_val / scale)
        # sync_tensor(scale)
        # sync_tensor(zero_point)
        return scale, zero_point

    def set_quant_type(self, qtype):
        self.quant_type = qtype


class EMAQuantileObserver(ObserverBase):
    """Moving average quantile among batches.
    """

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False,
                 quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, ema_ratio=0.9,
                 threshold=0.99999, bins=2048, factory_kwargs=None):
        super(EMAQuantileObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                                  ch_axis, pot_scale, factory_kwargs)
        assert self.ch_axis == -1, "Quantile observer only support in per-tensor scheme."
        self.ema_ratio = ema_ratio
        self.threshold = threshold
        self.bins = bins

    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        min_val_cur, max_val_cur = torch.aminmax(x)
        max_hist_range = torch.max(-min_val_cur, max_val_cur)
        hist = torch.histc(torch.abs(x), bins=self.bins, min=0., max=max_hist_range)
        cur_total = 0
        clip_value = max_hist_range
        for i, cnt in enumerate(hist):
            if cur_total + cnt >= self.threshold * x.numel():
                clip_value = (i + 0.5) * (max_hist_range / self.bins)
                break
            cur_total += cnt

        if self.max_val.numel() <= 1 and self.max_val.isinf():
            self.min_val = max(min_val_cur, -clip_value)
            self.max_val = min(max_val_cur, clip_value)
        else:
            self.min_val = self.min_val * self.ema_ratio + max(min_val_cur, -clip_value) * (1.0 - self.ema_ratio)
            self.max_val = self.max_val * self.ema_ratio + min(max_val_cur, clip_value) * (1.0 - self.ema_ratio)
        return x


class ClipStdObserver(ObserverBase):
    """Clip std.
    """

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False,
                 quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, std_scale=2.6,
                 factory_kwargs=None):
        super(ClipStdObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                              ch_axis, pot_scale, factory_kwargs=None)
        self.std_scale = std_scale

    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        if self.ch_axis == -1:
            min_val_cur, max_val_cur = torch.aminmax(x)
            mean = x.mean()
            std = x.std()
        else:
            x_dim = x.size()
            new_axis_list = [i for i in range(len(x_dim))]
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            y = x.permute(new_axis_list)
            y = torch.flatten(y, start_dim=1)
            min_val_cur, max_val_cur = torch.aminmax(y, 1)
            mean = y.mean(1)
            std = y.std(1)

        # using statistics to clip min and max
        min_val = torch.minimum(mean - self.std_scale * std, min_val_cur)
        max_val = torch.maximum(mean + self.std_scale * std, max_val_cur)

        self.min_val = min_val
        self.max_val = max_val

        return x


class LSQObserver(ObserverBase):
    '''
    LSQ observer.
    '''

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False,
                 quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, factory_kwargs=None):
        super(LSQObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                          ch_axis, pot_scale, factory_kwargs)
        self.tensor_norm = None

    def forward(self, x_orig):
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        if self.ch_axis == -1:
            self.tensor_norm = x.abs().mean()
            self.min_val, self.max_val = torch.aminmax(x)
        else:
            # compute channel-wise mean
            x_dim = x.size()
            new_axis_list = [i for i in range(len(x_dim))]
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            y = x.permute(new_axis_list)
            y = torch.flatten(y, start_dim=1)
            self.tensor_norm = y.abs().mean(1)
            self.min_val, self.max_val = torch.aminmax(y, 1)

        return x

    def calculate_qparams(self):
        scale = 2 * self.tensor_norm / math.sqrt(self.quant_max)
        zero_point = torch.zeros_like(self.tensor_norm)
        # sync_tensor(scale)
        # sync_tensor(zero_point)
        if self.pot_scale:
            scale = pot_quantization(scale)
        if not is_symmetric_quant(self.qscheme):
            zero_point = self.quant_min - torch.round(self.min_val / scale)
        return scale, zero_point


class LSQPlusObserver(ObserverBase):
    '''
    LSQ+ observer.
    '''

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False,
                 quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, factory_kwargs=None):

        super(LSQPlusObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                              ch_axis, pot_scale, factory_kwargs)
        self.mean = None
        self.std = None

    def forward(self, x_orig):
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.to(self.min_val.dtype)
        if self.ch_axis == -1:
            self.mean = x.mean()
            self.std = x.std()
            self.min_val, self.max_val = torch.aminmax(x)
        else:
            # compute channel-wise mean
            x_dim = x.size()
            new_axis_list = [i for i in range(len(x_dim))]  # noqa: C416
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            y = x.permute(new_axis_list)
            y = torch.flatten(y, start_dim=1)
            self.mean = y.mean(1)
            self.std = y.std(1)
            self.min_val, self.max_val = torch.aminmax(y)

        return x

    def calculate_qparams(self):
        scale = torch.maximum((self.mean - 3 * self.std).abs(),
                              (self.mean + 3 * self.std).abs()) / (self.quant_max - self.quant_min + 1)
        # sync_tensor(scale)
        # sync_tensor(zero_point)
        if self.pot_scale:
            scale = pot_quantization(scale)
        zero_point = torch.zeros_like(self.mean)
        if not is_symmetric_quant(self.qscheme):
            if self.min_val >= 0.:
                zero_point = self.quant_min - torch.round(self.min_val / scale)
        return scale, zero_point


class MSEObserver(ObserverBase):
    '''
    Calculate mseobserver of whole calibration dataset.
    '''

    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False, p=2.0,
                 factory_kwargs=None):
        super(MSEObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                          ch_axis, pot_scale, factory_kwargs)
        self.p = p

    def lp_loss(self, pred, tgt, dim=None):
        """
        loss function measured in L_p Norm
        """
        return (pred - tgt).abs().pow(self.p).mean(dim) if dim else (pred - tgt).abs().pow(self.p).mean()


    def mse(self, x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor, iter=80):
        best_score = 1e+10
        best_min, best_max = torch.tensor([1.0], dtype=torch.float), torch.tensor([1.0], dtype=torch.float)
        best_min.copy_(x_min)
        best_max.copy_(x_max)
        for i in range(iter):
            new_min = x_min * (1.0 - (i * 0.01))
            new_max = x_max * (1.0 - (i * 0.01))
            scale, zero_point = self._calculate_qparams(new_min, new_max)
            x_q = torch.fake_quantize_per_tensor_affine(
                x, scale.item(), int(zero_point.item()),
                self.quant_min, self.quant_max)
            score = self.lp_loss(x_q, x)
            if score < best_score:
                best_score = score
                best_min, best_max = new_min, new_max
        return best_min, best_max

    def mse_perchannel(self, x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor, iter=80, ch_axis=0):
        assert x_min.shape == x_max.shape
        assert ch_axis >= 0, f'{ch_axis}'
        best_score = 1e+10 * torch.ones_like(x_min)
        best_min, best_max = x_min.clone(), x_max.clone()
        reduce_dim = tuple([i for i in range(len(x.shape)) if i != ch_axis])
        for i in range(iter):
            new_min = x_min * (1.0 - (i * 0.01))
            new_max = x_max * (1.0 - (i * 0.01))
            scale, zero_point = self._calculate_qparams(new_min, new_max)
            x_q = torch.fake_quantize_per_channel_affine(
                x, scale, zero_point.long() if _version_under_1100 else zero_point, ch_axis, 
                self.quant_min, self.quant_max)
            score = self.lp_loss(x_q, x, reduce_dim)
            update_idx = (score < best_score)
            best_score[update_idx] = score[update_idx]
            best_min[update_idx] = new_min[update_idx]
            best_max[update_idx] = new_max[update_idx]
        return best_min, best_max

    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.clone().detach().to(self.min_val.dtype)
        if self.ch_axis == -1:
            min_val_cur, max_val_cur = torch.aminmax(x)
            min_val_cur, max_val_cur = self.mse(x, min_val_cur, max_val_cur, iter=95)
        else:
            x_dim = x.size()
            new_axis_list = [i for i in range(len(x_dim))]
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            x_channel = x.permute(new_axis_list)
            y = torch.flatten(x_channel, start_dim=1)
            min_val_cur, max_val_cur = torch.aminmax(y, 1)
            min_val_cur, max_val_cur = self.mse_perchannel(x, min_val_cur, max_val_cur, iter=80, ch_axis=self.ch_axis)

        self.min_val = torch.min(self.min_val, min_val_cur)
        self.max_val = torch.max(self.max_val, max_val_cur)
        return x


class EMAMSEObserver(ObserverBase):
    '''
    Calculate mseobserver of whole calibration dataset.
    '''
    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 p=2.0, ema_ratio=0.9, factory_kwargs=None):
        super(EMAMSEObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                             ch_axis, pot_scale, factory_kwargs)
        self.ema_ratio = ema_ratio
        self.p = p

    def lp_loss(self, pred, tgt, dim=None):
        """
        loss function measured in L_p Norm
        """
        return (pred - tgt).abs().pow(self.p).mean(dim) if dim else (pred - tgt).abs().pow(self.p).mean()

    def mse(self, x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor, iter=80):
        best_score = 1e+10
        best_min, best_max = torch.tensor([1.0], dtype=torch.float), torch.tensor([1.0], dtype=torch.float)
        best_min.copy_(x_min)
        best_max.copy_(x_max)
        for i in range(iter):
            new_min = x_min * (1.0 - (i * 0.01))
            new_max = x_max * (1.0 - (i * 0.01))
            scale, zero_point = self._calculate_qparams(new_min, new_max)
            x_q = torch.fake_quantize_per_tensor_affine(
                x, scale.item(), int(zero_point.item()),
                self.quant_min, self.quant_max)
            score = self.lp_loss(x_q, x)
            if score < best_score:
                best_score = score
                best_min, best_max = new_min, new_max
        return best_min, best_max

    def mse_perchannel(self, x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor, iter=80, ch_axis=0):
        assert x_min.shape == x_max.shape
        assert ch_axis >= 0, f'{ch_axis}'
        best_score = 1e+10 * torch.ones_like(x_min)
        best_min, best_max = x_min.clone(), x_max.clone()
        reduce_dim = tuple([i for i in range(len(x.shape)) if i != ch_axis])
        for i in range(iter):
            new_min = x_min * (1.0 - (i * 0.01))
            new_max = x_max * (1.0 - (i * 0.01))
            scale, zero_point = self._calculate_qparams(new_min, new_max)
            x_q = torch.fake_quantize_per_channel_affine(
                x, scale, zero_point.long() if _version_under_1100 else zero_point, ch_axis, 
                self.quant_min, self.quant_max)
            score = self.lp_loss(x_q, x, reduce_dim)
            update_idx = (score < best_score)
            best_score[update_idx] = score[update_idx]
            best_min[update_idx] = new_min[update_idx]
            best_max[update_idx] = new_max[update_idx]
        return best_min, best_max

    def forward(self, x_orig):
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.clone().detach().to(self.min_val.dtype)
        if self.ch_axis == -1:
            min_val_cur, max_val_cur = torch.aminmax(x)
            min_val_cur, max_val_cur= self.mse(x, min_val_cur, max_val_cur, iter=95)
        else:
            x_dim = x.size()
            new_axis_list = [i for i in range(len(x_dim))]
            new_axis_list[self.ch_axis] = 0
            new_axis_list[0] = self.ch_axis
            x_channel = x.permute(new_axis_list)
            y = torch.flatten(x_channel, start_dim=1)
            min_val_cur, max_val_cur = torch.aminmax(y, 1)
            min_val_cur, max_val_cur = self.mse_perchannel(x, min_val_cur, max_val_cur, iter=80, ch_axis=self.ch_axis)

        if self.max_val.numel() <= 1 and self.max_val.isinf():
            self.min_val = min_val_cur
            self.max_val = max_val_cur
        else:
            self.min_val = self.min_val * self.ema_ratio + min_val_cur * (1.0 - self.ema_ratio)
            self.max_val = self.max_val * self.ema_ratio + max_val_cur * (1.0 - self.ema_ratio)
        return x


class LogObserver(ObserverBase):
    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None):
        super(LogObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                          ch_axis, pot_scale, factory_kwargs)

        self.bitwidth = int(math.log2(self.quant_max - self.quant_min + 1))
        self.n_levels = 2 ** (self.bitwidth-1)
        self.bias_pos = None
        self.bias_neg = None
        self.taus_pos = None
        self.taus_neg = None

    def forward(self, x):
        x_clone = x.clone()
        x_pos = x.clone()
        x_neg = x.clone()
        zero_point = torch.median(x_clone.flatten())
        scale_pos = torch.max(x) - zero_point
        scale_neg = torch.min(x) - zero_point
        mask_pos = x_pos < zero_point
        mask_neg = x_neg >= zero_point
        best_score = 1e+10
        for i in range(self.bitwidth +1):
            for j in range(self.bitwidth +1):
                taus_pos = torch.tensor(2 ** i)
                taus_neg = torch.tensor(2 ** j)
                for bias_pos in [0.0, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4,
                                 0.5]:
                    for bias_neg in [0.0, -0.0001, -0.0005, -0.001, -0.005, -0.01, -0.02, -0.03, -0.04, -0.05, -0.1,
                                     -0.2, -0.3, -0.4, -0.5]:
                        x_pos_q = self.quantize(x_pos, scale_pos, taus_pos, bias_pos, zero_point, 'pos')
                        x_neg_q = self.quantize(x_neg, scale_neg, taus_neg, bias_neg, zero_point, 'neg')
                        x_pos_q = torch.where(mask_pos, torch.zeros_like(x_pos_q), x_pos_q)
                        x_neg_q = torch.where(mask_neg, torch.zeros_like(x_neg_q), x_neg_q)
                        score = lp_loss(x_clone, x_pos_q + x_neg_q, p=2, reduction='all')
                        if torch.isnan(score):
                            raise ValueError('NaN detected')
                        if torch.isinf(score):
                            raise ValueError('Inf detected')
                        if score < best_score:
                            best_score = score
                            cur_bias_pos = bias_pos
                            cur_bias_neg = bias_neg
                            new_taus_pos = taus_pos
                            new_taus_neg = taus_neg
        print("最小误差：", best_score.item())
        print("最大值：", scale_pos.item())
        print("最小值：", scale_neg.item())
        print("正数最佳taus：", new_taus_pos.item())
        print("负数最佳taus：", new_taus_neg.item())
        print("正数最佳偏置", cur_bias_pos)
        print("负数最佳偏置", cur_bias_neg)
        print("零点：", zero_point.item())
        print()
        self.bias_pos = cur_bias_pos
        self.bias_neg = cur_bias_neg
        self.taus_pos = new_taus_pos
        self.taus_neg = new_taus_neg
        return x

    def quantize(self, x, scale,taus,bias,zero_point,type):

        eps = 1e-8

        if type=='pos':
            x1 = x + bias - zero_point
            x_int = round_ste(torch.clamp(x1 / scale,min = eps).log2() * taus)
            x_quant = torch.clamp(x_int,-self.n_levels + 1 , 0)
            x_quant = x_quant + self.n_levels - 1

            x_dequant = x_quant - self.n_levels + 1
            m = torch.floor( x_dequant / taus)
            n = (x_dequant % taus) / taus
            x_float_q = scale * (2 ** n) * (2 ** m)
            x_float_q = x_float_q - bias + zero_point
            return x_float_q

        if type=='neg':
            x1 = x + bias - zero_point
            x_int = round_ste(-1 * torch.clamp(x1 / scale,min = eps).log2() * taus)
            x_quant = torch.clamp(x_int, 1, self.n_levels )
            x_quant = x_quant - self.n_levels - 1

            x_dequant = x_quant + self.n_levels + 1
            m = torch.floor(-1 * x_dequant/ taus)
            n = (-x_dequant % taus) / taus
            x_float_q = scale * (2 ** n) * 2 ** m
            x_float_q = x_float_q - bias + zero_point
            return x_float_q

class OptLogObserver(ObserverBase):
    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None,iters = 100):
        super(OptLogObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                          ch_axis, pot_scale, factory_kwargs)

        self.bitwidth = int(math.log2(self.quant_max - self.quant_min + 1))
        self.n_levels = 2 ** (self.bitwidth-1)
        self.iters = iters
        self.bias_pos = None
        self.bias_neg = None
        self.taus_pos = None
        self.taus_neg = None
        self.zero_point = None
        self.scale_pos = None
        self.scale_neg = None

    def forward(self, x):
        x_clone = x.clone()
        x_pos = x.clone()
        x_neg = x.clone()
        zero_point = torch.median(x_clone.flatten())
        mask_pos = x_pos < zero_point
        mask_neg = x_neg >= zero_point

        best_loss = 1e+10
        if self.taus_pos is None:
            taus_pos_pool = [1,2,4]#,8,16,32,64,128
            taus_neg_pool = [1,2,4]#,8,16,32,64,128
        else:
            taus_pos_pool = [self.taus_pos.item()]
            taus_neg_pool = [self.taus_neg.item()]
        with torch.enable_grad():
            for i in taus_pos_pool:
                for j in taus_neg_pool:
                    taus_pos = torch.tensor( i,device=x.device)
                    taus_neg = torch.tensor( j,device=x.device)
                    # print("taus:", taus_pos.item(), taus_neg.item())

                    bias_pos = torch.tensor(0.0, requires_grad=True, device=x.device)
                    bias_neg = torch.tensor(0.0, requires_grad=True, device=x.device)

                    scale_pos = (torch.max(x) - zero_point).requires_grad_(True)
                    scale_neg = (torch.min(x) - zero_point).requires_grad_(True)

                    optimizer_bias = torch.optim.Adam([
                        {'params': [bias_pos, bias_neg], 'lr': 0.1},
                        {'params': [scale_pos, scale_neg], 'lr': 0.01}
                    ])
                    scheduler_bias = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_bias, T_max=self.iters, eta_min=0.)

                    for k in range(self.iters):
                        optimizer_bias.zero_grad()
                        eps = 1e-8
                        if scale_pos == 0:
                            scale_pos += eps
                        if scale_neg == 0:
                            scale_neg -= eps
                        x_pos_q = self.quantize(x_pos, scale_pos, taus_pos, bias_pos, zero_point, 'pos')
                        x_neg_q = self.quantize(x_neg, scale_neg, taus_neg, bias_neg, zero_point, 'neg')
                        x_pos_q = torch.where(mask_pos, torch.zeros_like(x_pos_q), x_pos_q)
                        x_neg_q = torch.where(mask_neg, torch.zeros_like(x_neg_q), x_neg_q)
                        x_q = x_pos_q + x_neg_q
                        loss = lp_loss(x_clone, x_q, p=2, reduction='all')
                        if torch.isnan(loss):
                            raise ValueError('NaN detected')
                        if torch.isinf(loss):
                            raise ValueError('Inf detected')

                        if torch.isnan(bias_pos):
                            raise ValueError('bias_pos is nan')
                        if torch.isnan(bias_neg):
                            raise ValueError('bias_neg is nan')
                        if torch.isinf(bias_pos):
                            raise ValueError('bias_pos is inf')
                        if torch.isinf(bias_neg):
                            raise ValueError('bias_neg is inf')
                        # print("loss:", loss.item()," best_loss", best_loss)
                        if loss.item()<best_loss:
                            best_loss = loss.item()
                            cur_bias_pos = bias_pos
                            cur_bias_neg = bias_neg
                            cur_scale_pos = scale_pos
                            cur_scale_neg = scale_neg
                            new_taus_pos = taus_pos
                            new_taus_neg = taus_neg

                        loss.backward()

                        optimizer_bias.step()
                        scheduler_bias.step()

        print("最小误差：", best_loss)
        print("最佳scale_pos：", cur_scale_pos.item())
        print("最佳scale_neg：", cur_scale_neg.item())
        print("正数最佳taus：", new_taus_pos.item())
        print("负数最佳taus：", new_taus_neg.item())
        print("正数最佳偏置", cur_bias_pos.item())
        print("负数最佳偏置", cur_bias_neg.item())
        print("零点：", zero_point.item())
        print()
        if self.bias_pos is None:
            self.bias_pos = cur_bias_pos
            self.bias_neg = cur_bias_neg
            self.taus_pos = new_taus_pos
            self.taus_neg = new_taus_neg
            self.zero_point = zero_point
            self.scale_pos = cur_scale_pos
            self.scale_neg = cur_scale_neg
        else:
            self.bias_pos = self.bias_pos * 0.75 + cur_bias_pos * 0.25
            self.bias_neg = self.bias_neg * 0.75 + cur_bias_neg * 0.25

        # xq=self.quantize(x.clone().detach(),self.scale_pos,self.taus_pos,self.bias_pos,self.zero_point,'pos')
        # generate_num_image_total(x,xq,'weight')
        return x

    def quantize(self, x, scale, taus, bias, zero_point, type):
        eps = 1e-8

        if type == 'pos':
            x = x + bias - zero_point
            x = round_ste(torch.clamp(x / scale, min=eps).log2() * taus)
            x = torch.clamp(x, -self.n_levels + 1, 0)
            x = x + self.n_levels - 1

            x = x - self.n_levels + 1
            m = torch.floor(x / taus)
            n = (x % taus) / taus
            x = scale * (2 ** n) * (2 ** m)
            x = x - bias + zero_point
            return x

        if type == 'neg':
            x = x + bias - zero_point
            x = round_ste(-1 * torch.clamp(x / scale, min=eps).log2() * taus)
            x = torch.clamp(x, 1, self.n_levels)
            x = x - self.n_levels - 1

            x = x + self.n_levels + 1
            m = torch.floor(-1 * x / taus)
            n = (-x % taus) / taus
            x = scale * (2 ** n) * 2 ** m
            x = x - bias + zero_point
            return x



class OptHLogObserver(ObserverBase):
    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None, iters=100, percdamp=0.01):
        super(OptHLogObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                             ch_axis, pot_scale, factory_kwargs)

        # 基础量化参数
        self.bitwidth = int(math.log2(self.quant_max - self.quant_min + 1))
        self.n_levels = 2 ** (self.bitwidth - 1)
        self.iters = iters  # 优化迭代次数
        self.bias_pos = None  # 正数部分偏置
        self.bias_neg = None  # 负数部分偏置
        self.taus_pos = None  # 正数部分tau参数
        self.taus_neg = None  # 负数部分tau参数
        self.zero_point = None  # 零点

        # 海森矩阵相关参数（移植自GPTQ）
        self.diag_H_act = None  # 激活值海森矩阵对角线近似（存储特征重要性）
        self.percdamp = percdamp  # 海森矩阵平滑参数（防止数值不稳定）
        self.nsamples_act = 0 # 累积样本数（用于海森矩阵计算）
        self.step = 0

    def _flatten_rt_detr_tensor(self, x):
        """根据RT-DETR张量维度特性展平为 (总样本数, 特征维度)"""
        dims = x.dim()
        if dims == 4:
            # 卷积层输入：(batch, channels, h, w) → 特征维度为channels（dim=1）
            # 展平为 (batch * h * w, channels)：每个空间位置视为独立样本
            batch, channels, h, w = x.shape
            total_samples = batch * h * w
            x_flat = x.permute(0, 2, 3, 1).reshape(total_samples, channels)  # 调整轴后展平
            feature_dim = channels
        elif dims == 3:
            # 线性层/Transformer输入：(batch, num_queries, hidden_dim) → 特征维度为hidden_dim（dim=2）
            # 展平为 (batch * num_queries, hidden_dim)
            batch, num_queries, hidden_dim = x.shape
            total_samples = batch * num_queries
            x_flat = x.reshape(total_samples, hidden_dim)
            feature_dim = hidden_dim
        elif dims == 2:
            # 线性层输入：(batch, features) → 特征维度为features（dim=1）
            x_flat = x  # 已符合 (batch, features)
            feature_dim = x.shape[1]
        else:
            raise ValueError(f"RT-DETR不支持{self.dim}维张量，需适配4D/3D/2D张量")
        return x_flat, feature_dim

    def forward(self, x):
        # 1. 适配RT-DETR：展平张量并确定特征维度
        x_flat, feature_dim = self._flatten_rt_detr_tensor(x)

        # # 2. 第一阶段：累积样本计算海森矩阵对角线（近似特征重要性）
        # batch_size = x_flat.shape[0]
        # # 初始化对角线海森矩阵
        # self.diag_H_act = torch.zeros(feature_dim, device=x.device, dtype=torch.float32)
        #
        # # 累积海森矩阵（参考GPTQ的add_batch方法）
        # x_scaled = math.sqrt(2 / batch_size) * x_flat.float()  # 归一化输入
        # self.diag_H_act += (x_scaled ** 2).sum(dim=0)  # 累积特征平方和（对角线近似）

        # 2. 累积样本计算海森矩阵对角线（特征重要性）
        if self.step < 2:
            batch_size = x_flat.shape[0]  # 展平后的样本数（总空间位置/总query数）
            # 初始化海森对角线（维度=特征维度）
            if self.diag_H_act is None:
                self.diag_H_act = torch.zeros(feature_dim, device=x.device, dtype=torch.float32)

            # 累积海森矩阵（参考GPTQ，基于输入平方和近似）
            self.diag_H_act *= self.nsamples_act / (self.nsamples_act + batch_size)
            self.nsamples_act += batch_size
            x_scaled = math.sqrt(2 / self.nsamples_act) * x_flat.float()  # 归一化输入
            self.diag_H_act += (x_scaled ** 2).sum(dim=0)  # 按特征维度累积平方和
            self.step += 1
            # 样本未收集完时返回原始输入
            return x


        # 3. 第二阶段：样本收集完成，基于海森矩阵优化量化参数
        # 处理海森矩阵（平滑+修正dead特征）
        diag_H = self.diag_H_act.clone()
        dead = diag_H == 0  # 标记无贡献的特征
        diag_H[dead] = 1.0  # 避免除零
        damp = self.percdamp * torch.mean(diag_H)  # 平滑因子
        diag_H += damp  # 增强数值稳定性（参考GPTQ的damp处理）

        # 4. 量化参数优化流程
        x_clone = x.clone()
        x_pos = x.clone()
        x_neg = x.clone()
        zero_point = torch.median(x_clone.flatten())  # 初始化零点
        scale_pos = torch.max(x) - zero_point  # 正数范围缩放
        scale_neg = torch.min(x) - zero_point  # 负数范围缩放
        mask_pos = x_pos < zero_point  # 正数掩码（仅保留>=零点的值）
        mask_neg = x_neg >= zero_point  # 负数掩码（仅保留<零点的值）
        best_loss = 1e10  # 初始化最佳损失

        # 初始化tau搜索池（首次优化或迭代优化）
        taus_pos_pool = [1, 2, 4] if self.taus_pos is None else [self.taus_pos.item()]
        taus_neg_pool = [1, 2, 4] if self.taus_neg is None else [self.taus_neg.item()]

        # 基于海森加权损失优化bias和tau
        with torch.enable_grad():
            for tau_p in taus_pos_pool:
                for tau_n in taus_neg_pool:
                    taus_pos = torch.tensor(tau_p, device=x.device)
                    taus_neg = torch.tensor(tau_n, device=x.device)

                    # 可学习参数：正负部分偏置
                    bias_pos = torch.tensor(0.0, requires_grad=True, device=x.device)
                    bias_neg = torch.tensor(0.0, requires_grad=True, device=x.device)

                    # 优化器配置
                    optimizer = torch.optim.Adam([bias_pos, bias_neg], lr=0.1)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=self.iters, eta_min=0.
                    )

                    for _ in range(self.iters):
                        optimizer.zero_grad()
                        # 量化正负部分
                        x_pos_q = self.quantize(x_pos, scale_pos, taus_pos, bias_pos, zero_point, 'pos')
                        x_neg_q = self.quantize(x_neg, scale_neg, taus_neg, bias_neg, zero_point, 'neg')
                        # 应用掩码分离正负量化结果
                        x_pos_q = torch.where(mask_pos, torch.zeros_like(x_pos_q), x_pos_q)
                        x_neg_q = torch.where(mask_neg, torch.zeros_like(x_neg_q), x_neg_q)
                        x_q = x_pos_q + x_neg_q  # 合并量化结果

                        # 海森加权损失计算（核心移植点）
                        # 重要特征的误差权重更高，参考GPTQ的Hinv误差传播思想
                        error = x_clone - x_q
                        error_flat, _ = self._flatten_rt_detr_tensor(error)  # 复用展平逻辑
                        weighted_error = (error_flat ** 2) * diag_H.view(1, -1)  # 海森对角线加权
                        loss = torch.sum(weighted_error) / x_flat.shape[0]  # 平均加权损失

                        # 早停与数值稳定性检查
                        if torch.isnan(loss) or torch.isinf(loss):
                            raise ValueError("量化损失出现NaN/Inf，检查参数范围")
                        if loss.item() < best_loss:
                            best_loss = loss.item()
                            # 保存最佳参数（detach避免计算图残留）
                            cur_bias_pos = bias_pos.detach()
                            cur_bias_neg = bias_neg.detach()
                            best_tau_pos = taus_pos
                            best_tau_neg = taus_neg

                        # 反向传播更新偏置
                        loss.backward()
                        optimizer.step()
                        scheduler.step()

        print("最小误差：", best_loss)
        print("最大值：", scale_pos.item())
        print("最小值：", scale_neg.item())
        print("正数最佳taus：", best_tau_pos.item())
        print("负数最佳taus：", best_tau_neg.item())
        print("正数最佳偏置", cur_bias_pos.item())
        print("负数最佳偏置", cur_bias_neg.item())
        print("零点：", zero_point.item())
        print()

        if self.bias_pos is None:
            self.bias_pos = cur_bias_pos
            self.bias_neg = cur_bias_neg
            self.taus_pos = best_tau_pos
            self.taus_neg = best_tau_neg
            self.zero_point = zero_point
        else:
            # 滑动平均更新参数（增强稳定性）
            self.bias_pos = self.bias_pos * 0.75 + cur_bias_pos * 0.25
            self.bias_neg = self.bias_neg * 0.75 + cur_bias_neg * 0.25
            self.zero_point = self.zero_point * 0.75 + cur_bias_neg * 0.25
        return x

    def quantize(self, x, scale, taus, bias, zero_point, type):

        eps = 1e-8

        if type == 'pos':
            x = x + bias - zero_point
            if scale == 0:
                scale += eps
            x = round_ste(torch.clamp(x / scale, min=eps).log2() * taus)
            x = torch.clamp(x, -self.n_levels + 1, 0)
            x = x + self.n_levels - 1

            x = x - self.n_levels + 1
            m = torch.floor(x / taus)
            n = (x % taus) / taus
            x = scale * (2 ** n) * (2 ** m)
            x = x - bias + zero_point
            return x

        if type == 'neg':
            x = x + bias - zero_point
            if scale == 0:
                scale -= eps
            x = round_ste(-1 * torch.clamp(x / scale, min=eps).log2() * taus)
            x = torch.clamp(x, 1, self.n_levels)
            x = x - self.n_levels - 1

            x = x + self.n_levels + 1
            m = torch.floor(-1 * x / taus)
            n = (-x % taus) / taus
            x = scale * (2 ** n) * 2 ** m
            x = x - bias + zero_point
            return x


class OptHLogWeightObserver(ObserverBase):
    def __init__(self, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                 reduce_range=False, quant_min=None, quant_max=None, ch_axis=-1, pot_scale=False,
                 factory_kwargs=None, iters=100, percdamp=0.01):
        super(OptHLogWeightObserver, self).__init__(dtype, qscheme, reduce_range, quant_min, quant_max,
                                                    ch_axis, pot_scale, factory_kwargs)

        # 基础量化参数
        self.bitwidth = int(math.log2(self.quant_max - self.quant_min + 1))
        self.n_levels = 2 ** (self.bitwidth - 1)
        self.iters = iters  # 优化迭代次数
        self.bias_pos = None  # 正数部分偏置
        self.bias_neg = None  # 负数部分偏置
        self.taus_pos = None  # 正数部分tau参数
        self.taus_neg = None  # 负数部分tau参数
        self.zero_point = None  # 零点

        # 海森矩阵相关参数（用于权重量化）
        self.H_matrix = None  # 完整的海森矩阵近似 (X^T X)
        self.percdamp = percdamp  # 海森矩阵平滑参数
        self.nsamples = 0  # 累积样本数
        self.initialized = False

    def _flatten_rt_detr_tensor(self, x):
        """根据RT-DETR张量维度特性展平为 (总样本数, 特征维度)"""
        dims = x.dim()
        if dims == 4:
            # 卷积层权重: (out_c, in_c, kH, kW) → 展平为 (out_c * kH * kW, in_c)
            out_c, in_c, kH, kW = x.shape
            total_samples = out_c * kH * kW
            x_flat = x.reshape(total_samples, in_c)
            feature_dim = in_c
        elif dims == 2:
            # 线性层权重: (out_features, in_features)
            x_flat = x  # 形状已经是 (out_features, in_features)
            feature_dim = x.shape[1]
        else:
            raise ValueError(f"RT-DETR权重不支持{dims}维张量，需适配4D/2D张量")
        return x_flat, feature_dim

    def forward(self, x_weights, x_input=None):
        """
        参数:
        x_weights: 要量化的权重张量
        x_input: 该层的输入激活（用于构建Hessian矩阵）
        """
        # 1. 如果是第一次调用，初始化海森矩阵
        if not self.initialized:
            if x_input is None:
                raise ValueError("权重量化需要提供输入激活x_input来构建Hessian矩阵")

            # 展平输入激活
            x_flat, feature_dim = self._flatten_rt_detr_tensor(x_input)
            self.H_matrix = torch.zeros(feature_dim, feature_dim,
                                        device=x_weights.device, dtype=torch.float32)
            self.initialized = True

        # 2. 累积海森矩阵 (X^T X)
        if x_input is not None:
            x_flat, _ = self._flatten_rt_detr_tensor(x_input)
            batch_size = x_flat.shape[0]

            # 归一化输入
            x_scaled = math.sqrt(2 / batch_size) * x_flat.float()

            # 累积到海森矩阵
            self.H_matrix += x_scaled.t() @ x_scaled
            self.nsamples += batch_size

        # 3. 如果海森矩阵还没有积累足够样本，直接返回
        if self.nsamples < 100:  # 设置一个最小样本阈值
            return x_weights

        # 4. 处理海森矩阵（平滑+修正dead特征）
        H = self.H_matrix / self.nsamples  # 平均化
        diag_H = torch.diag(H)  # 获取对角线元素
        dead = diag_H == 0  # 标记无贡献的特征
        diag_H[dead] = 1.0  # 避免除零
        damp = self.percdamp * torch.mean(diag_H)  # 平滑因子
        H += damp * torch.eye(H.size(0), device=H.device)  # 增强数值稳定性

        # 5. 量化参数优化流程
        x_clone = x_weights.clone()
        x_pos = x_weights.clone()
        x_neg = x_weights.clone()
        zero_point = torch.median(x_clone.flatten())  # 初始化零点
        scale_pos = torch.max(x_weights) - zero_point  # 正数范围缩放
        scale_neg = zero_point - torch.min(x_weights)  # 负数范围缩放
        mask_pos = x_pos >= zero_point  # 正数掩码
        mask_neg = x_neg < zero_point  # 负数掩码
        best_loss = 1e10  # 初始化最佳损失

        # 初始化tau搜索池
        taus_pos_pool = [1, 2, 4] if self.taus_pos is None else [self.taus_pos.item()]
        taus_neg_pool = [1, 2, 4] if self.taus_neg is None else [self.taus_neg.item()]

        # 展平权重以便计算损失
        weights_flat, _ = self._flatten_rt_detr_tensor(x_weights)
        n_weights = weights_flat.numel()

        # 基于海森加权损失优化bias和tau
        with torch.enable_grad():
            for tau_p in taus_pos_pool:
                for tau_n in taus_neg_pool:
                    taus_pos = torch.tensor(tau_p, device=x_weights.device)
                    taus_neg = torch.tensor(tau_n, device=x_weights.device)

                    # 可学习参数：正负部分偏置
                    bias_pos = torch.tensor(0.0, requires_grad=True, device=x_weights.device)
                    bias_neg = torch.tensor(0.0, requires_grad=True, device=x_weights.device)

                    # 优化器配置
                    optimizer = torch.optim.Adam([bias_pos, bias_neg], lr=0.1)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=self.iters, eta_min=0.001
                    )

                    for iter in range(self.iters):
                        optimizer.zero_grad()

                        # 量化正负部分
                        x_pos_q = self.quantize(x_pos, scale_pos, taus_pos, bias_pos, zero_point, 'pos')
                        x_neg_q = self.quantize(x_neg, scale_neg, taus_neg, bias_neg, zero_point, 'neg')

                        # 应用掩码分离正负量化结果
                        x_pos_q = torch.where(mask_pos, x_pos_q, torch.zeros_like(x_pos_q))
                        x_neg_q = torch.where(mask_neg, x_neg_q, torch.zeros_like(x_neg_q))
                        x_q = x_pos_q + x_neg_q  # 合并量化结果

                        # 计算量化误差（权重 - 量化权重）
                        error = x_clone - x_q

                        # 展平误差
                        error_flat, _ = self._flatten_rt_detr_tensor(error)

                        # 计算海森加权的损失函数: error^T @ H @ error
                        # 使用完整的海森矩阵H
                        loss = error_flat @ H @ error_flat.t()
                        loss = loss / n_weights  # 归一化

                        if torch.isnan(loss) or torch.isinf(loss):
                            raise

                        if loss.item() < best_loss:
                            best_loss = loss.item()
                            cur_bias_pos = bias_pos.detach().clone()
                            cur_bias_neg = bias_neg.detach().clone()
                            best_tau_pos = taus_pos.clone()
                            best_tau_neg = taus_neg.clone()

                        # 反向传播更新偏置
                        loss.backward()
                        optimizer.step()
                        scheduler.step()

        print(f"最小误差：{best_loss}")
        print(f"最大值：{scale_pos.item()}")
        print(f"最小值：{scale_neg.item()}")
        print(f"正数最佳taus：{best_tau_pos.item()}")
        print(f"负数最佳taus：{best_tau_neg.item()}")
        print(f"正数最佳偏置：{cur_bias_pos.item()}")
        print(f"负数最佳偏置：{cur_bias_neg.item()}")
        print(f"零点：{zero_point.item()}")
        print()

        # 保存最佳参数
        if self.bias_pos is None:
            self.bias_pos = cur_bias_pos
            self.bias_neg = cur_bias_neg
            self.taus_pos = best_tau_pos
            self.taus_neg = best_tau_neg
            self.zero_point = zero_point

        return x_weights

    def quantize(self, x, scale, taus, bias, zero_point, type):

        eps = 1e-8

        if type == 'pos':
            x = x + bias - zero_point
            if scale == 0:
                scale += eps
            x = round_ste(torch.clamp(x / scale, min=eps).log2() * taus)
            x = torch.clamp(x, -self.n_levels + 1, 0)
            x = x + self.n_levels - 1

            x = x - self.n_levels + 1
            m = torch.floor(x / taus)
            n = (x % taus) / taus
            x = scale * (2 ** n) * (2 ** m)
            x = x - bias + zero_point
            return x

        if type == 'neg':
            x = x + bias - zero_point
            if scale == 0:
                scale -= eps
            x = round_ste(-1 * torch.clamp(x / scale, min=eps).log2() * taus)
            x = torch.clamp(x, 1, self.n_levels)
            x = x - self.n_levels - 1

            x = x + self.n_levels + 1
            m = torch.floor(-1 * x / taus)
            n = (-x % taus) / taus
            x = scale * (2 ** n) * 2 ** m
            x = x - bias + zero_point
            return x


def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x

def lp_loss(pred, tgt, p=2.0, reduction='none'):
    """
    loss function measured in L_p Norm
    """
    if reduction == 'none':
        return (pred-tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred-tgt).abs().pow(p).mean()


