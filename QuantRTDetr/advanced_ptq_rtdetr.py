import argparse
import os
import copy
import time

import numpy as np

import yaml

from QuantRTDetr.mqbench.test_mqbench_rtdetr import output_onnx
from QuantRTDetr.plot import generate_exempt_cmp
from QuantRTDetr.rtdetr.misc import dist
from rtdetr.model_solver import config_model,config_solver
from QuantRTDetr.mqbench.quant_model import *
from QuantRTDetr.mqbench.utils.state import *
from QuantRTDetr.mqbench.recon_model import recon_model
from utils.fuse import fuse_model

qconfig = {
    # 'w_observer': 'MinMaxObserver',  # custom weight observer
    # 'a_observer': 'MinMaxObserver',  # custom activation observer
    'w_observer': 'EMAMSEObserver',
    'a_observer': 'EMAMSEObserver',  # custom activation observer
    # 'w_fakequantize': 'NNIEFakeQuantize',  # custom weight fake quantize function
    # 'a_fakequantize': 'NNIEFakeQuantize',  # custom activation fake quantize function
    # 'w_fakequantize': 'AdaRoundFakeQuantize',  # custom weight fake quantize function
    # 'a_fakequantize': 'AdaRoundFakeQuantpipize',  # custom activation fake quantize function
    'w_fakequantize': 'FixedFakeQuantize',  # custom weight fake quantize function
    'a_fakequantize': 'FixedFakeQuantize',  # custom activation fake quantize function
    # 'w_fakequantize': 'LearnableFakeQuantize',  # custom weight fake quantize function
    # 'a_fakequantize': 'LearnableFakeQuantize',  # custom activation fake quantize function
    # 'w_fakequantize':'DoReFaFakeQuantize', # custom weight fake quantize function
    # 'a_fakequantize':'DoReFaFakeQuantize', # custom activation fake quantize function
    # 'w_fakequantize':'PACTFakeQuantize', # custom weight fake quantize function
    # 'a_fakequantize':'PACTFakeQuantize', # custom activation fake quantize function
    'w_qscheme': {
        'bit': 4,  # custom bitwidth for weight,
        'symmetry': True,  # custom whether quant is symmetric for weight,
        'per_channel': False,  # custom whether quant is per-channel or per-tensor for weight,
        'pot_scale': False,  # custom whether scale is power of two for weight.
    },
    'a_qscheme': {
        'bit': 4,  # custom bitwidth for activation,
        'symmetry': True,  # custom whether quant is symmetric for activation,
        'per_channel': False,  # custom whether quant is per-channel or per-tensor for activation,
        'pot_scale': False,  # custom whether scale is power of two for activation.
    }
}

def main(args):
    print("config rtdetr model based on config...")
    _, ext = os.path.splitext(args.config)
    assert ext in ['.yml', '.yaml'], "only support yaml files for now"
    with open(args.config, 'r', encoding='utf-8') as file:
        cfg = yaml.safe_load(file)
        if cfg is None:
            return {}
    cfg['tuning'] = args.tuning
    cfg['resume'] = args.resume
    model = config_model(cfg)
    solver = config_solver(cfg, model)

    print("import pre_trained weight from resume...")
    if cfg['resume']:  # 是否导入已有模型权重
        path = cfg['resume']
        print(f'resume from {path}')
        solver.resume(path)

    # 根据量化config进行网络量化算子更替
    fp_model = solver.ema.module if solver.ema else solver.model
    fuse_model(fp_model)# 进行算子融合 研究内容===
    q_model = copy.deepcopy(fp_model)

    # 完成网络的封装，从configs里的get_module，根据不同的算子类型，替换不同的算子
    wrapped_modules,index_list = quant_model(q_model, qconfig)

    # 进行网络校准
    solver.setup(q_model)
    enable_calibration(q_model)
    solver.calib()



    # 进行网络的重构，层优化
    enable_quantization(q_model)
    # 是否重构
    if args.reconstruction:
        calib_dataloader = dist.warp_loader(solver.calib_dataloader, \
                                            shuffle=solver.calib_dataloader.shuffle)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for data, target in calib_dataloader:
            calib_data = data.to(device)

            # 递归迁移target中的所有张量
            def to_device(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.to(device)
                elif isinstance(obj, dict):
                    return {k: to_device(v) for k, v in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [to_device(x) for x in obj]
                else:
                    return obj  # 非张量数据保持不变

            target = to_device(target)  # 完整迁移target
        iters = 2000
        print("Stage One, Q-Act, FP-W")
        set_quant_state(q_model, act_quant=True, weight_quant=False)
        kwargs = dict(cali_data=calib_data,target=target, asym=True, warmup=0.2,
                      act_quant=True, weight_quant=False,
                      opt_mode='mse', batch_size=2, iters=iters,
                      weight=0.01, b_range=[20, 2], prob=1.0,
                      round_mode='learned_hard_sigmoid')
        error=recon_model(solver, q_model, fp_model, **kwargs)  # 重构模型
        high_error = [data for data in error if error.index(data) in index_list]
        low_error = [data for data in error if error.index(data) not in index_list]
        print("low_error_mean:", np.mean(low_error))
        print("high_error_mean:", np.mean(high_error))

        print("Stage Two, Q-Act, Q-W")
        set_quant_state(q_model, act_quant=True, weight_quant=True)
        kwargs = dict(cali_data=calib_data,target=target, asym=True, warmup=0.2,
                      act_quant=True, weight_quant=True,
                      opt_mode='mse', batch_size=2, iters=iters,
                      weight=0.01, b_range=[20, 2], prob=1.0,
                      round_mode='learned_hard_sigmoid')
        error=recon_model(solver, q_model, fp_model, **kwargs)
        high_error = [data for data in error if error.index(data) in index_list]
        low_error = [data for data in error if error.index(data) not in index_list]
        print("low_error_mean:", np.mean(low_error))
        print("high_error_mean:", np.mean(high_error))

    # generate_exempt_cmp(wrapped_modules,error,index_list)


    #adaround迭代次数过多，保存网络参数
    #torch.save(model.state_dict(), 'output/Adaround/model_adaround20000_weight.pth')


    # 进行测试
    enable_quantization(q_model)
    solver.val()

    # output_onnx(solver.model, "Qmodel.onnx")


if __name__=='__main__':
    start=time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='rtdetr/config.yml')
    parser.add_argument('--resume', '-r', type=str, default='pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth')
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--reconstruction', '-rec', type=str, default= True)
    parser.add_argument('--test-only', action='store_true', default=True, )
    parser.add_argument('--amp', action='store_true', default=False, )
    parser.add_argument('--seed', type=int, help='seed', default = 3)
    args = parser.parse_args()
    main(args)
    total_time=(time.time()-start)
    hour= int(total_time // 3600)
    minute = int((total_time % 3600) // 60)
    second = int(total_time % 60)
    print("总用时：{}时 {}分 {}秒".format(hour,minute,second))


