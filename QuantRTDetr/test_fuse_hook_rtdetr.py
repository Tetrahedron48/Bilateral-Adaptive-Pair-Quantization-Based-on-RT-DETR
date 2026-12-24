# hook
import argparse
import os
import copy
import yaml

from QuantRTDetr.utils.Loss_Analysis import loss_analyse_snr
from rtdetr.model_solver import config_model,config_solver
from QuantRTDetr.mqbench.quant_model import *
from QuantRTDetr.mqbench.utils.state import *
from utils.fuse import fuse_model
from utils.hook import put_hook,save_inp_oup_data


qconfig = {
    'w_observer': 'MinMaxObserver',  # custom weight observer
    'a_observer': 'MinMaxObserver',  # custom activation observer
    'w_fakequantize': 'NNIEFakeQuantize',  # custom weight fake quantize function
    'a_fakequantize': 'NNIEFakeQuantize',  # custom activation fake quantize function
    'w_qscheme': {
        'bit': 6,  # custom bitwidth for weight,
        'symmetry': True,  # custom whether quant is symmetric for weight,
        'per_channel': False,  # custom whether quant is per-channel or per-tensor for weight,
        'pot_scale': False,  # custom whether scale is power of two for weight.
    },
    'a_qscheme': {
        'bit': 6,  # custom bitwidth for activation,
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
    # 导入已有权重配置fp类型的model
    print("import pre_trained weight from resume...")
    if cfg['resume']:  # 是否导入已有模型权重
        path = cfg['resume']
        print(f'resume from {path}')
        solver.resume(path)
    fp_model = solver.ema.module if solver.ema else solver.model
    fuse_model(fp_model)#对原模型进行融合

    # 处理原模型的输入输出
    # 获取待替换的模块名
    fp_modules = get_to_be_replaced_modules(fp_model)
    put_hook(fp_modules, True, True)
    solver.setup(fp_model)
    # 进行验证计算
    enable_quantization(fp_model)
    solver.calib()
    # 获取hook中的输入输出
    fp_inps, fp_oups = save_inp_oup_data(fp_modules)
    torch.save(fp_model, 'utils/analyse/fpmodel.pth')
    torch.save(fp_inps, 'utils/analyse/fpmodel_inputs.pth')
    torch.save(fp_oups, 'utils/analyse/fpmodel_outputs.pth')
    # 处理量化后模型的输入输出
    # 根据量化config进行网络量化算子更替
    q_model = copy.deepcopy(fp_model)
    wrapped_modules = quant_model(q_model, qconfig)
    solver.setup(q_model)
    enable_calibration(q_model)
    solver.calib()
    # 进行验证计算
    put_hook(wrapped_modules[0], True, True)
    solver.setup(q_model)
    enable_quantization(q_model)
    solver.calib()
    q_inps,q_oups = save_inp_oup_data(wrapped_modules[0])
    torch.save(q_inps, 'utils/analyse/qmodel_AdaRound_inputs.pth')
    torch.save(q_oups, 'utils/analyse/qmodel_AdaRound_outputs.pth')


    # fp_model = torch.load('utils/analyse/fpmodel.pth',weights_only=False)
    # fp_modules = get_to_be_replaced_modules(fp_model)
    # fp_inps = torch.load('utils/analyse/fpmodel_inputs.pth')
    # fp_oups = torch.load('utils/analyse/fpmodel_outputs.pth')
    # q_inps = torch.load('utils/analyse/qmodel_AdaRound_inputs.pth')
    # q_oups = torch.load('utils/analyse/qmodel_AdaRound_outputs.pth')
    #
    # # 对比原模型和量化后模型的输入输出
    # loss_analyse_snr(fp_modules, fp_inps, q_inps)
    # # loss_analyse(fp_modules, fp_oups, q_oups)
    # # 进行测试
    # enable_quantization(q_model)
    # #solver.val()

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='rtdetr/config.yml')
    parser.add_argument('--resume', '-r', type=str, default='pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth')
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--test-only', action='store_true', default=True, )
    parser.add_argument('--amp', action='store_true', default=False, )
    parser.add_argument('--seed', type=int, help='seed', default = 3)
    args = parser.parse_args()
    main(args)



