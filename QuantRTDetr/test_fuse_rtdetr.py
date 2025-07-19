# 测试推理速度
import argparse
import os
import copy
import yaml
from rtdetr.model_solver import config_model,config_solver
from mqbench.quant_model import *
from mqbench.utils.state import *
from utils.fuse import fuse_model
from utils.Sensitivity_Analysis import sensitivity_analysis


qconfig = {
    'w_observer': 'MinMaxObserver',  # custom weight observer
    'a_observer': 'EMAMSEObserver',  # custom activation observer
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

def print_size_of_model(model):
    torch.save(model.state_dict(), "temp.p")
    print('Size (MB):', os.path.getsize("temp.p") / 1e6)
    os.remove('temp.p')

def output_onnx(model,filename):
    model.eval()
    dummy_input = torch.randn(1, 3, 640, 640)
    dummy_input = dummy_input.cuda()
    #torch.onnx.export(model, dummy_input, "rtdetr.onnx", verbose=True)
    # 导出模型为ONNX格式
    model = model.cuda()
    torch.onnx.export(model, dummy_input, filename,
                      export_params=True,  # 导出模型参数
                      opset_version=16,  # ONNX版本，根据需要选择
                      do_constant_folding=True,  # 是否执行常量折叠优化
                      input_names=['input'],  # 输入数据的名字，可以自定义
                      output_names=['output'],  # 输出数据的名字，可以自定义
                      dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}  # 动态轴设置，如果输入和输出批次大小可变
                      )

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
    print_size_of_model(fp_model)
    output_onnx(fp_model, "FPmodel.onnx")

    q_model = copy.deepcopy(fp_model)
    fuse_model(q_model)
    print_size_of_model(q_model)
    output_onnx(q_model, "fuse_model.onnx")
    # 完成网络的封装，从configs里的get_module，根据不同的算子类型，替换不同的算子
    wrapped_modules = quant_model(q_model, qconfig)

    # 进行网络校准
    solver.setup(q_model)
    enable_calibration(q_model)
    solver.calib()

    # 对量化层进行敏感度分析
    sensitivity_analysis(wrapped_modules,solver)
    # 进行测试
    enable_quantization(q_model)
    # solver.val()
    output_onnx(solver.model,"Qmodel.onnx")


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



