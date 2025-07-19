from cmath import inf

import torch.nn as nn

from QuantRTDetr.utils.analyse.measure import snr_fuction, mse_fuction


def calculate_list_error(list1, list2,conv_indices,linear_indices, type):
    # 确保两个列表长度相同
    if len(list1) != len(list2):
        raise ValueError("两个列表的长度必须相同")
    if type == 'mse':
        func = mse_fuction
    if type == 'snr':
        func = snr_fuction
    # 计算误差
    count = 0
    sum_total = 0
    sum_conv = 0
    sum_linear = 0
    length_total=0
    length_conv = 0
    length_linear = 0
    for x, y in zip(list1, list2):
        count += 1
        if x == None or y == None:
            print('第{}层有None值，跳过...'.format(count))
            continue
        sum = func(x[0],y[0],'sum').sum()
        if (str)(sum) == 'tensor(nan)':
            print(f'第{count}层结果为nan，跳过...')
            continue
        if sum== inf:
            print(f'第{count}层结果为inf，跳过...')
            continue
        length=len(x[0].flatten())
        sum_total+=sum
        length_total+=length
        if count-1 in conv_indices:
            sum_conv+=sum
            length_conv+=length
        if count-1 in linear_indices:
            sum_linear+=sum
            length_linear+=length

    total_error= sum_total/length_total if length_total!=0 else 0
    conv_error = sum_conv/length_conv if length_conv!=0 else 0
    linear_error = sum_linear/length_linear if length_linear!=0 else 0

    return total_error,conv_error,linear_error

def calculate_layer_error(modules,list1, list2,layer_type,error_type):
    # 确保两个列表长度相同
    if len(list1) != len(list2):
        raise ValueError("两个列表的长度必须相同")

    conv_indices, linear_indices= split_list(modules,list1)


    if layer_type == 'conv':
        print('正在计算卷积层的{}误差...'.format(error_type))
        indices=conv_indices
    if layer_type == 'linear':
        print('正在计算全连接层的{}误差...'.format(error_type))
        indices=linear_indices
    fps,qs=layer_get(indices,list1,list2)

    if error_type == 'mse':
        func=mse_fuction
    if error_type == 'snr':
        func=snr_fuction

    error = []
    modulenames = []
    count=0
    for x, y in zip(fps, qs):
        result = func(x[0], y[0],'mean')
        if (str)(result) == 'tensor(nan)' or result==inf:
            continue
        error.append(result)
        modulenames.append(modules[count].name)
        count+=1
    return error,modulenames


# def nonone_list(modules,fp_list): #因为有算子的hook是None，为了处理这种情况，多传了一个参数
#     indices = []
#     # 确保 fp_list 中的元素数量与 modules 中的元素数量相匹配
#     if len(fp_list) != len(modules):
#         raise ValueError("Length of fp_list must match length of modules")
#         # 遍历 modules 和 fp_list
#     for i, (module, fp) in enumerate(zip(modules, fp_list)):
#         if fp is not None:
#             indices.append(i)  # 添加当前索引到 conv_indices
#     return indices


def split_list(modules,fp_list): #因为有算子的hook是None，为了处理这种情况，多传了一个参数
    # 初始化存储索引的列表
    conv_indices = []
    linear_indices = []
    modules_name =[]
    # 确保 fp_list 中的元素数量与 modules 中的元素数量相匹配
    if len(fp_list) != len(modules):
        raise ValueError("Length of fp_list must match length of modules")
        # 遍历 modules 和 fp_list
    for i, (module, fp) in enumerate(zip(modules, fp_list)):
        if isinstance(module.module, nn.Conv2d):
            conv_indices.append(i)  # 添加当前索引到 conv_indices

        elif isinstance(module.module, nn.Linear) and fp is not None:
            linear_indices.append(i)  # 添加当前索引到 linear_indices（如果 fp 不是 None）

    return conv_indices, linear_indices

def total_loss_analyse(fp_modules,fp_list,q_list,type):
    conv_indices,linear_indices=split_list(fp_modules,fp_list)
    total_loss,conv_loss,linear_loss = calculate_list_error(fp_list,q_list,conv_indices,linear_indices,type)
    print(f'total {type}={total_loss}')
    print(f'conv {type}={conv_loss}')
    print(f'linear {type}={linear_loss}')
    return total_loss,conv_loss,linear_loss

def layer_get(index,fp_list,q_list):
    fps = [fp_list[i] for i in index]#取出属于某个算子的list
    qs = [q_list[i] for i in index]  # 取出属于某个算子的list
    return fps,qs

# def calculate_average(list):
#     sum = 0
#     for x in list:
#         for num in x:
#             sum+=x
#     return sum/len(list)

def loss_analyse_snr(fp_modules, fp_inps, q_inps):
    total_loss_analyse(fp_modules,fp_inps,q_inps,'snr')

