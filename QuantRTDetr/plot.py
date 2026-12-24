import time

import matplotlib
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm


# matplotlib.use("Agg")
# plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_error_image(conv_modulename_inps_mse,conv_error_inps_mse,
                                 conv_modulename_oups_mse,conv_error_oups_mse,
                                 linear_modulename_inps_mse,linear_error_inps_mse,
                                 linear_modulename_oups_mse,linear_error_oups_mse,
                                 conv_modulename_inps_snr,conv_error_inps_snr,
                                 conv_modulename_oups_snr,conv_error_oups_snr,
                                 linear_modulename_inps_snr,linear_error_inps_snr,
                                 linear_modulename_oups_snr,linear_error_oups_snr):
    plt.figure()
    plt.subplot(1,4,1)
    plt.plot(conv_modulename_inps_mse,conv_error_inps_mse,label='input')
    plt.plot(conv_modulename_oups_mse,conv_error_oups_mse,label='output')
    plt.title('conv_mse')
    plt.xticks(rotation=90)
    plt.legend()

    plt.subplot(1,4,2)
    plt.plot(linear_modulename_inps_mse,linear_error_inps_mse, label='input')
    plt.plot(linear_modulename_oups_mse,linear_error_oups_mse, label='output')
    plt.title('linear_mse')
    plt.xticks(rotation=90)
    plt.legend()

    plt.subplot(1,4,3)
    plt.plot(conv_modulename_inps_snr,conv_error_inps_snr, label='input')
    plt.plot(conv_modulename_oups_snr,conv_error_oups_snr, label='output')
    plt.title('conv_snr')
    plt.xticks(rotation=90)
    plt.legend()

    plt.subplot(1,4,4)
    plt.plot(linear_modulename_inps_snr,linear_error_inps_snr, label='input')
    plt.plot(linear_modulename_oups_snr,linear_error_oups_snr, label='output')
    plt.title('linear_snr')
    plt.xticks(rotation=90)
    plt.legend()

    plt.show()


def generate_num_image_total(fp,q,type='total'):
    fp = fp.flatten().detach().cpu().numpy()
    q = q.flatten().detach().cpu().numpy()
    plt.hist(fp, label='fp', bins=100)  # bins调整图像精度
    plt.hist(q, label='q', bins=100, alpha=0.8)
    plt.title(type)
    plt.legend()
    plt.show()

def generate_num_image_cmp(fp_c,q_c,fp_l,q_l):
    print('正在进行数据处理...')
    time_start = time.time()
    fp_conv_l=[]
    q_conv_l=[]
    fp_linear_l=[]
    q_linear_l=[]
    for t in tqdm(fp_c):
        if t is None:
            continue
        ten=t[0].flatten()
        fp_conv_l.append(ten)
    fp_conv=torch.cat(fp_conv_l,0)
    for t in tqdm(q_c):
        if t is None:
            continue
        ten=t[0].flatten()
        q_conv_l.append(ten)
    q_conv=torch.cat(q_conv_l,0)
    for t in tqdm(fp_l):
        if t is None:
            continue
        ten=t[0].flatten()
        fp_linear_l.append(ten)
    fp_linear=torch.cat(fp_linear_l,0)
    for t in tqdm(q_l):
        if t is None:
            continue
        ten=t[0].flatten()
        q_linear_l.append(ten)
    q_linear=torch.cat(q_linear_l,0)
    time_end = time.time()
    print('数据处理完成，用时{}s'.format(time_end-time_start))
    print('正在绘制图像...')
    time_start = time.time()
    plt.figure()
    plt.subplot(1,2,1)
    plt.hist(fp_conv,label='fp',bins=1000)      #bins调整图像精度
    plt.hist(q_conv,label='q',bins=1000,alpha=0.8)
    plt.title('conv')
    plt.legend()

    plt.subplot(1,2,2)
    plt.hist(fp_linear,label='fp',bins=1000)      #bins调整图像精度
    plt.hist(q_linear,label='q',bins=1000,alpha=0.8)
    plt.title('linear')
    plt.legend()
    time_end = time.time()
    print('图像绘制完成，用时{}s'.format(time_end-time_start))
    plt.show()

def generate_num_image_total_layer(iters,fp_,q_,layer_i,type,after_recon=False):
    fp=fp_.flatten().detach().cpu().numpy()
    q=q_.flatten().detach().cpu().numpy()
    plt.hist(fp,label='fp_act',bins=1000)      #bins调整图像精度
    plt.hist(q,label='q_act',bins=1000,alpha=0.8)
    plt.title('{}recon_act,{}{},after_recon:{}'.format(iters,type,layer_i,after_recon))
    plt.legend()
    if after_recon:
        plt.savefig('../激活权重分布图/{}recon_act,{}{},after_recon.png'.format(iters,type,layer_i))
    else:
        plt.savefig('../激活权重分布图/{}recon_act,{}{},before_recon.png'.format(iters,type,layer_i))
    plt.show()

def generate_exempt_cmp(modules,error,target):
    name=[module.name for module in modules]
    color=["blue"]*len(name)
    for i in target:
        color[i]="red"
    plt.scatter(name,error,color=color)
    plt.title('exempt_cmp')
    plt.xticks(rotation=90)
    plt.legend()
    plt.show()

def generate_weight_image(iters,layer, layer_i, type,after_recon=False):
    """
    Generate a histogram of weights for a specific layer.

    :param layer: The layer whose weights are to be plotted.
    :param layer_i: The index of the layer.
    :param type: Type of the layer (e.g., 'conv', 'linear').
    :param after_recon: Whether the weights are after reconstruction.
    """
    weight = layer.weight.flatten().detach().cpu().numpy()
    plt.hist(weight, bins=1000, label='weights')
    plt.title('{}recon_weight,{}{},after_recon:{}'.format(iters,type, layer_i,  after_recon))
    plt.legend()
    if after_recon:
        plt.savefig('../激活权重分布图/{}recon_weight,{}{},after_recon.png'.format(iters, type, layer_i))
    else:
        plt.savefig('../激活权重分布图/{}recon_weight,{}{},before_recon.png'.format(iters, type, layer_i))
    plt.show()

def generate_weight_image_calib(x: torch.Tensor):
    fig, ax = plt.subplots()
    weight = x.flatten().detach().cpu().numpy()
    ax.hist(weight, bins=100, label='weights')

    # 固定X轴、Y轴的范围
    ax.set_ylim(ymin=0, ymax=3000)
    ax.set_xlim(xmin=-10, xmax=10)

    plt.legend()
    plt.show()
    # plt.savefig('../演示图片/{}.png'.format(time.strftime("%Y-%m-%d %H-%M-%S-", time.localtime())))  # Replace colons with hyphens
    # time.sleep(1)  # 等待1秒钟以确保文件保存完成
    plt.close(fig)  # 关闭图像以释放内存


def generate_activation_image(x: torch.Tensor):
    act = x.flatten().detach().cpu().numpy()
    plt.hist(act, bins=1000, label='activation')
    plt.title('calibration_activation')
    plt.legend()
    # plt.savefig('../平均后激活值分布图/{}.png'.format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())))#将现在时间作为文件名
    plt.show()