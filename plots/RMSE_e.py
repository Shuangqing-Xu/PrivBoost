import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import brewer2mpl


plt.figure()    # 创建画布

plt.xlabel('xxxxxxxxxxx',fontdict={'family' : 'Times New Roman', 'size'   : 22})
plt.ylabel('yyyyyyyyyyy',fontdict={'family' : 'Times New Roman', 'size'   : 22})
plt.yticks(fontproperties = 'Times New Roman', size = 22)
plt.xticks(fontproperties = 'Times New Roman', size = 22)
plt.rc('legend', fontsize=22)
plt.xlim(xmin=1, xmax=11)
plt.ylim(ymin=2, ymax=16)

plt.rcParams['figure.figsize'] = (8.0, 4.0) # 设置figure_size尺寸
#figsize(12.5, 4) # 设置 figsize
plt.rcParams['savefig.dpi'] = 300 #保存图片分辨率
plt.rcParams['figure.dpi'] = 300 #分辨率
# 默认的像素：[6.0,4.0]，分辨率为100，图片尺寸为 600&400
# 指定dpi=200，图片尺寸为 1200*800
# 指定dpi=300，图片尺寸为 1800*1200

plt.rcParams['image.interpolation'] = 'nearest' # 设置 interpolation style
plt.rcParams['image.cmap'] = 'gray' # 设置 颜色 style

# bmap = brewer2mpl.get_map('Set3', 'qualitative', 10)
# colors = bmap.mpl_colors
# plt.rcParams['axes.color_cycle'] = colors

# reg_lambda=1, reg_gamma=1e-7, reg_eta=1, reg_delta=2,  # Regularisation params
# min_samples_split=2, min_child_weight=0,  # Regularisation params
# sketch_type="uniform", sketch_eps=0.001, sketch_rounds=float("inf"), bin_type="all", range_multiplier=1, hist_bin=32, categorical_map=None,  # Sketch params
# y1=[25.56140130914656, 12.230311894628517, 8.480413732336576, 6.37389215252646, 5.4447443663733255, 4.668986292216298, 4.309992037274018, 3.9733740989632635, 3.8275208369799474, 3.6447525993556025]
# y2=[21.509217977934764, 10.599901631805855, 6.189874751950855, 5.07065980074228, 5.082508077035788, 4.14153857308302, 3.7202314413099127, 3.46087256386021, 3.335216772059636, 2.904013773867651]
# y3=[2.3564245054310815] * 10

y1=[12.230311894628517, 8.480413732336576, 6.37389215252646, 5.4447443663733255, 4.668986292216298, 4.309992037274018, 3.9733740989632635, 3.8275208369799474, 3.6447525993556025]
y2=[10.599901631805855, 6.189874751950855, 5.07065980074228, 4.7145305780246805, 4.14153857308302, 3.7202314413099127, 3.46087256386021, 3.335216772059636, 3.212480823871757]
y_federated_trusted = [10.554653347152618, 6.842540834270189, 5.2412306043156365, 4.7719635701417475, 4.171609066010754, 3.9134979881411476, 3.3351535507440775, 3.3359864869184643, 3.2616046135290424]
y3=[2.3564245054310815] * 9

x=np.arange(2,11)
y=np.arange(2,17)

# 20, 0.5, abalone
plt.grid()
plt.plot(x, y1,'r^-', label='DP-Clip-XGB',linewidth=2)
plt.plot(x, y2,'g+-', label='DP-Filter-XGB',linewidth=2)
plt.plot(x, y_federated_trusted,'b^-', label='DP-FedXGB',linewidth=2)
plt.plot(x, y3,'yo-', label='Plaintext-XGB',linewidth=2)

plt.xticks(np.arange(2, 12, step=1))
plt.yticks(np.arange(2, 17, step=2))
plt.title('Abalone',fontsize=26)
plt.xlabel('Epsilon')
plt.ylabel('RMSE')
plt.legend()

plt.tight_layout()

plt.savefig('./fig/Abalone_RMSE.pdf', dpi=300) #指定分辨率保存

