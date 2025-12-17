import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

save_file = "/Users/chengjingjing/research/final/"  # 保存文件夹路径
directory = '/Users/chengjingjing/research/initial/'  # 原图像文件夹路径

if not os.path.exists(save_file):
    os.makedirs(save_file)

#非局部均值去噪
def nlm_denoise(img):
    img_step1 = cv2.fastNlMeansDenoising(img, None, 10, 8, 21)
    cv2.imwrite('step1_denoised.PNG', img_step1)
    return img_step1

#灰度直方图
def normalize_image(img_input):
    dst = np.zeros_like(img_input)
    cv2.normalize(img_input, dst, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)  # 公式
    # 计算灰度直方图
    grayHist = cv2.calcHist([img_input], [0], None, [256], [0, 256])
    grayHist1 = cv2.calcHist([dst], [0], None, [256], [0, 256])
    # 画出直方图
    x_range = range(256)
    plt.plot(x_range, grayHist, linewidth=1.5, c='black', label='img_step1')
    plt.plot(x_range, grayHist1, linewidth=1.5, c='b', label='dst')
    # 设置坐标轴的范围
    y_maxValue = np.max(grayHist)
    plt.axis([0, 255, 0, y_maxValue])  # 画图范围
    plt.xlabel("gray Level")
    plt.ylabel("number of pixels")
    return dst
#限制对比度自适应直方图均衡化
def CLAHE_img(input_img):
    # 创建CLAHE对象 clipLimit限制对比度，tileGridSize块的大小
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # 限制对比度的自适应阈值
    dst = clahe.apply(input_img)
    return dst

def main():
    # 获取目录中的所有图像文件
    image_extensions = ('.PNG',)
    image_files = [f for f in os.listdir(directory)
                  if os.path.isfile(os.path.join(directory, f))
                  and f.endswith(image_extensions)]

    if not image_files:
        print("目录中没有找到图像文件")
        return

    print(f"找到 {len(image_files)} 个图像文件")

    for i in range(len(image_files)):
        print(f"索引: {i}, 文件名: {image_files[i]}")

        img_path = os.path.join(directory, image_files[i])
        print(f"完整路径: {img_path}")

        # 读取图像（灰度模式）
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        print(f"正在处理: {image_files[i]}")

        # 处理流程
        step1 = nlm_denoise(img)
        step2 = normalize_image(step1)
        step3 = CLAHE_img(step2)

        # 保存处理后的图像
        save_name = f"processed_{image_files[i]}"
        save_path = os.path.join(save_file, save_name)
        cv2.imwrite(save_path, step3)
        print(f"已保存到: {save_path}")

    print("所有图像处理完成！")

if __name__ == "__main__":
    main()

