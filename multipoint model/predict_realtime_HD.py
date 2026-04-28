
import cv2
import threading
import serial
import time
import numpy as np
from model_OS100 import MultiModalFusion
import torch
import torchvision.transforms as transforms
from PIL import Image
import av
import sys
import glfw
from OpenGL.GL import *
from OpenGL.GL import shaders
import ctypes


# 没有门控
filename = 'MTP'
CALIBRATION_FILE = 'pose_calibration_data_3.npz'

# 核心修正: 高性能OpenGL渲染器
class OpenGLRenderer:
    """使用OpenGL进行GPU加速的3D曲面离屏渲染器"""
    def __init__(self, width=600, height=600, grid_res=56):
        """
        初始化OpenGL环境、着色器和渲染目标。
        """
        self.width = width
        self.height = height
        self.grid_res = grid_res

        # 初始化GLFW并创建一个隐藏的窗口用于OpenGL上下文
        if not glfw.init():
            raise Exception("GLFW无法初始化")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.window = glfw.create_window(self.width, self.height, "Hidden 3D Renderer", None, None)
        if not self.window:
            glfw.terminate()
            raise Exception("无法创建GLFW窗口")
        glfw.make_context_current(self.window)

        # 顶点和片元着色器 (GLSL代码)
        vertex_shader_source = """
        #version 330 core
        layout (location = 0) in vec3 aPos;

        uniform mat4 model;
        uniform mat4 view;
        uniform mat4 projection;

        out float height;

        void main()
        {
            gl_Position = projection * view * model * vec4(aPos.x, aPos.y, aPos.z, 1.0);
            height = aPos.z; // 将高度(z值)传递给片元着色器
        }
        """

        fragment_shader_source = """
        #version 330 core
        out vec4 FragColor;
        in float height;

        uniform sampler1D colormap;

        void main()
        {
            // 使用高度作为纹理坐标来查找颜色
            FragColor = texture(colormap, height);
        }
        """
        
        # 编译着色器
        shader = shaders.compileProgram(
            shaders.compileShader(vertex_shader_source, GL_VERTEX_SHADER),
            shaders.compileShader(fragment_shader_source, GL_FRAGMENT_SHADER)
        )
        glUseProgram(shader)

        # 获取uniform变量的位置
        self.model_loc = glGetUniformLocation(shader, "model")
        self.view_loc = glGetUniformLocation(shader, "view")
        self.proj_loc = glGetUniformLocation(shader, "projection")

        # 创建顶点数据和索引
        self.vertices, self.indices = self._create_grid_mesh()

        # 创建顶点缓冲对象 (VBO), 顶点数组对象 (VAO), 元素缓冲对象 (EBO)
        self.VAO = glGenVertexArrays(1)
        self.VBO = glGenBuffers(1)
        self.EBO = glGenBuffers(1)

        glBindVertexArray(self.VAO)

        glBindBuffer(GL_ARRAY_BUFFER, self.VBO)
        glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL_DYNAMIC_DRAW)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.EBO)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(GLfloat), ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        
        # 创建颜色查找表纹理
        self.colormap_texture = self._create_colormap_texture()

        # 设置固定的MVP矩阵 (模型-视图-投影)
        self._setup_mvp()
        
        # 设置渲染状态
        glEnable(GL_DEPTH_TEST)
        glClearColor(1.0, 1.0, 1.0, 1.0) # 白色背景

    def _create_grid_mesh(self):
        """创建用于渲染的网格顶点和索引"""
        x = np.linspace(-0.8, 0.8, self.grid_res, dtype=np.float32)
        y = np.linspace(-0.8, 0.8, self.grid_res, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)
        vertices = np.dstack([xv, yv, np.zeros_like(xv)]).flatten()

        indices = []
        for r in range(self.grid_res - 1):
            for c in range(self.grid_res - 1):
                i0 = r * self.grid_res + c
                i1 = i0 + 1
                i2 = i0 + self.grid_res
                i3 = i2 + 1
                indices.extend([i0, i2, i1, i1, i2, i3])
        return vertices, np.array(indices, dtype=np.uint32)

    def _create_colormap_texture(self):
        """创建并绑定一个1D纹理作为颜色查找表"""
        lut = RealTimeForcePredictor._create_colormap_lut(num_colors=256) # BGR
        lut_rgb = lut[:, 0, ::-1] # a BGR LUT to an RGB one

        texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_1D, texture)
        glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage1D(GL_TEXTURE_1D, 0, GL_RGB, 256, 0, GL_RGB, GL_UNSIGNED_BYTE, lut_rgb)
        return texture

    def _setup_mvp(self):
        """设置模型-视图-投影矩阵"""
        # 模型矩阵 (旋转)
        rotation_x = self._rotation_matrix_x(np.pi / 4) # 绕X轴旋转45度
        rotation_z = self._rotation_matrix_z(np.pi / 4) # 绕Z轴旋转45度
        model = np.dot(rotation_z, rotation_x)

        # 视图矩阵 (相机位置)
        view = self._translation_matrix(0, 0, -3)

        # 投影矩阵 (透视)
        projection = self._perspective_matrix(45, self.width / self.height, 0.1, 100.0)
        
        glUniformMatrix4fv(self.model_loc, 1, GL_FALSE, model)
        glUniformMatrix4fv(self.view_loc, 1, GL_FALSE, view)
        glUniformMatrix4fv(self.proj_loc, 1, GL_FALSE, projection)

    def render(self, z_data):
        """使用新的z_data渲染一帧并返回图像"""
        # 1. 更新顶点数据的高度
        z_data_resized = cv2.resize(z_data, (self.grid_res, self.grid_res), interpolation=cv2.INTER_AREA)
        vmax = max(0.04, z_data_resized.max())
        z_data_normalized = z_data_resized / (vmax + 1e-8) if vmax > 0 else z_data_resized
        
        updated_vertices = np.dstack([
            self.vertices.reshape(self.grid_res, self.grid_res, 3)[:,:,0],
            self.vertices.reshape(self.grid_res, self.grid_res, 3)[:,:,1],
            z_data_normalized
        ]).flatten()

        glBindBuffer(GL_ARRAY_BUFFER, self.VBO)
        glBufferSubData(GL_ARRAY_BUFFER, 0, updated_vertices.nbytes, updated_vertices)

        # 2. 渲染场景
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glBindVertexArray(self.VAO)
        glDrawElements(GL_TRIANGLES, len(self.indices), GL_UNSIGNED_INT, None)

        # 3. 从后台缓冲区读取像素
        pixels = glReadPixels(0, 0, self.width, self.height, GL_BGR, GL_UNSIGNED_BYTE)
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(self.height, self.width, 3)
        image = np.flipud(image)

        return image

    def close(self):
        """清理GLFW资源"""
        glfw.terminate()

    # --- 矩阵变换辅助函数 ---
    @staticmethod
    def _rotation_matrix_x(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float32)

    @staticmethod
    def _rotation_matrix_z(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)

    @staticmethod
    def _translation_matrix(x, y, z):
        return np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=np.float32).T

    @staticmethod
    def _perspective_matrix(fov, aspect, near, far):
        f = 1.0 / np.tan(np.radians(fov) / 2)
        return np.array([
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
            [0, 0, -1, 0]
        ], dtype=np.float32).T

# 裁剪参数
CROP_PARAMS = {
    'x_start': 295,
    'y_start': 5,
    'width': 700,
    'height': 700
}

def crop_image(image, params=CROP_PARAMS):
    """Crops an image using the specified parameters."""
    return image[params['y_start']:params['y_start'] + params['height'],
                 params['x_start']:params['x_start'] + params['width']]

# 串口配置
SERIAL_PORT = 'COM3'
BAUD_RATE = 1000000
TIMEOUT = 1

# 模型配置
MODEL_PATH = f'{filename}.pth'
OUTPUT_RES = 56 # 模型输出分辨率
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

# 图像预处理
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.445, 0.510, 0.819], std=[0.301, 0.258, 0.222])
])

# 磁场配置
NUM_SENSORS = 4
NUM_AXES = 3
NUM_DATA_POINTS = NUM_SENSORS * NUM_AXES
WINDOW_SIZE = 5  # 滑动窗口大小

# 全局参数
MAGNETIC_MEAN = None
MAGNETIC_STD = None
MODEL = None
FONT = cv2.FONT_HERSHEY_SIMPLEX

class RealTimeForcePredictor:
    def __init__(self):
        # 设备初始化
        self.ser = None
        self.is_running = True
        
        # 数据和线程同步
        self.mag_buffer = []
        self.mag_lock = threading.Lock()
        self.mag_buffer_size = 20 # 增加缓冲区大小以确保能找到匹配的数据
        
        self.latest_frame = None
        self.latest_frame_ts = None
        self.frame_lock = threading.Lock()

        # 移除旧的baseline_data，替换为从文件加载的校准数据
        self.initial_baseline = None
        self.pose_components = None
        
        self.force_pred = 0.0
        self.pressure_centers = []
        self.position_map = np.zeros((OUTPUT_RES, OUTPUT_RES))
        self.camera_ready = False
        self.serial_ready = False
        self.display_frame = None
        
        # 添加FPS计数相关属性
        self.frame_count = 0
        self.fps = 0
        self.last_update_time = time.time()
        
        # 移除recalibration_requested，因为不再需要手动重置
        
        # 加载所有模型和参数
        self.load_pose_calibration_data()
        self.load_model()
        self.load_normalization_params()
        
        # 初始化图形对象
        self.fig = None
        self.ax2 = None
        self.display_img = None
        self.heatmap = None
        self.timestamp_text = None
        self.pos_plot = None
        self.force_plot = None
        self.start_time = time.time()
        
        self.camera_name = "DICOTA 4K"  # 添加相机名称配置
        # self.camera_name = "Ultra HD 4K-SPKR"
        
        # 滤波参数
        self.force_alpha = 0.2  # 力值平滑系数
        # 滤波状态
        self.smoothed_force = None
        self.pressure_centers = [] # 多点中心列表
        self.new_prediction_ready = False  # 标记有新预测结果
        self.resized_heatmap = np.zeros((700, 700, 3), dtype=np.uint8)  # 缓存热力图图像

        self.custom_colormap_lut = RealTimeForcePredictor._create_colormap_lut()
        try:
            self.renderer3d = OpenGLRenderer()
        except Exception as e:
            print(f"初始化3D渲染器失败: {e}")
            self.renderer3d = None
        self.last_processed_ts = 0.0  # 用于防止重复处理同一帧
        self.last_mag_print_time = 0.0  # 用于定时打印磁场数据
        self.display_time_diff_ms = 0.0 # 用于显示的、每秒更新一次的时间差
        self.time_diff_accumulator = 0.0 # time_diff累加器

    def load_pose_calibration_data(self):
        """加载姿态变化校准文件"""
        try:
            data = np.load(CALIBRATION_FILE)
            self.initial_baseline = data['initial_baseline']
            self.pose_components = data['components']
            print(f"成功加载姿态校准文件 '{CALIBRATION_FILE}'")
            print(f"PCA组件维度: {self.pose_components.shape}")
        except FileNotFoundError:
            print(f"错误: 姿态校准文件 '{CALIBRATION_FILE}' 未找到。")
            print("请先运行 calibrate_pose_variation.py 进行校准。")
            sys.exit(1)
        except Exception as e:
            print(f"加载姿态校准文件时出错: {e}")
            sys.exit(1)

    @staticmethod
    def _create_colormap_lut(num_colors=256):
        """
        返回完整的 viridis 256 色 LUT（BGR 格式，0-255）。
        与 matplotlib 完全一致。
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise RuntimeError("需要安装 matplotlib") from e

        viridis_rgb = plt.cm.viridis(np.linspace(0, 1, num_colors))[:, :3]  # 0-1 float
        viridis_bgr = (viridis_rgb[:, ::-1] * 255).astype(np.uint8)         # 转 BGR
        lut = viridis_bgr.reshape(num_colors, 1, 3)
        return lut
    
    def load_model(self):
        """加载训练好的模型"""
        global MODEL
        if MODEL is None:
            # 创建模型并加载权重
            model = MultiModalFusion(output_res=OUTPUT_RES).to(device)
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model.eval()
            MODEL = model
            print("模型加载成功")
    
    def load_normalization_params(self):
        """加载磁场标准化参数"""
        global MAGNETIC_MEAN, MAGNETIC_STD
        if MAGNETIC_MEAN is None or MAGNETIC_STD is None:
            try:
                # 从训练保存的文件加载归一化参数
                norm_params = np.load(f'{filename}.npy', allow_pickle=True).item()
                MAGNETIC_MEAN = norm_params['magnetic_mean']
                MAGNETIC_STD = norm_params['magnetic_std']
                print(f"磁场标准化参数加载成功")
                print(f"均值: {MAGNETIC_MEAN}...")
                print(f"标准差: {MAGNETIC_STD}...")
            except Exception as e:
                print(f"无法加载标准化参数: {e}")
                # 使用默认值
                MAGNETIC_MEAN = np.zeros(NUM_DATA_POINTS)
                MAGNETIC_STD = np.ones(NUM_DATA_POINTS)
    
    def serial_reader(self):
        """读取串口数据的线程函数"""
        try:
            print("尝试打开串口...")
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=TIMEOUT)
            print("串口已连接")
            
            # 跳过初始不稳定数据，确保数据流干净
            print('正在跳过初始串口数据...')
            time.sleep(1.0)
            self.ser.flushInput()
            print('串口缓冲区已清空。')
            
            self.serial_ready = True
            
            # 持续读取原始数据，不再计算或减去基线
            while self.is_running:
                line = self.ser.readline().decode(errors='ignore').strip()
                if not line:
                    continue
                
                try:
                    # 直接解析原始数据
                    parsed = np.array([float(x) for x in line.split(',') if x and '.' in x])
                    if len(parsed) == NUM_DATA_POINTS:
                        ts = time.time()
                        # 将原始数据存入缓冲区
                        with self.mag_lock:
                            self.mag_buffer.append((ts, parsed))
                            if len(self.mag_buffer) > self.mag_buffer_size:
                                self.mag_buffer.pop(0)
                except (ValueError, IndexError):
                    continue
        
        except Exception as e:
            print(f"串口线程异常: {e}")
            self.is_running = False
        finally:
            if self.ser and self.ser.is_open:
                self.ser.close()
    
    def get_baseline(self, num_samples=30):
        """采集磁场基准值 - 此函数已废弃"""
        pass
    
    def camera_capture(self):
        """使用 PyAV 采集图像"""
        try:
            print("尝试打开摄像头...")
            container = av.open(
                format='dshow',
                file=f'video={self.camera_name}',
                options={
                    'video_size': '1280x720',
                    # 'video_size': '1920x1080',
                    'framerate': '30',
                    'rtbufsize': '702000000'
                }
            )
            
            # 重置frame计数
            for stream in container.streams:
                stream.thread_type = 'AUTO'
            
            print("摄像头已启动")
            self.camera_ready = True
            
            for frame in container.decode(video=0):
                if not self.is_running:
                    break
                
                # 持续获取最新帧
                img = frame.to_ndarray(format='bgr24')
                ts = time.time()
                with self.frame_lock:
                    self.latest_frame = img
                    self.latest_frame_ts = ts
            
        except Exception as e:
            print(f"摄像头捕获异常: {e}")
            self.is_running = False
        finally:
            if 'container' in locals() and container:
                container.close()

    def predict_and_visualize(self):
        """主预测和可视化循环，在主线程运行以提高响应速度"""
        if not self.serial_ready or not self.camera_ready:
            time.sleep(0.01)
            return None

        with self.frame_lock:
            if self.latest_frame is None or self.latest_frame_ts == self.last_processed_ts:
                return None  # 如果没有新帧，则跳过
            current_frame = self.latest_frame.copy()
            current_frame_ts = self.latest_frame_ts

        mag_data_window = []
        avg_ts = 0
        latest_mag_ts_in_window = 0
        with self.mag_lock:
            # 从最新的数据向后搜索
            for i in range(len(self.mag_buffer) - 1, WINDOW_SIZE - 2, -1):
                window_end_ts = self.mag_buffer[i][0]
                window_start_ts = self.mag_buffer[i - WINDOW_SIZE + 1][0]
                
                # 窗口选择标准仍然基于平均时间戳，以确保稳定性
                avg_ts = (window_start_ts + window_end_ts) / 2
                
                if abs(avg_ts - current_frame_ts) <= 0.05:
                    mag_data_window = [d[1] for d in self.mag_buffer[i - WINDOW_SIZE + 1 : i + 1]]
                    # 记录此窗口中最新的时间戳，用于精确计算time_diff
                    latest_mag_ts_in_window = window_end_ts
                    break
        
        if not mag_data_window:
            return None

        # mag_data_avg 是原始磁场读数的窗口平均值
        mag_data_avg = np.mean(mag_data_window, axis=0)

        # --- 核心补偿逻辑 ---
        # 1. 计算总变化量
        delta_total = mag_data_avg - self.initial_baseline
        # 2. 计算姿态变化分量 (投影到PCA主成分)
        pose_component_projection = np.dot(delta_total, self.pose_components.T)
        pose_component_vector = np.dot(pose_component_projection, self.pose_components)
        # 3. 从总变化中剔除姿态变化，得到按压变化
        delta_pressure = delta_total - pose_component_vector
        
        # 每秒打印一次补偿后的磁场数据
        current_time = time.time()
        if current_time - self.last_mag_print_time >= 1.0:
            self.last_mag_print_time = current_time
            formatted_data = [f"{val:.1f}" for val in delta_pressure]
            abs_mean = np.mean(np.abs(delta_pressure))
            print(f"\n补偿后的磁场变化量: [{', '.join(formatted_data)}], |mean|={abs_mean:.3f}")

        cropped_frame = crop_image(current_frame)
        
        # 使用补偿后的 delta_pressure 进行归一化和预测
        normalized_mag_data = (delta_pressure - MAGNETIC_MEAN) / (MAGNETIC_STD + 1e-8)
        
        pil_img = Image.fromarray(cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB))
        img_tensor = IMG_TRANSFORM(pil_img).unsqueeze(0).to(device)
        mag_tensor = torch.tensor(normalized_mag_data, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            position_logit, force_log_pred, contact_logit = MODEL(img_tensor, mag_tensor)
            force_pred = torch.expm1(force_log_pred) # 将对数力值还原为真实力值
            contact_prob = torch.sigmoid(contact_logit).item() # 获取接触概率
        
        # 将logits通过Sigmoid转换为独立概率（支持多点）
        position_pred = torch.sigmoid(position_logit).view(56, 56)
        prob_np = position_pred.cpu().numpy()
        predicted_force = force_pred.item()

        # 根据接触概率进行硬截断：如果没有按压，强行切断所有识别输出
        if contact_prob < 0.5:
            predicted_force = 0.0
            prob_np = np.zeros_like(prob_np)
            self.pressure_centers = []
        else:
            # 计算多点中心 (使用原始Sigmoid概率，这能最准确反映神经元的置信度)
            self.calculate_pressure_centers(prob_np)

        # 取消对总力值的硬阈值过滤，将0.5N等基线受力保留为实际物理特征(如重力/弹性层凹陷)
        # 滤除底噪概率，防止3100个背景点稀释掉目标点的强度
        prob_np_clean = np.where(prob_np < 0.05, 0.0, prob_np)
        prob_sum_clean = prob_np_clean.sum()
        
        if prob_sum_clean > 1e-6:
            # 存在有效按压点时，完全切除底噪并将力值分配给受力点
            self.position_map = prob_np_clean * (predicted_force / prob_sum_clean)
        else:
            # 无按压时，表现为均匀的弹性层重力底噪 (全图非常微弱，总力保留)
            self.position_map = prob_np * (predicted_force / (prob_np.sum() + 1e-8))

        raw_force = predicted_force

        if self.smoothed_force is None:
            self.smoothed_force = raw_force
        else:
            self.smoothed_force = self.force_alpha * raw_force + (1 - self.force_alpha) * self.smoothed_force

        # time_diff的计算基于窗口中最新的磁场数据时间戳，更符合物理真实情况
        time_diff = abs(latest_mag_ts_in_window - current_frame_ts)
        self.time_diff_accumulator += time_diff
        unannotated_frame = cropped_frame
        heatmap_img = self._create_heatmap_image(self.smoothed_force)
        
        # 核心修正: 使用新的高性能渲染器生成3D绘图
        if self.renderer3d:
            plot3d_img = self.renderer3d.render(self.position_map)
        else:
            # 如果渲染器初始化失败，则显示一个错误信息图像
            plot3d_img = np.full((600, 600, 3), 20, dtype=np.uint8)
            cv2.putText(plot3d_img, "3D Renderer Failed", (150, 300), FONT, 1, (0, 0, 255), 2)

        
        h, _, _ = unannotated_frame.shape
        resized_heatmap = cv2.resize(heatmap_img, (int(h * heatmap_img.shape[1] / heatmap_img.shape[0]), h))
        plot3d_resized = cv2.resize(plot3d_img, (int(h * plot3d_img.shape[1] / plot3d_img.shape[0]), h))

        self.last_processed_ts = current_frame_ts  # 标记该帧已处理
        return np.hstack((unannotated_frame, resized_heatmap, plot3d_resized))

    def calculate_pressure_centers(self, prob_np):
        """计算多点受力情况下的多个中心点"""
        self.pressure_centers = []
        
        # 如果整张图的最高概率都很低(这里假定阈值0.05)，说明没有显著的真实按压点
        # 此时的力仅仅是弹性层的重力或本底形变，不代表具体按压位置，因此不需要画圈
        if prob_np.max() < 0.05:
            return
            
        # 使用动态阈值二值化（自适应不同强度的按压，滤除更低级的弥漫噪声）
        threshold = max(prob_np.max() * 0.30, 0.05)
        binary_map = (prob_np > threshold).astype(np.uint8) * 255
        
        # 寻找轮廓/连通域
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            M = cv2.moments(cnt)
            # 通过图像矩计算每个有效连通域的质心
            if M["m00"] != 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                self.pressure_centers.append((cx, cy))
    
    def annotate_display(self, display_frame):
        """在最终显示的帧上标注所有文本和预测圆圈，以确保清晰度"""
        
        # 基础字体大小和厚度
        font_scale = 0.6
        font_thickness = 1
        
        # 根据图像的缩放比例调整字体大小和圆圈，以保持视觉大小恒定
        # 原始高度是700px (来自CROP_PARAMS['height'])
        scale = display_frame.shape[0] / CROP_PARAMS['height']
        font_scale *= scale
        if font_scale < 0.4: font_scale = 0.4 # 字体大小下限
        font_thickness = max(1, int(font_thickness * scale))
        
        # --- 标注文本 (位置也需要按比例缩放) ---
        cv2.putText(display_frame, f"Force: {self.smoothed_force:.2f}N" if self.smoothed_force is not None else "Force: N/A", (10, int(30*scale)), FONT, font_scale, (0, 255, 255), font_thickness)

        if not self.pressure_centers:
            if self.smoothed_force is not None and self.smoothed_force > 0.05:
                pos_text, color = "No touch (Gravity/Baseline)", (0, 200, 255)
            else:
                pos_text, color = "No Pressure", (0, 0, 255)
        else:
            pts_str = []
            for (col, row) in self.pressure_centers[:2]: # 最多在文本中显示两点位置
                x_mm = (col - (OUTPUT_RES - 1) / 2) * (56.0 / OUTPUT_RES)
                y_mm = - (row - (OUTPUT_RES - 1) / 2) * (56.0 / OUTPUT_RES)
                pts_str.append(f"({x_mm:.1f}, {y_mm:.1f})")
            
            pos_text = f"Pos: {' '.join(pts_str)}"
            if len(self.pressure_centers) > 2:
                pos_text += " ..."
            color = (0, 200, 255)
            
        cv2.putText(display_frame, pos_text, (10, int(50*scale)), FONT, font_scale, color, font_thickness)
        
        cv2.putText(display_frame, f"Time Diff: {self.display_time_diff_ms:.1f}ms", (10, int(70*scale)), FONT, font_scale, (0, 255, 0), font_thickness)
        cv2.putText(display_frame, f"FPS: {self.fps:.1f}", (10, int(90*scale)), FONT, font_scale, (0, 255, 0), font_thickness)

        # --- 标注预测圆圈 ---
        original_cam_w = CROP_PARAMS['width']
        # 通过缩放后的图像尺寸反推原始拼接图像的总宽度
        original_total_w = display_frame.shape[1] / scale 
        
        # 计算摄像头画面在最终显示图像中的实际宽度
        cam_frame_w_in_display = int(display_frame.shape[1] * (original_cam_w / original_total_w))

        if self.pressure_centers:
            radius = int(12 * scale)
            thickness = max(1, int(2*scale))
            
            for (col, row) in self.pressure_centers:
                img_x = int(cam_frame_w_in_display * col / OUTPUT_RES)
                img_y = int(display_frame.shape[0] * row / OUTPUT_RES)
                
                # 画白色实心圆和青色外圈
                cv2.circle(display_frame, (img_x, img_y), radius, (255, 255, 255), -1)
                cv2.circle(display_frame, (img_x, img_y), int(radius * 1.25), (0, 255, 255), thickness)
        
        return display_frame
    
    def _create_heatmap_image(self, display_total_force):
        """使用OpenCV创建高分辨率热力图"""
        # 布局常量
        GRID_SIZE = 560
        TOP_MARGIN, BOTTOM_MARGIN = 60, 40
        LEFT_MARGIN, RIGHT_MARGIN = 60, 100 # 留出空间给colorbar
        CANVAS_H = TOP_MARGIN + GRID_SIZE + BOTTOM_MARGIN
        CANVAS_W = LEFT_MARGIN + GRID_SIZE + RIGHT_MARGIN
        
        # 创建一个白色画布
        canvas = np.full((CANVAS_H, CANVAS_W, 3), 255, dtype=np.uint8)

        # 1. 热力图
        vmax = max(0.04, self.position_map.max())
        norm_map_8u = np.clip(self.position_map / (vmax + 1e-8) * 255, 0, 255).astype(np.uint8)
        heatmap_color = cv2.LUT(cv2.cvtColor(norm_map_8u, cv2.COLOR_GRAY2BGR), self.custom_colormap_lut)
        heatmap_resized = cv2.resize(heatmap_color, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_NEAREST)
        canvas[TOP_MARGIN:TOP_MARGIN+GRID_SIZE, LEFT_MARGIN:LEFT_MARGIN+GRID_SIZE] = heatmap_resized

        # 2. 绘制14x14白色网格线和标签作为参考
        CELL_SIZE = GRID_SIZE // 14
        for i in range(15):
            # 垂直线
            x = LEFT_MARGIN + i * CELL_SIZE
            cv2.line(canvas, (x, TOP_MARGIN), (x, TOP_MARGIN + GRID_SIZE), (255, 255, 255), 1)
            # 水平线
            y = TOP_MARGIN + i * CELL_SIZE
            cv2.line(canvas, (LEFT_MARGIN, y), (LEFT_MARGIN + GRID_SIZE, y), (255, 255, 255), 1)

        for i in range(14):
            label = str(i + 1)
            # 列标签
            text_size, _ = cv2.getTextSize(label, FONT, 0.6, 1)
            cv2.putText(canvas, label, (LEFT_MARGIN + i * CELL_SIZE + (CELL_SIZE - text_size[0]) // 2, TOP_MARGIN - 15), FONT, 0.6, (0,0,0), 1)
            # 行标签
            text_size, _ = cv2.getTextSize(label, FONT, 0.6, 1)
            cv2.putText(canvas, label, (LEFT_MARGIN - text_size[0] - 10, TOP_MARGIN + i * CELL_SIZE + (CELL_SIZE + text_size[1]) // 2), FONT, 0.6, (0,0,0), 1)

        # 3. 颜色条
        CBAR_X, CBAR_W, CBAR_H = LEFT_MARGIN + GRID_SIZE + 20, 25, GRID_SIZE
        cbar_grad = np.arange(0, 256, 1, dtype=np.uint8).reshape(256, 1)
        cbar_img_gray = cv2.resize(cbar_grad, (1, CBAR_H))
        cbar_img_bgr = cv2.cvtColor(cbar_img_gray, cv2.COLOR_GRAY2BGR)
        cbar_color = cv2.LUT(cbar_img_bgr, self.custom_colormap_lut)
        cbar_final = cv2.flip(cbar_color, 0)
        canvas[TOP_MARGIN:TOP_MARGIN+CBAR_H, CBAR_X:CBAR_X+CBAR_W] = cbar_final
        cv2.rectangle(canvas, (CBAR_X, TOP_MARGIN), (CBAR_X+CBAR_W, TOP_MARGIN+CBAR_H), (0,0,0), 1)

        # 颜色条刻度
        num_ticks = 6
        for i in range(num_ticks):
            val_norm = i / (num_ticks - 1)
            y = TOP_MARGIN + int((1 - val_norm) * CBAR_H)
            val_real = val_norm * vmax
            cv2.putText(canvas, f"{val_real:.2f}", (CBAR_X + CBAR_W + 5, y + 5), FONT, 0.6, (0,0,0), 1)

        # 4. 标题
        # 只显示总力
        title = f"Force Dist. (Force: {display_total_force:.2f}N)"
        text_size, _ = cv2.getTextSize(title, FONT, 0.6, 1)
        cv2.putText(canvas, title, ((CANVAS_W - text_size[0]) // 2, TOP_MARGIN - 40), FONT, 0.6, (0,0,0), 1)
        
        # --- 多点展示（可选：在2D图上也画出小十字或圆圈） ---
        cell_size = GRID_SIZE / OUTPUT_RES
        heatmap_x0 = LEFT_MARGIN
        heatmap_y0 = TOP_MARGIN
        
        if self.pressure_centers:
            for (col, row) in self.pressure_centers:
                px = int(heatmap_x0 + col * cell_size)
                py = int(heatmap_y0 + row * cell_size)
                # 画一个小圈标记多点位置
                cv2.circle(canvas, (px, py), 6, (255, 255, 255), 2)
                cv2.circle(canvas, (px, py), 2, (0, 0, 255), -1)

        return canvas

    def run(self):
        """启动实时预测系统"""
        threads = [
            threading.Thread(target=self.serial_reader, daemon=True),
            threading.Thread(target=self.camera_capture, daemon=True),
        ]
        
        for thread in threads:
            thread.start()
        
        print("系统已启动，按ESC或关闭窗口退出...")
        cv2.namedWindow("Real-time Prediction", cv2.WINDOW_NORMAL)
        
        while self.is_running:
            combined_display = self.predict_and_visualize()

            if combined_display is not None:
                current_time = time.time()
                self.frame_count += 1
                if current_time - self.last_update_time >= 1.0:
                    self.fps = self.frame_count / (current_time - self.last_update_time)
                    if self.frame_count > 0:
                        self.display_time_diff_ms = (self.time_diff_accumulator / self.frame_count) * 1000
                    
                    self.frame_count = 0
                    self.time_diff_accumulator = 0.0
                    self.last_update_time = current_time

                # 核心修改：调整最终显示的图像大小以适应屏幕
                target_width = 1800  # 设定一个合适的目标宽度
                h, w, _ = combined_display.shape
                # 如果当前宽度大于目标宽度，则进行缩放
                if w > target_width:
                    scale_factor = target_width / w
                    target_height = int(h * scale_factor)
                    display_resized = cv2.resize(combined_display, (target_width, target_height), interpolation=cv2.INTER_AREA)
                else:
                    display_resized = combined_display

                # 核心修改：在调整大小后的图像上进行标注，确保清晰度
                display_annotated = self.annotate_display(display_resized)
                cv2.imshow("Real-time Prediction", display_annotated)
            else:
                time.sleep(0.001)  # 避免在没有新帧时空转
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27: # ESC key
                print("检测到按键，准备退出...")
                self.is_running = False
                break
            if key == ord('r'):
                # 移除'r'键功能提示
                print("手动基准重置功能已由PCA动态补偿取代。")
                
        self.stop()
        for thread in threads:
            thread.join(timeout=1.0)

    def stop(self):
        """停止系统"""
        self.is_running = False
        time.sleep(0.5) # Give threads time to notice the flag
        if self.renderer3d:
            self.renderer3d.close()
        cv2.destroyAllWindows()
        print("系统已关闭")

if __name__ == "__main__":
    predictor = RealTimeForcePredictor()
    predictor.run()

