import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager
import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading

# 設置中文字型
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

class FuzzyCarController:
    def __init__(self):
        # 定義變數範圍
        self.theta_samples = np.linspace(-30, 30, 100)
        
        # 1. 定義隸屬度函數 (Membership Functions)
        # 修正：完全依照圖片中的座標點設定
        
        # 輸入 x (Position): 0 - 100
        # 圖片中 LE 為梯形 (0~10平坦, 35落地), RI 為梯形 (65起飛, 90~100平坦)
        self.mf_x = {
            'LE': lambda x: self.trapmf(x, -10, 0, 10, 35),     # Left: 0-10 High
            'LC': lambda x: self.trimf(x, 30, 40, 50),          # Left Center
            'CE': lambda x: self.trimf(x, 45, 50, 55),          # Center: Narrow peak at 50
            'RC': lambda x: self.trimf(x, 50, 60, 70),          # Right Center
            'RI': lambda x: self.trapmf(x, 65, 90, 100, 110)    # Right: 90-100 High
        }
        
        # 輸入 phi (Angle): -90 - 270
        # 圖片中 RB 峰值在 -15, LB 峰值在 190
        self.mf_phi = {
            'RB': lambda p: self.trapmf(p, -180, -90, -15, 15), # Right Below: Peak at -15
            'RU': lambda p: self.trimf(p, -15, 15, 45),         # Right Upper
            'RV': lambda p: self.trimf(p, 15, 45, 80),          # Right Vertical
            'VE': lambda p: self.trimf(p, 80, 90, 100),         # Vertical: Peak at 90
            'LV': lambda p: self.trimf(p, 100, 130, 150),       # Left Vertical
            'LU': lambda p: self.trimf(p, 130, 165, 190),       # Left Upper
            'LB': lambda p: self.trapmf(p, 165, 190, 270, 360)  # Left Below: Peak at 190
        }

        # 輸出 theta (Steering): -30 - 30
        # 修正：根據圖片下方的圖表，這裡全部都是三角形 (Triangular)，且座標非常規律
        # Ticks: -30, -22.5, -15, -12.5, -7.5, 0, ...
        self.mf_theta = {
            'NB': lambda t: self.trimf(t, -30, -22.5, -15),    # Negative Big: Peak -22.5
            'NM': lambda t: self.trimf(t, -22.5, -15, -7.5),   # Negative Medium: Peak -15
            'NS': lambda t: self.trimf(t, -15, -7.5, 0),       # Negative Small: Peak -7.5
            'ZE': lambda t: self.trimf(t, -7.5, 0, 7.5),       # Zero: Peak 0
            'PS': lambda t: self.trimf(t, 0, 7.5, 15),         # Positive Small: Peak 7.5
            'PM': lambda t: self.trimf(t, 7.5, 15, 22.5),      # Positive Medium: Peak 15
            'PB': lambda t: self.trimf(t, 15, 22.5, 30)        # Positive Big: Peak 22.5
        }

        # 2. 建立規則庫 (Rule Base)
        # 根據圖片中的表格 (Rows: Phi, Cols: X) -> 規則本身原本就是正確的
        self.phi_labels = ['RB', 'RU', 'RV', 'VE', 'LV', 'LU', 'LB']
        self.x_labels = ['LE', 'LC', 'CE', 'RC', 'RI']
        
        self.rules = [
            # LE    LC    CE    RC    RI
            ['PS', 'PM', 'PM', 'PB', 'PB'], # RB
            ['NS', 'PS', 'PM', 'PB', 'PB'], # RU
            ['NM', 'NS', 'PS', 'PM', 'PB'], # RV
            ['NM', 'NM', 'ZE', 'PM', 'PM'], # VE (目標垂直，保持 ZE)
            ['NB', 'NM', 'NS', 'PS', 'PM'], # LV
            ['NB', 'NB', 'NM', 'NS', 'PS'], # LU
            ['NB', 'NB', 'NM', 'NM', 'NS']  # LB
        ]

    # 三角形隸屬函數 (Triangular Membership Function)
    def trimf(self, x, a, b, c):
        # 避免除以 0，加入微小值 1e-6
        return np.fmax(np.fmin((x - a) / (b - a + 1e-6), (c - x) / (c - b + 1e-6)), 0)

    # 梯形隸屬函數 (Trapezoidal Membership Function)
    def trapmf(self, x, a, b, c, d):
        return np.fmax(np.fmin(np.fmin((x - a) / (b - a + 1e-6), 1), (d - x) / (d - c + 1e-6)), 0)

    # 模糊推理核心
    def get_steering(self, x_val, phi_val):
        # A. 模糊化 (Fuzzification)
        x_mems = {label: func(x_val) for label, func in self.mf_x.items()}
        phi_mems = {label: func(phi_val) for label, func in self.mf_phi.items()}

        # B. 規則評估 (Rule Evaluation)
        agg_theta = np.zeros_like(self.theta_samples)
        rule_fired = False
        
        for i, phi_l in enumerate(self.phi_labels):
            for j, x_l in enumerate(self.x_labels):
                rule_out = self.rules[i][j]
                
                # 計算激發強度 (Firing Strength) - 使用 Min 運算子
                strength = min(phi_mems[phi_l], x_mems[x_l])
                
                if strength > 0:
                    rule_fired = True
                    # 截斷法 (Clipping) 處理輸出隸屬函數
                    mf_vals = self.mf_theta[rule_out](self.theta_samples)
                    clipped = np.fmin(mf_vals, strength)
                    # 聚合 (Aggregation) - 使用 Max 運算子
                    agg_theta = np.fmax(agg_theta, clipped)

        # C. 去模糊化 (Defuzzification) - 重心法 (Centroid)
        if not rule_fired or np.sum(agg_theta) == 0:
            return 0.0 # 若無規則觸發，保持直行
            
        numerator = np.sum(agg_theta * self.theta_samples)
        denominator = np.sum(agg_theta)
        
        if denominator == 0:
            return 0.0
            
        return numerator / denominator
def run_simulation():
    # 初始化控制器
    controller = FuzzyCarController()
    
    # 初始狀態 (根據題目範例軌跡推測)
    # 範例顯示 "Axis 10 Angle 15"，故設 x=10, phi=15
    # y 初始約 30
    x, y, phi = 10.0, 30.0, 15.0
    
    # 步長 r (根據軌跡點距離計算約為 1.6)
    r = 1.2
    
    trajectory = []
    
    # 模擬步數
    steps = 60
    
    print(f"Starting Simulation: x={x}, y={y}, phi={phi}")
    
    for t in range(steps):
        trajectory.append((x, y, phi))
        
        # 1. 取得模糊控制轉向角
        theta = controller.get_steering(x, phi)
        
        # 2. 更新車輛狀態 (Kinematic Model)
        # 注意：題目公式 phi' = phi + theta, x' = x + r*cos(phi')
        # 這意味著先轉向，再移動
        
        new_phi = phi + theta
        
        # 將角度轉為弧度以計算三角函數
        rad_new_phi = np.deg2rad(new_phi)
        
        new_x = x + r * np.cos(rad_new_phi)
        new_y = y + r * np.sin(rad_new_phi)
        
        # 更新
        x, y, phi = new_x, new_y, new_phi
        
        # 簡單的邊界檢查 (可選)
        if y > 100: break

    return np.array(trajectory)

class FuzzyGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Fuzzy Logic System")
        self.root.geometry("1000x600")
        self.root.configure(bg='#f0f0f0')
        
        self.controller = FuzzyCarController()
        self.trajectory = None
        
        # 創建主框架
        self.create_widgets()
        
    def create_widgets(self):
        # 主容器
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左側圖表區域
        chart_frame = tk.Frame(main_frame, bg='white', relief=tk.SUNKEN, bd=2)
        chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # 創建matplotlib圖表
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 右側數據顯示區域
        data_frame = tk.Frame(main_frame, bg='white', relief=tk.SUNKEN, bd=2)
        data_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        data_frame.config(width=330)
        data_frame.pack_propagate(False)
        
        # 數據標籤
        data_label = tk.Label(data_frame, text="Trajectory Data", font=('Arial', 12, 'bold'), 
                             bg='white', fg='#333333')
        data_label.pack(pady=(10, 5))
        
        # 數據文字框
        self.data_text = tk.Text(data_frame, width=35, height=25, 
                                font=('Courier', 9), bg='white', fg='black',
                                wrap=tk.WORD, state=tk.DISABLED)
        
        # 添加滾動條
        scrollbar = tk.Scrollbar(data_frame, orient=tk.VERTICAL, command=self.data_text.yview)
        self.data_text.config(yscrollcommand=scrollbar.set)
        
        # 使用grid來布局文字框和滾動條
        text_frame = tk.Frame(data_frame, bg='white')
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.data_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 底部控制面板
        control_frame = tk.Frame(self.root, bg='#e0e0e0', height=80)
        control_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))
        control_frame.pack_propagate(False)
        
        # 控制按鈕
        button_frame = tk.Frame(control_frame, bg='#e0e0e0')
        button_frame.pack(expand=True)
        
        # 參數輸入區域
        param_frame = tk.Frame(button_frame, bg='#e0e0e0')
        param_frame.pack(side=tk.LEFT, padx=20)
        
        # X座標輸入
        tk.Label(param_frame, text="Start X:", font=('Arial', 10), 
                bg='#e0e0e0').pack(side=tk.LEFT, padx=5)
        
        self.start_x_var = tk.StringVar(value="10")
        self.start_x_entry = tk.Entry(param_frame, textvariable=self.start_x_var, 
                                     width=6, font=('Arial', 10))
        self.start_x_entry.pack(side=tk.LEFT, padx=5)
        
        # Y座標輸入
        tk.Label(param_frame, text="Start Y:", font=('Arial', 10), 
                bg='#e0e0e0').pack(side=tk.LEFT, padx=(15, 5))
        
        self.start_y_var = tk.StringVar(value="30")
        self.start_y_entry = tk.Entry(param_frame, textvariable=self.start_y_var, 
                                     width=6, font=('Arial', 10))
        self.start_y_entry.pack(side=tk.LEFT, padx=5)
        
        # 角度輸入
        tk.Label(param_frame, text="Angle:", font=('Arial', 10), 
                bg='#e0e0e0').pack(side=tk.LEFT, padx=(15, 5))
        
        self.angle_var = tk.StringVar(value="15")
        self.angle_entry = tk.Entry(param_frame, textvariable=self.angle_var, 
                                   width=6, font=('Arial', 10))
        self.angle_entry.pack(side=tk.LEFT, padx=5)
        
        # 運行按鈕
        self.run_button = tk.Button(button_frame, text="RUN", 
                                   command=self.run_simulation,
                                   font=('Arial', 12, 'bold'),
                                   bg='#4CAF50', fg='white',
                                   width=8, height=2)
        self.run_button.pack(side=tk.LEFT, padx=20)
        
        # 清除按鈕
        clear_button = tk.Button(button_frame, text="CLEAR", 
                                command=self.clear_display,
                                font=('Arial', 12),
                                bg='#f44336', fg='white',
                                width=8, height=2)
        clear_button.pack(side=tk.LEFT, padx=10)
        
        # 初始化顯示
        self.initialize_display()
        
    def initialize_display(self):
        # 設置初始圖表
        self.ax.clear()
        self.ax.set_title('Fuzzy Logic Reverse Parking Simulation', fontsize=14, pad=20)
        self.ax.set_xlabel('X Position')
        self.ax.set_ylabel('Y Position')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 150)
        
        # 繪製目標線
        self.ax.axvline(x=50, color='red', linestyle='--', alpha=0.7, label='Target Center')
        self.ax.legend()
        
        self.canvas.draw()
        
    def run_simulation(self):
        # 在新線程中運行模擬以避免界面凍結
        self.run_button.config(state=tk.DISABLED, text="RUNNING...")
        threading.Thread(target=self._run_simulation_thread, daemon=True).start()
        
    def _run_simulation_thread(self):
        try:
            # 獲取參數
            start_x = float(self.start_x_var.get())
            start_y = float(self.start_y_var.get())
            angle = float(self.angle_var.get())
            
            # 運行模擬
            x, y, phi = start_x, start_y, angle
            r = 1.6
            trajectory = []
            steps = 150 # 增加最大步數以允許更多時間達到90度
            
            for t in range(steps):
                trajectory.append((x, y, phi))
                
                theta = self.controller.get_steering(x, phi)
                new_phi = phi + theta
                rad_new_phi = np.deg2rad(new_phi)
                new_x = x + r * np.cos(rad_new_phi)
                new_y = y + r * np.sin(rad_new_phi)
                
                x, y, phi = new_x, new_y, new_phi
                
                # 中止條件邏輯：
                # 1. 如果 y >= 90 且角度已達到90度（±1度），則停止
                # 2. 如果 y >= 90 但角度未達到90度，則繼續調整
                # 3. 如果 y < 90，則繼續前進
                # 4. 安全邊界：y > 150 或 y < 0 時停止
                # if y >= 90 and abs(phi - 90) <= 0.5:
                if y >= 90 and abs(phi - 90) <= 0.5:
                    break  # 到達目標位置且角度正確
                elif y > 150 or y < 0:
                    break  # 超出安全邊界
            
            self.trajectory = np.array(trajectory)
            
            # 在主線程中更新GUI
            self.root.after(0, self.update_display)
            
        except Exception as e:
            print(f"Simulation Error: {e}")
            # 顯示錯誤訊息給用戶
            import tkinter.messagebox as msgbox
            self.root.after(0, lambda: msgbox.showerror("Input Error", 
                f"Please enter valid numbers.\nStart X: 0-100\nStart Y: 0-150\nAngle: -90 to 270"))
            self.root.after(0, lambda: self.run_button.config(state=tk.NORMAL, text="RUN"))
    
    def update_display(self):
        if self.trajectory is None:
            return
            
        # 更新圖表
        self.ax.clear()
        
        # 繪製軌跡
        self.ax.plot(self.trajectory[:, 0], self.trajectory[:, 1], 
                    'b-o', markersize=3, linewidth=2, label='Vehicle Path')
        
        # 繪製目標線
        self.ax.axvline(x=50, color='red', linestyle='--', alpha=0.7, label='Target Center')
        
        # 標示起點和終點
        start_x, start_y = self.trajectory[0, 0], self.trajectory[0, 1]
        end_x, end_y = self.trajectory[-1, 0], self.trajectory[-1, 1]
        
        self.ax.plot(start_x, start_y, 'go', markersize=8, label='Start')
        self.ax.plot(end_x, end_y, 'ro', markersize=8, label='End')
        
        # 繪製起始車頭方向箭頭（倒車入庫時車頭方向與移動方向相反）
        start_phi = self.trajectory[0, 2]
        # 車頭方向 = 移動方向 + 180度
        head_direction_start = start_phi + 180
        arrow_len = 5
        self.ax.arrow(start_x, start_y, 
                     arrow_len * np.cos(np.deg2rad(head_direction_start)), 
                     arrow_len * np.sin(np.deg2rad(head_direction_start)), 
                     head_width=2, color='blue', alpha=0.8, linewidth=2)
        
        # 繪製最終車頭方向箭頭
        last_phi = self.trajectory[-1, 2]
        # 車頭方向 = 移動方向 + 180度
        head_direction_end = last_phi + 180
        self.ax.arrow(end_x, end_y, 
                     arrow_len * np.cos(np.deg2rad(head_direction_end)), 
                     arrow_len * np.sin(np.deg2rad(head_direction_end)), 
                     head_width=2, color='red', alpha=0.8, linewidth=2)
        
        self.ax.set_title('Fuzzy Logic Reverse Parking Simulation', fontsize=14, pad=20)
        self.ax.set_xlabel('X Position')
        self.ax.set_ylabel('Y Position')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 150)
        self.ax.legend()
        
        self.canvas.draw()
        
        # 更新數據顯示
        self.update_data_display()
        
        # 重新啟用按鈕
        self.run_button.config(state=tk.NORMAL, text="RUN")
    
    def update_data_display(self):
        if self.trajectory is None:
            return
            
        self.data_text.config(state=tk.NORMAL)
        self.data_text.delete(1.0, tk.END)
        
        # 格式化軌跡數據
        data_text = "Trajectory Points:\n"
        data_text += "=" * 30 + "\n"
        
        for i, (x, y, phi) in enumerate(self.trajectory):
            data_text += f"Pt {i+1:2d}: X={x:6.2f}, Y={y:6.2f}, Φ={phi:6.1f}°\n"
            
            # 每10個點添加一個分隔線
            if (i + 1) % 10 == 0 and i < len(self.trajectory) - 1:
                data_text += "-" * 30 + "\n"
        
        data_text += "=" * 30 + "\n"
        data_text += f"Total Points: {len(self.trajectory)}\n"
        data_text += f"Start: ({self.trajectory[0, 0]:.2f}, {self.trajectory[0, 1]:.2f})\n"
        data_text += f"End: ({self.trajectory[-1, 0]:.2f}, {self.trajectory[-1, 1]:.2f})\n"
        data_text += f"Final Angle: {self.trajectory[-1, 2]:.1f}°\n"
        
        # 檢查任務完成狀況
        final_angle = self.trajectory[-1, 2]
        final_y = self.trajectory[-1, 1]
        
        # 評估停車結果
        result_message = self._evaluate_parking_result(final_y, final_angle)
        data_text += result_message
        
        self.data_text.insert(1.0, data_text)
        self.data_text.config(state=tk.DISABLED)
    
    def _evaluate_parking_result(self, final_y, final_angle):
        """評估停車結果並返回相應的訊息"""
        # 停車成功的條件常量
        TARGET_Y = 90.0
        TARGET_ANGLE = 90.0
        ANGLE_TOLERANCE = 1.0
        
        angle_diff = abs(final_angle - TARGET_ANGLE)
        
        # 使用字典映射結果類型和對應的符號/顏色
        result_info = {
            'success': ('✓', 'Parking Successful!'),
            'position_ok': ('⚠', 'Position OK but Angle Wrong'),
            'not_reached': ('⚠', 'Not Reached Target Position')
        }
        
        # 判斷停車結果
        if final_y >= TARGET_Y:
            if angle_diff <= ANGLE_TOLERANCE:
                symbol, message = result_info['success']
            else:
                symbol, message = result_info['position_ok']
        else:
            symbol, message = result_info['not_reached']
        
        return f"{symbol} {message} (Y={final_y:.2f}, Angle Error: {angle_diff:.2f}°)\n"
    
    def clear_display(self):
        self.trajectory = None
        self.initialize_display()
        
        # 清除數據顯示
        self.data_text.config(state=tk.NORMAL)
        self.data_text.delete(1.0, tk.END)
        self.data_text.insert(1.0, "Click 'RUN' to start simulation...")
        self.data_text.config(state=tk.DISABLED)

# 執行GUI應用程式
if __name__ == "__main__":
    root = tk.Tk()
    app = FuzzyGUI(root)
    root.mainloop()