import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager
import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# 設置中文字型
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

R =1.2
class FuzzyCarController:
    def __init__(self):
        # 使用scikit-fuzzy建立模糊控制系統
        self._setup_fuzzy_system()
        
    def _setup_fuzzy_system(self):
        """建立scikit-fuzzy模糊控制系統"""
        
        # 1. 定義輸入和輸出變數
        # 位置 x (0-100)
        self.x_pos = ctrl.Antecedent(np.arange(0, 101, 1), 'x_position')
        # 角度 phi (-90 to 270)  
        self.phi_angle = ctrl.Antecedent(np.arange(-90, 271, 1), 'phi_angle')
        # 轉向角 theta (-30 to 30)
        self.theta_steering = ctrl.Consequent(np.arange(-30, 31, 1), 'theta_steering')
        
        # 2. 定義隸屬度函數
        # X位置的隸屬度函數
        self.x_pos['LE'] = fuzz.trapmf(self.x_pos.universe, [-10, 0, 10, 35])    # Left
        self.x_pos['LC'] = fuzz.trimf(self.x_pos.universe, [30, 40, 50])         # Left Center
        self.x_pos['CE'] = fuzz.trimf(self.x_pos.universe, [45, 50, 55])         # Center
        self.x_pos['RC'] = fuzz.trimf(self.x_pos.universe, [50, 60, 70])         # Right Center
        self.x_pos['RI'] = fuzz.trapmf(self.x_pos.universe, [65, 90, 100, 110])  # Right
        
        # 角度phi的隸屬度函數
        self.phi_angle['RB'] = fuzz.trimf(self.phi_angle.universe, [-90, -37.5, 15])   # Right Below
        self.phi_angle['RU'] = fuzz.trimf(self.phi_angle.universe, [-15, 15, 45])           # Right Upper
        self.phi_angle['RV'] = fuzz.trimf(self.phi_angle.universe, [30, 60, 90])            # Right Vertical
        self.phi_angle['VE'] = fuzz.trimf(self.phi_angle.universe, [80, 90, 100])           # Vertical
        self.phi_angle['LV'] = fuzz.trimf(self.phi_angle.universe, [90, 120, 150])         # Left Vertical
        self.phi_angle['LU'] = fuzz.trimf(self.phi_angle.universe, [130, 160, 190])         # Left Upper
        self.phi_angle['LB'] = fuzz.trimf(self.phi_angle.universe, [165, 217.5, 270])   # Left Below
        
        # 轉向角theta的隸屬度函數
        self.theta_steering['NB'] = fuzz.trimf(self.theta_steering.universe, [-45, -30, -15])    # Negative Big
        self.theta_steering['NM'] = fuzz.trimf(self.theta_steering.universe, [-22.5, -15, -7.5])   # Negative Medium
        self.theta_steering['NS'] = fuzz.trimf(self.theta_steering.universe, [-12.5, -6.25, 0])       # Negative Small
        self.theta_steering['ZE'] = fuzz.trimf(self.theta_steering.universe, [-7.5, 0, 7.5])       # Zero
        self.theta_steering['PS'] = fuzz.trimf(self.theta_steering.universe, [0, 7.5, 12.5])         # Positive Small
        self.theta_steering['PM'] = fuzz.trimf(self.theta_steering.universe, [7.5, 15, 22.5])      # Positive Medium
        self.theta_steering['PB'] = fuzz.trimf(self.theta_steering.universe, [15, 30, 45])       # Positive Big
        
        # 3. 定義模糊規則
        self._define_rules()
        
        # 4. 建立控制系統
        self.parking_ctrl = ctrl.ControlSystem(self.rules)
        self.parking_sim = ctrl.ControlSystemSimulation(self.parking_ctrl)
        
    def _define_rules(self):
        """定義模糊推理規則"""
        self.rules = []
        
        # 建立規則表 (Rows: Phi, Cols: X)
        rule_matrix = [
            # LE    LC    CE    RC    RI
            ['PS', 'PM', 'PM', 'PB', 'PB'], # RB
            ['NS', 'PS', 'PM', 'PB', 'PB'], # RU
            ['NM', 'NS', 'PS', 'PM', 'PB'], # RV
            ['NM', 'NM', 'ZE', 'PM', 'PM'], # VE
            ['NB', 'NM', 'NS', 'PS', 'PM'], # LV
            ['NB', 'NB', 'NM', 'NS', 'PS'], # LU
            ['NB', 'NB', 'NM', 'NM', 'NS']  # LB
        ]
        
        phi_labels = ['RB', 'RU', 'RV', 'VE', 'LV', 'LU', 'LB']
        x_labels = ['LE', 'LC', 'CE', 'RC', 'RI']
        
        # 創建規則
        for i, phi_label in enumerate(phi_labels):
            for j, x_label in enumerate(x_labels):
                output_label = rule_matrix[i][j]
                rule = ctrl.Rule(
                    self.phi_angle[phi_label] & self.x_pos[x_label],
                    self.theta_steering[output_label]
                )
                self.rules.append(rule)

    def get_steering(self, x_val, phi_val):
        """
        使用scikit-fuzzy獲取轉向角
        """
        if phi_val >= 270:
            phi_val -= 360
        if phi_val <= -90:
            phi_val +=360    
        try:
            # 設定輸入值
            self.parking_sim.input['x_position'] = x_val
            self.parking_sim.input['phi_angle'] = phi_val
            
            # 計算模糊推理
            self.parking_sim.compute()
            
            # 返回輸出結果
            return self.parking_sim.output['theta_steering']
        except Exception as e:
            print(f"Fuzzy inference error: {e}")
            return 0.0

def run_simulation():
    # 初始化控制器
    controller = FuzzyCarController()
    
    # 初始狀態 (根據題目範例軌跡推測)
    # 範例顯示 "Axis 10 Angle 15"，故設 x=10, phi=15
    # y 初始約 30
    x, y, phi = 10.0, 30.0, 15.0
    
    # 步長 r (根據軌跡點距離計算約為 1.6)
    r = R
    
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
        self.root.title("Fuzzy Logic System (scikit-fuzzy)")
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
        self.ax.set_title('Fuzzy Logic Reverse Parking Simulation (scikit-fuzzy)', fontsize=14, pad=20)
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
            r = R
            trajectory = []
            steps = 300 # 增加最大步數以允許更多時間達到90度和角度調整
            
            for t in range(steps):
                trajectory.append((x, y, phi))
                
                theta = self.controller.get_steering(x, phi)
                new_phi = phi + theta
                rad_new_phi = np.deg2rad(new_phi)
                new_x = x + r * np.cos(rad_new_phi)
                new_y = y + r * np.sin(rad_new_phi)
                
                x, y, phi = new_x, new_y, new_phi
                
                # 中止條件邏輯：
                # 1. 只有當 y >= 90 且角度在90度±1度範圍內才成功停止
                # 2. 安全邊界：防止無限循環
                if y >= 90 and abs(phi - 90) <= 0.99:
                    trajectory.append((x, y, phi))
                    break  # 成功：到達目標位置且角度正確
                # elif y > 200 or y < -10 or x > 150 or x < -50:
                #     break  # 安全邊界：超出合理範圍
                # elif t > steps - 10:  # 接近最大步數時檢查
                #     if y >= 90:  # 至少到達位置
                #         break  # 位置OK但可能角度不對
            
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
        
        self.ax.set_title('Fuzzy Logic Reverse Parking Simulation (scikit-fuzzy)', fontsize=14, pad=20)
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
        data_text = "Trajectory Points (scikit-fuzzy):\n"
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