"""
模糊邏輯倒車入庫批量測試腳本 (使用scikit-fuzzy)
測試所有角度和X位置組合，並將結果保存到CSV檔案
"""

import numpy as np
import csv
import os
from datetime import datetime
from main import FuzzyCarController


def run_single_simulation(controller, start_x, angle):
    """
    運行單次模擬
    
    參數:
    - controller: 模糊控制器實例
    - start_x: 起始X座標
    - angle: 起始角度
    
    返回:
    - 測試結果字典
    """
    # 初始狀態
    x, y, phi = float(start_x), 30.0, float(angle)
    r = 1.2  # 步長
    trajectory = []
    steps = 300  # 最大步數
    
    # 運行模擬
    for t in range(steps):
        trajectory.append((x, y, phi))
        
        # 獲取轉向角
        theta = controller.get_steering(x, phi)
        new_phi = phi + theta
        
        # 更新位置
        rad_new_phi = np.deg2rad(new_phi)
        new_x = x + r * np.cos(rad_new_phi)
        new_y = y + r * np.sin(rad_new_phi)
        
        x, y, phi = new_x, new_y, new_phi
        
        # 中止條件邏輯：
        # 1. 如果 y >= 90 且角度已達到90度（±1度），則停止
        # 2. 如果 y >= 90 但角度未達到90度，則繼續調整
        # 3. 如果 y < 90，則繼續前進
        # 4. 安全邊界：y > 100 或 y < 0 時停止
        if y >= 90 and abs(phi - 90) <= 1.0:
            break  # 到達目標位置且角度正確
        elif y > 100 or y < 0:
            break  # 超出安全邊界
    
    # 評估結果
    final_angle_error = abs(phi - 90)
    position_reached = y >= 90
    success = position_reached and final_angle_error <= 1.0
    
    # 分類狀態
    if success:
        status = "SUCCESS"
    elif position_reached and final_angle_error > 1.0:
        status = "ANGLE_ERROR"
    elif not position_reached:
        status = "POSITION_ERROR"
    else:
        status = "FAILED"
    
    return {
        'start_x': start_x,
        'start_angle': angle,
        'final_x': round(x, 2),
        'final_y': round(y, 2),
        'final_angle': round(phi, 2),
        'steps': len(trajectory),
        'success': success,
        'angle_error': round(final_angle_error, 2),
        'position_reached': position_reached,
        'status': status,
        'trajectory': trajectory
    }


def run_batch_test():
    """運行批量測試"""
    print("開始批量測試 (使用scikit-fuzzy)...")
    print("=" * 50)
    
    # 初始化控制器
    controller = FuzzyCarController()
    
    # 設定測試範圍
    x_positions = range(0, 101, 5)  # 0, 5, 10, ..., 100
    angles = range(-90, 271, 5)    # -90, -80, -70, ..., 260, 270
    
    total_tests = len(x_positions) * len(angles)
    current_test = 0
    
    results = []
    success_count = 0
    angle_error_count = 0
    position_error_count = 0
    failed_count = 0
    
    # 運行所有測試組合
    for x in x_positions:
        for angle in angles:
            current_test += 1
            
            # 顯示進度
            if current_test % 100 == 0 or current_test == total_tests:
                progress = (current_test / total_tests) * 100
                print(f"進度: {current_test}/{total_tests} ({progress:.1f}%)")
            
            # 運行模擬
            result = run_single_simulation(controller, x, angle)
            results.append(result)
            
            # 統計結果
            if result['status'] == 'SUCCESS':
                success_count += 1
            elif result['status'] == 'ANGLE_ERROR':
                angle_error_count += 1
            elif result['status'] == 'POSITION_ERROR':
                position_error_count += 1
            else:
                failed_count += 1
    
    # 計算統計信息
    total_tests = len(results)
    success_rate = (success_count / total_tests) * 100
    
    # 顯示統計結果
    print("\n" + "=" * 50)
    print("測試結果統計 (scikit-fuzzy版本):")
    print(f"總測試數: {total_tests}")
    print(f"成功: {success_count} ({success_rate:.2f}%)")
    print(f"角度錯誤: {angle_error_count} ({(angle_error_count/total_tests)*100:.2f}%)")
    print(f"位置錯誤: {position_error_count} ({(position_error_count/total_tests)*100:.2f}%)")
    print(f"失敗: {failed_count} ({(failed_count/total_tests)*100:.2f}%)")
    
    # 生成帶時間戳的檔案名稱
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"fuzzy_test_results_skfuzzy_{timestamp}.csv"
    success_matrix_filename = f"fuzzy_test_results_skfuzzy_{timestamp}_success_matrix.csv"
    
    # 將結果寫入CSV文件
    with open(csv_filename, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        
        # 寫入標題行
        writer.writerow([
            'start_x', 'start_angle', 'final_x', 'final_y', 'final_angle',
            'steps', 'success', 'angle_error', 'position_reached', 'status'
        ])
        
        # 寫入數據
        for result in results:
            writer.writerow([
                result['start_x'], result['start_angle'], result['final_x'],
                result['final_y'], result['final_angle'], result['steps'],
                result['success'], result['angle_error'], result['position_reached'],
                result['status']
            ])
    
    # 創建成功矩陣 (X位置 vs 角度)
    create_success_matrix(results, success_matrix_filename, x_positions, angles)
    
    print(f"\n結果已儲存至: {csv_filename}")
    print(f"成功矩陣已儲存至: {success_matrix_filename}")
    
    return results, csv_filename, success_matrix_filename


def create_success_matrix(results, filename, x_positions, angles):
    """創建並保存成功矩陣"""
    # 創建矩陣
    matrix = {}
    for result in results:
        x = result['start_x']
        angle = result['start_angle']
        success = 1 if result['success'] else 0
        matrix[(x, angle)] = success
    
    # 寫入CSV
    with open(filename, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        
        # 寫入標題行 (角度)
        header = ['X\\Angle'] + list(angles)
        writer.writerow(header)
        
        # 寫入每一行 (X位置)
        for x in x_positions:
            row = [x]
            for angle in angles:
                success = matrix.get((x, angle), 0)
                row.append(success)
            writer.writerow(row)


if __name__ == "__main__":
    try:
        results, csv_file, matrix_file = run_batch_test()
        print("\n批量測試完成!")
    except Exception as e:
        print(f"測試過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()