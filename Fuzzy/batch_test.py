"""
模糊邏輯倒車入庫批量測試腳本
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
    print("開始批量測試...")
    print("=" * 50)
    
    # 初始化控制器
    controller = FuzzyCarController()
    
    # 設定測試範圍
    x_positions = range(0, 101, 5)  # 0, 5, 10, ..., 100
    angles = range(-90, 271, 5)    # -90, -80, -70, ..., 260, 270
    
    total_tests = len(x_positions) * len(angles)
    current_test = 0
    
    print(f"測試範圍:")
    print(f"  X位置: {min(x_positions)}-{max(x_positions)}, 步長 5")
    print(f"  角度: {min(angles)}°-{max(angles)}°, 步長 10")
    print(f"  總測試數: {total_tests}")
    print("=" * 50)
    
    # 儲存結果
    results = []
    successful_results = []
    
    # 執行測試
    for start_x in x_positions:
        for angle in angles:
            current_test += 1
            progress = (current_test / total_tests) * 100
            
            # 顯示進度
            if current_test % 50 == 0 or current_test == 1:
                print(f"進度: {current_test}/{total_tests} ({progress:.1f}%) - X={start_x}, Angle={angle}")
            
            # 運行單次測試
            result = run_single_simulation(controller, start_x, angle)
            results.append(result)
            
            # 如果成功，加入成功列表
            if result['success']:
                successful_results.append(result)
    
    print("=" * 50)
    print("測試完成，正在保存結果...")
    
    # 創建結果檔案
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"fuzzy_test_results_{timestamp}.csv"
    filepath = os.path.join(os.path.dirname(__file__), filename)
    
    # 保存詳細結果到CSV檔案
    with open(filepath, 'w', newline='', encoding='utf-8-sig') as csvfile:
        fieldnames = ['start_x', 'start_angle', 'final_x', 'final_y', 'final_angle', 
                     'steps', 'success', 'angle_error', 'position_reached', 'status']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            # 移除trajectory欄位以節省空間
            csv_result = {k: v for k, v in result.items() if k != 'trajectory'}
            writer.writerow(csv_result)
    
    # 生成摘要報告
    success_count = len(successful_results)
    success_rate = (success_count / total_tests) * 100
    
    print("\n" + "=" * 50)
    print("批量測試結果摘要")
    print("=" * 50)
    print(f"總測試數: {total_tests}")
    print(f"成功次數: {success_count}")
    print(f"成功率: {success_rate:.2f}%")
    print(f"失敗次數: {total_tests - success_count}")
    
    # 分析失敗原因
    angle_errors = sum(1 for r in results if r['status'] == 'ANGLE_ERROR')
    position_errors = sum(1 for r in results if r['status'] == 'POSITION_ERROR')
    other_failures = sum(1 for r in results if r['status'] == 'FAILED')
    
    print(f"\n失敗分析:")
    print(f"  角度錯誤: {angle_errors} ({angle_errors/total_tests*100:.1f}%)")
    print(f"  位置錯誤: {position_errors} ({position_errors/total_tests*100:.1f}%)")
    print(f"  其他失敗: {other_failures} ({other_failures/total_tests*100:.1f}%)")
    
    if successful_results:
        # 找出最佳結果
        best_result = min(successful_results, key=lambda x: x['angle_error'])
        print(f"\n最佳結果:")
        print(f"  起始X: {best_result['start_x']}")
        print(f"  起始角度: {best_result['start_angle']}°")
        print(f"  最終位置: ({best_result['final_x']:.2f}, {best_result['final_y']:.2f})")
        print(f"  最終角度: {best_result['final_angle']:.2f}°")
        print(f"  角度誤差: {best_result['angle_error']:.2f}°")
        print(f"  步數: {best_result['steps']}")
        
        # 統計成功的X位置範圍
        successful_x_positions = [r['start_x'] for r in successful_results]
        successful_angles = [r['start_angle'] for r in successful_results]
        
        print(f"\n成功參數分析:")
        print(f"  X位置範圍: {min(successful_x_positions)} - {max(successful_x_positions)}")
        print(f"  角度範圍: {min(successful_angles)}° - {max(successful_angles)}°")
        
        # 最常成功的參數
        from collections import Counter
        x_counter = Counter(successful_x_positions)
        angle_counter = Counter(successful_angles)
        
        most_successful_x = x_counter.most_common(3)
        most_successful_angles = angle_counter.most_common(3)
        
        print(f"\n最常成功的X位置:")
        for x, count in most_successful_x:
            print(f"  X={x}: {count}次 ({count/len(successful_angles)*100:.1f}%)")
            
        print(f"\n最常成功的角度:")
        for angle, count in most_successful_angles:
            print(f"  {angle}°: {count}次 ({count/len(successful_x_positions)*100:.1f}%)")
    
    print(f"\n詳細結果已保存到: {filename}")
    print("=" * 50)
    
    return results, successful_results


def generate_success_map():
    """生成成功率熱力圖數據"""
    print("生成成功率分析...")
    
    # 讀取最新的測試結果
    files = [f for f in os.listdir('.') if f.startswith('fuzzy_test_results_') and f.endswith('.csv')]
    if not files:
        print("找不到測試結果檔案！")
        return
    
    latest_file = max(files)
    print(f"讀取檔案: {latest_file}")
    
    # 創建成功率矩陣
    x_positions = list(range(0, 101, 5))
    angles = list(range(-90, 271, 10))
    
    success_matrix = np.zeros((len(angles), len(x_positions)))
    
    # 讀取結果
    with open(latest_file, 'r', encoding='utf-8-sig') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            start_x = int(row['start_x'])
            start_angle = int(row['start_angle'])
            success = row['success'] == 'True'
            
            x_idx = x_positions.index(start_x)
            angle_idx = angles.index(start_angle)
            success_matrix[angle_idx, x_idx] = 1 if success else 0
    
    # 保存成功率矩陣
    matrix_filename = latest_file.replace('.csv', '_success_matrix.csv')
    np.savetxt(matrix_filename, success_matrix, delimiter=',', fmt='%d')
    
    print(f"成功率矩陣已保存到: {matrix_filename}")
    print("矩陣說明: 行=角度(-90°-270°), 列=X位置(0-100), 1=成功, 0=失敗")


if __name__ == "__main__":
    print("模糊邏輯倒車入庫批量測試")
    print("作者: AI Assistant")
    print("日期:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print()
    
    try:
        # 運行批量測試
        all_results, successful_results = run_batch_test()
        
        # 生成成功率矩陣
        generate_success_map()
        
        print("\n測試完成！")
        
    except KeyboardInterrupt:
        print("\n\n測試被用戶中斷")
    except Exception as e:
        print(f"\n測試過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()