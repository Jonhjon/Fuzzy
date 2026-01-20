"""
測試結果分析腳本
讀取批量測試結果並生成詳細分析報告
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

# 設置中文字型
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_latest_results():
    """載入最新的測試結果"""
    files = [f for f in os.listdir('.') if f.startswith('fuzzy_test_results_') and f.endswith('.csv')]
    if not files:
        print("找不到測試結果檔案！")
        return None
    
    latest_file = max(files)
    print(f"載入測試結果: {latest_file}")
    
    try:
        df = pd.read_csv(latest_file, encoding='utf-8-sig')
        
        # 檢查必要的欄位
        required_columns = ['start_x', 'start_angle', 'final_x', 'final_y', 'final_angle', 'status']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"警告：缺少欄位 {missing_columns}")
            return None
        
        # 如果沒有success欄位，根據status計算
        if 'success' not in df.columns:
            print("添加 success 欄位...")
            df['success'] = df['status'] == 'SUCCESS'
        
        # 如果沒有angle_error欄位，計算角度誤差
        if 'angle_error' not in df.columns:
            print("添加 angle_error 欄位...")
            df['angle_error'] = abs(df['final_angle'] - 90)
        
        # 如果沒有position_reached欄位，計算位置達成狀況
        if 'position_reached' not in df.columns:
            print("添加 position_reached 欄位...")
            df['position_reached'] = df['final_y'] >= 90
        
        print(f"檔案欄位: {list(df.columns)}")
        return df, latest_file
        
    except Exception as e:
        print(f"讀取檔案錯誤: {e}")
        return None


def analyze_results(df):
    """分析測試結果"""
    print("\n" + "="*60)
    print("詳細結果分析")
    print("="*60)
    
    total_tests = len(df)
    
    # 確保success欄位是布林類型
    if df['success'].dtype == 'object':
        df['success'] = df['success'].map({'True': True, 'False': False, True: True, False: False})
    
    successful_tests = len(df[df['success'] == True])
    success_rate = (successful_tests / total_tests) * 100
    
    print(f"總測試數: {total_tests}")
    print(f"成功數: {successful_tests}")
    print(f"成功率: {success_rate:.2f}%")
    
    # 按狀態分析
    if 'status' in df.columns:
        status_counts = df['status'].value_counts()
        print(f"\n狀態分析:")
        for status, count in status_counts.items():
            percentage = (count / total_tests) * 100
            print(f"  {status}: {count} ({percentage:.1f}%)")
    else:
        print("\n狀態分析: 無status欄位")
    
    # 成功結果的統計
    if successful_tests > 0:
        successful_df = df[df['success'] == True]
        
        print(f"\n成功案例統計:")
        if 'steps' in df.columns:
            print(f"  平均步數: {successful_df['steps'].mean():.1f}")
            print(f"  最小步數: {successful_df['steps'].min()}")
            print(f"  最大步數: {successful_df['steps'].max()}")
        
        if 'angle_error' in df.columns:
            print(f"  平均角度誤差: {successful_df['angle_error'].mean():.3f}°")
            print(f"  最小角度誤差: {successful_df['angle_error'].min():.3f}°")
        
        # X位置成功率分析
        x_success_rate = df.groupby('start_x')['success'].agg(['count', 'sum', 'mean']).round(3)
        x_success_rate.columns = ['總測試數', '成功數', '成功率']
        x_success_rate['成功率'] = x_success_rate['成功率'] * 100
        
        print(f"\nX位置成功率分析 (前10名):")
        top_x = x_success_rate.nlargest(10, '成功率')
        for idx, row in top_x.iterrows():
            print(f"  X={idx:2d}: {row['成功率']:5.1f}% ({int(row['成功數'])}/{int(row['總測試數'])})")
        
        # 角度成功率分析
        angle_success_rate = df.groupby('start_angle')['success'].agg(['count', 'sum', 'mean']).round(3)
        angle_success_rate.columns = ['總測試數', '成功數', '成功率']
        angle_success_rate['成功率'] = angle_success_rate['成功率'] * 100
        
        print(f"\n角度成功率分析 (前10名):")
        top_angles = angle_success_rate.nlargest(10, '成功率')
        for idx, row in top_angles.iterrows():
            print(f"  {idx:3d}°: {row['成功率']:5.1f}% ({int(row['成功數'])}/{int(row['總測試數'])})")
    
    return df


def create_visualizations(df, filename):
    """創建視覺化圖表"""
    print("\n生成視覺化圖表...")
    
    # 創建圖表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Fuzzy Logic Reverse Parking Test Results', fontsize=16)
    
    # 1. 成功率熱力圖 (X位置 vs 角度)
    pivot_success = df.pivot_table(values='success', index='start_angle', columns='start_x', aggfunc='mean')
    im1 = axes[0, 0].imshow(pivot_success.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    axes[0, 0].set_title('Success Rate Heatmap')
    axes[0, 0].set_xlabel('Start X Position')
    axes[0, 0].set_ylabel('Start Angle (degrees)')
    
    # 設置刻度
    x_ticks = range(0, len(pivot_success.columns), 4)
    y_ticks = range(0, len(pivot_success.index), 6)
    axes[0, 0].set_xticks(x_ticks)
    axes[0, 0].set_xticklabels([pivot_success.columns[i] for i in x_ticks])
    axes[0, 0].set_yticks(y_ticks)
    axes[0, 0].set_yticklabels([pivot_success.index[i] for i in y_ticks])
    
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. X位置成功率
    x_success = df.groupby('start_x')['success'].mean() * 100
    axes[0, 1].bar(x_success.index, x_success.values, alpha=0.7, color='skyblue')
    axes[0, 1].set_title('Success Rate by Start X Position')
    axes[0, 1].set_xlabel('Start X Position')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 角度成功率
    angle_success = df.groupby('start_angle')['success'].mean() * 100
    axes[1, 0].bar(angle_success.index, angle_success.values, alpha=0.7, color='lightcoral')
    axes[1, 0].set_title('Success Rate by Start Angle')
    axes[1, 0].set_xlabel('Start Angle (degrees)')
    axes[1, 0].set_ylabel('Success Rate (%)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 狀態分布
    status_counts = df['status'].value_counts()
    colors = {'SUCCESS': 'green', 'ANGLE_ERROR': 'orange', 'POSITION_ERROR': 'red', 'FAILED': 'gray'}
    status_colors = [colors.get(status, 'blue') for status in status_counts.index]
    
    axes[1, 1].pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%', 
                   colors=status_colors, startangle=90)
    axes[1, 1].set_title('Test Result Distribution')
    
    plt.tight_layout()
    
    # 保存圖表
    chart_filename = filename.replace('.csv', '_analysis.png')
    plt.savefig(chart_filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"圖表已保存到: {chart_filename}")


def generate_best_parameters_report(df):
    """生成最佳參數報告"""
    print("\n" + "="*60)
    print("最佳參數推薦")
    print("="*60)
    
    # 確保success欄位是布林類型
    if df['success'].dtype == 'object':
        df['success'] = df['success'].map({'True': True, 'False': False, True: True, False: False})
    
    successful_df = df[df['success'] == True]
    
    if len(successful_df) == 0:
        print("沒有成功的案例可供分析")
        return
    
    # 找出最佳組合 (角度誤差最小)
    if 'angle_error' in df.columns:
        best_combo = successful_df.loc[successful_df['angle_error'].idxmin()]
        print(f"最佳組合 (最小角度誤差):")
        print(f"  起始X: {best_combo['start_x']}")
        print(f"  起始角度: {best_combo['start_angle']}°")
        print(f"  角度誤差: {best_combo['angle_error']:.4f}°")
        if 'steps' in df.columns:
            print(f"  使用步數: {best_combo['steps']}")
    else:
        print("無角度誤差資料，無法分析最佳組合")
    
    # 最穩定的X位置 (成功率最高)
    x_stability = df.groupby('start_x')['success'].agg(['mean', 'count'])
    x_stability = x_stability[x_stability['count'] > 5]  # 至少測試5次以上
    
    if len(x_stability) > 0:
        best_x = x_stability.loc[x_stability['mean'].idxmax()]
        best_x_pos = x_stability['mean'].idxmax()
        
        print(f"\n最穩定的X位置:")
        print(f"  X位置: {best_x_pos}")
        print(f"  成功率: {best_x['mean']*100:.1f}%")
        print(f"  測試次數: {int(best_x['count'])}")
    else:
        print(f"\n無足夠的X位置測試資料")
    
    # 最穩定的角度
    angle_stability = df.groupby('start_angle')['success'].agg(['mean', 'count'])
    angle_stability = angle_stability[angle_stability['count'] > 3]  # 至少測試3次以上
    
    if len(angle_stability) > 0:
        best_angle = angle_stability.loc[angle_stability['mean'].idxmax()]
        best_angle_val = angle_stability['mean'].idxmax()
        
        print(f"\n最穩定的起始角度:")
        print(f"  角度: {best_angle_val}°")
        print(f"  成功率: {best_angle['mean']*100:.1f}%")
        print(f"  測試次數: {int(best_angle['count'])}")
        
        # 推薦參數範圍
        high_success_x = x_stability[x_stability['mean'] > 0.5].index.tolist() if len(x_stability) > 0 else []
        high_success_angles = angle_stability[angle_stability['mean'] > 0.5].index.tolist()
        
        if high_success_x and high_success_angles:
            print(f"\n推薦參數範圍 (成功率>50%):")
            print(f"  X位置: {min(high_success_x)} - {max(high_success_x)}")
            print(f"  角度: {min(high_success_angles)}° - {max(high_success_angles)}°")
    else:
        print(f"\n無足夠的角度測試資料")


def main():
    """主函數"""
    print("模糊邏輯測試結果分析工具")
    print("="*60)
    
    # 載入數據
    result = load_latest_results()
    if result is None:
        return
    
    df, filename = result
    
    # 基本分析
    df = analyze_results(df)
    
    # 生成視覺化
    try:
        create_visualizations(df, filename)
    except Exception as e:
        print(f"生成圖表時發生錯誤: {e}")
    
    # 生成最佳參數報告
    generate_best_parameters_report(df)
    
    # 保存分析報告
    report_filename = filename.replace('.csv', '_analysis_report.txt')
    
    print(f"\n分析完成！")
    print(f"原始數據: {filename}")
    print(f"分析報告: {report_filename}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程式執行錯誤: {e}")
        import traceback
        traceback.print_exc()