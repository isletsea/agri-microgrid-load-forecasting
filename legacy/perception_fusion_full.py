import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import requests
import json
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class SoilMoistureSensor:
    """土壤墒情传感器 - 15分钟采样间隔"""
    def __init__(self, sensor_id: str, location: str):
        self.sensor_id = sensor_id
        self.location = location
        self.data_history = []
        self.sampling_interval = 15  # 15分钟采样一次
        
    def collect_data(self, timestamp: datetime) -> Dict:
        """采集土壤墒情数据"""
        # 模拟土壤含水量的缓慢变化（15分钟间隔）
        hour = timestamp.hour
        minute = timestamp.minute
        
        # 基础含水量 + 小时级变化 + 分钟级微小波动
        base_moisture = 0.3 + 0.05 * np.sin((hour - 6) * np.pi / 12)
        minute_fluctuation = 0.01 * np.sin(minute * np.pi / 7.5)
        moisture_content = base_moisture + minute_fluctuation + np.random.normal(0, 0.015)
        
        # 确保在物理范围内
        moisture_content = np.clip(moisture_content, 0.15, 0.45)
        
        return {
            'timestamp': timestamp,
            'sensor_id': self.sensor_id,
            'location': self.location,
            'soil_moisture_theta': moisture_content,  # 土壤体积含水量
            'unit': 'm³/m³',
            'sampling_rate': f'{self.sampling_interval}min'
        }

class MicroWeatherSensor:
    """微气象传感器 - 5分钟采样间隔"""
    def __init__(self, sensor_id: str, location: str):
        self.sensor_id = sensor_id
        self.location = location
        self.data_history = []
        self.sampling_interval = 5  # 5分钟采样一次
        
    def collect_data(self, timestamp: datetime) -> Dict:
        """采集微气象数据，包括太阳总辐照度GHI(t_k)、温度、湿度等"""
        # 模拟光照数据（5分钟间隔，变化较快）
        hour = timestamp.hour
        minute = timestamp.minute
        
        if 6 <= hour <= 18:  # 白天
            base_ghi = 800 * np.sin((hour - 6) * np.pi / 12)
            # 添加云层快速变化影响（5分钟级别）
            cloud_factor = 0.7 + 0.3 * np.sin(minute * np.pi / 2.5)
            ghi = base_ghi * cloud_factor + np.random.normal(0, 30)
        else:  # 夜晚
            ghi = np.random.normal(0, 5)
            
        ghi = max(0, ghi)
        
        # 温度数据（相对稳定，5分钟变化较小）
        temp_base = 25 + 5 * np.sin((hour - 6) * np.pi / 12)
        minute_temp_change = 0.5 * np.sin(minute * np.pi / 6)
        temperature = temp_base + minute_temp_change + np.random.normal(0, 1)
        
        # 湿度数据
        humidity = 60 + 20 * np.sin((hour + 6) * np.pi / 12) + np.random.normal(0, 3)
        humidity = np.clip(humidity, 20, 95)
        
        return {
            'timestamp': timestamp,
            'sensor_id': self.sensor_id,
            'location': self.location,
            'solar_irradiance_ghi': max(0, ghi),  # 太阳总辐照度 W/m²
            'temperature': temperature,  # 温度 °C
            'humidity': humidity,  # 湿度 %
            'units': {'ghi': 'W/m²', 'temp': '°C', 'humidity': '%'},
            'sampling_rate': f'{self.sampling_interval}min'
        }

class SmartMeter:
    """智能电表 - 1分钟采样间隔"""
    def __init__(self, meter_id: str, pump_id: str):
        self.meter_id = meter_id
        self.pump_id = pump_id
        self.data_history = []
        self.sampling_interval = 1  # 1分钟采样一次
        
    def collect_data(self, timestamp: datetime) -> Dict:
        """采集水泵功率数据 P_pump(t_k)"""
        # 模拟水泵功率消耗（1分钟间隔，实时监控）
        hour = timestamp.hour
        minute = timestamp.minute
        
        if 6 <= hour <= 10 or 16 <= hour <= 20:  # 灌溉时段
            # 基础功率 + 分钟级波动 + 随机噪声
            base_power = 5.5
            # 模拟水泵启停和负载变化
            minute_cycle = 0.8 * np.sin(minute * np.pi / 15) + 0.2 * np.sin(minute * np.pi / 3)
            power_consumption = base_power + minute_cycle + np.random.normal(0, 0.15)
        else:  # 非灌溉时段
            base_power = 0.5
            # 待机状态的微小波动
            standby_fluctuation = 0.1 * np.sin(minute * np.pi / 5)
            power_consumption = base_power + standby_fluctuation + np.random.normal(0, 0.03)
            
        power_consumption = max(0, power_consumption)
        
        return {
            'timestamp': timestamp,
            'meter_id': self.meter_id,
            'pump_id': self.pump_id,
            'pump_power_P': power_consumption,  # 水泵功率 kW
            'unit': 'kW',
            'sampling_rate': f'{self.sampling_interval}min'
        }

class ExternalDataInterface:
    """外部数据接口 - 60分钟采样间隔"""
    def __init__(self):
        self.weather_api_key = "demo_key"  # 实际应用中需要真实API密钥
        self.price_api_key = "demo_key"
        self.sampling_interval = 60  # 60分钟采样一次
        
    def get_weather_forecast(self, timestamp: datetime, days_ahead: int = 7) -> List[Dict]:
        """获取中短期天气预报"""
        # 模拟天气预报数据（60分钟间隔）
        forecast_data = []
        for day in range(days_ahead):
            for hour in range(0, 24, 1):  # 每小时一次预报
                future_time = timestamp + timedelta(days=day, hours=hour)
                
                # 模拟预报数据（变化较慢）
                temp = 20 + 10 * np.sin((hour - 6) * np.pi / 12) + np.random.normal(0, 2)
                humidity = 60 + 20 * np.cos(hour * np.pi / 12) + np.random.normal(0, 5)
                precipitation = np.random.exponential(0.5) if np.random.random() < 0.3 else 0
                
                forecast_data.append({
                    'timestamp': future_time,
                    'forecast_temperature': temp,
                    'forecast_humidity': np.clip(humidity, 20, 95),
                    'forecast_precipitation': precipitation,
                    'source': 'weather_api',
                    'sampling_rate': f'{self.sampling_interval}min'
                })
                
        return forecast_data
    
    def get_electricity_price(self, timestamp: datetime, hours_ahead: int = 168) -> List[Dict]:
        """获取电网分时电价 C_grid(t_k)"""
        price_data = []
        
        for hour in range(hours_ahead):
            future_time = timestamp + timedelta(hours=hour)
            hour_of_day = future_time.hour
            
            # 模拟分时电价（峰谷平电价）- 60分钟间隔
            if 8 <= hour_of_day <= 11 or 18 <= hour_of_day <= 21:  # 峰时
                price = 0.8 + np.random.normal(0, 0.03)
            elif 7 <= hour_of_day <= 8 or 12 <= hour_of_day <= 17 or 22 <= hour_of_day <= 23:  # 平时
                price = 0.5 + np.random.normal(0, 0.02)
            else:  # 谷时
                price = 0.3 + np.random.normal(0, 0.01)
                
            price = max(0.1, price)  # 确保价格为正
            
            price_data.append({
                'timestamp': future_time,
                'electricity_price_C': price,  # 元/kWh
                'price_type': 'time_of_use',
                'source': 'grid_api',
                'sampling_rate': f'{self.sampling_interval}min'
            })
            
        return price_data

class DataFusionEngine:
    """数据融合子单元"""
    def __init__(self):
        self.fusion_dataset = pd.DataFrame()
        self.physical_ranges = {
            'soil_moisture_theta': (0.1, 0.5),  # 土壤体积含水量范围
            'solar_irradiance_ghi': (0, 1200),   # 太阳辐照度范围 W/m²
            'pump_power_P': (0, 10),            # 水泵功率范围 kW
            'electricity_price_C': (0.1, 2.0),   # 电价范围 元/kWh
            'temperature': (-10, 50),            # 温度范围 °C
            'humidity': (10, 100)                # 湿度范围 %
        }
        
    def time_synchronization(self, raw_data: Dict[str, List[Dict]], 
                            target_timestamps: List[datetime]) -> pd.DataFrame:
        """
        时间同步对齐
        Y(t_k)=X(t_i)+(X(t_(i+1))-X(t_i))/(t_(i+1)-t_i )(t_k-t_i)
        """
        synchronized_data = []
        
        for target_time in target_timestamps:
            row_data = {'timestamp': target_time}
            
            for data_type, data_list in raw_data.items():
                if not data_list:
                    continue
                    
                # 提取时间序列和数值
                times = [item['timestamp'] for item in data_list]
                
                # 根据数据类型提取对应的数值
                if data_type == 'soil_moisture':
                    values = [item['soil_moisture_theta'] for item in data_list]
                    field_name = 'soil_moisture_theta'
                elif data_type == 'weather':
                    values = [item['solar_irradiance_ghi'] for item in data_list]
                    field_name = 'solar_irradiance_ghi'
                elif data_type == 'power':
                    values = [item['pump_power_P'] for item in data_list]
                    field_name = 'pump_power_P'
                elif data_type == 'price':
                    values = [item['electricity_price_C'] for item in data_list]
                    field_name = 'electricity_price_C'
                else:
                    continue
                
                # 线性插值
                if len(times) >= 2:
                    # 找到相邻的两个时间点
                    for i in range(len(times) - 1):
                        if times[i] <= target_time <= times[i + 1]:
                            t_i = times[i]
                            t_i1 = times[i + 1]
                            x_i = values[i]
                            x_i1 = values[i + 1]
                            
                            # 线性插值公式
                            if t_i1 != t_i:
                                time_diff = (t_i1 - t_i).total_seconds()
                                target_diff = (target_time - t_i).total_seconds()
                                y_tk = x_i + (x_i1 - x_i) / time_diff * target_diff
                                row_data[field_name] = y_tk
                            else:
                                row_data[field_name] = x_i
                            break
                    else:
                        # 如果目标时间超出范围，使用最近值
                        if target_time < times[0]:
                            row_data[field_name] = values[0]
                        else:
                            row_data[field_name] = values[-1]
                elif len(times) == 1:
                    row_data[field_name] = values[0]
                    
            synchronized_data.append(row_data)
            
        return pd.DataFrame(synchronized_data)
    
    def anomaly_detection_and_cleaning(self, data: pd.DataFrame, 
                                      window_size: int = 5) -> pd.DataFrame:
        """
        异常值检测与清洗
        x ̃(t_k)=1/(2N+1) ∑_(j=k-N)^(k+N)▒〖x(t_j)〗
        """
        cleaned_data = data.copy()
        N = window_size // 2
        
        for column in data.columns:
            if column == 'timestamp':
                continue
                
            # 获取物理范围
            if column in self.physical_ranges:
                low_bound, high_bound = self.physical_ranges[column]
            else:
                continue
                
            # 检测异常值
            values = data[column].values
            cleaned_values = values.copy()
            
            for i in range(len(values)):
                if pd.isna(values[i]):
                    continue
                    
                # 检查是否超出物理范围
                if not (low_bound <= values[i] <= high_bound):
                    # 使用滑动窗口平均修复
                    start_idx = max(0, i - N)
                    end_idx = min(len(values), i + N + 1)
                    
                    window_values = []
                    for j in range(start_idx, end_idx):
                        if j != i and not pd.isna(values[j]) and low_bound <= values[j] <= high_bound:
                            window_values.append(values[j])
                    
                    if window_values:
                        cleaned_values[i] = np.mean(window_values)
                    else:
                        cleaned_values[i] = (low_bound + high_bound) / 2
                        
            cleaned_data[column] = cleaned_values
            
        return cleaned_data
    
    def data_standardization(self, data: pd.DataFrame) -> pd.DataFrame:
        """数据格式标准化"""
        standardized_data = data.copy()
        
        # 确保时间戳格式统一
        if 'timestamp' in standardized_data.columns:
            standardized_data['timestamp'] = pd.to_datetime(standardized_data['timestamp'])
            
        # 标准化数值精度
        precision_map = {
            'soil_moisture_theta': 3,
            'solar_irradiance_ghi': 1,
            'pump_power_P': 2,
            'electricity_price_C': 3,
            'temperature': 1,
            'humidity': 1
        }
        
        for column, precision in precision_map.items():
            if column in standardized_data.columns:
                standardized_data[column] = standardized_data[column].round(precision)
                
        return standardized_data
    
    def generate_fusion_dataset(self, sensor_data: Dict, external_data: Dict, 
                              target_timestamps: List[datetime]) -> pd.DataFrame:
        """生成融合数据集 D_fusion"""
        # 时间同步对齐
        all_raw_data = {
            'soil_moisture': sensor_data.get('soil_moisture', []),
            'weather': sensor_data.get('weather', []),
            'power': sensor_data.get('power', []),
            'price': external_data.get('price', [])
        }
        
        synchronized_df = self.time_synchronization(all_raw_data, target_timestamps)
        
        # 异常值检测与清洗
        cleaned_df = self.anomaly_detection_and_cleaning(synchronized_df)
        
        # 数据格式标准化
        fusion_dataset = self.data_standardization(cleaned_df)
        
        # 按时间戳排序
        fusion_dataset = fusion_dataset.sort_values('timestamp').reset_index(drop=True)
        
        self.fusion_dataset = fusion_dataset
        return fusion_dataset

class WaterElectricityPerceptionModule:
    """水-电协同多元信息感知模块主类"""
    def __init__(self):
        # 初始化传感器网络
        self.soil_sensor = SoilMoistureSensor("SM001", "Field_A")
        self.weather_sensor = MicroWeatherSensor("WX001", "Field_A")
        self.smart_meter = SmartMeter("EM001", "PUMP001")
        
        # 初始化外部数据接口
        self.external_interface = ExternalDataInterface()
        
        # 初始化数据融合引擎
        self.fusion_engine = DataFusionEngine()
        
        # 数据存储
        self.sensor_data = {
            'soil_moisture': [],
            'weather': [],
            'power': []
        }
        
        self.external_data = {
            'weather_forecast': [],
            'price': []
        }
        
    def collect_sensor_data(self, start_time: datetime, duration_hours: int) -> Dict:
        """采集传感器网络数据 - 按照各自采样频率"""
        end_time = start_time + timedelta(hours=duration_hours)
        
        # 1. 采集土壤墒情数据（15分钟间隔）
        print("  🌱 采集土壤墒情数据（15分钟间隔）...")
        current_time = start_time
        while current_time <= end_time:
            data = self.soil_sensor.collect_data(current_time)
            self.sensor_data['soil_moisture'].append(data)
            current_time += timedelta(minutes=15)
        
        # 2. 采集微气象数据（5分钟间隔）
        print("  🌤️ 采集微气象数据（5分钟间隔）...")
        current_time = start_time
        while current_time <= end_time:
            data = self.weather_sensor.collect_data(current_time)
            self.sensor_data['weather'].append(data)
            current_time += timedelta(minutes=5)
        
        # 3. 采集电力数据（1分钟间隔）
        print("  ⚡ 采集智能电表数据（1分钟间隔）...")
        current_time = start_time
        while current_time <= end_time:
            data = self.smart_meter.collect_data(current_time)
            self.sensor_data['power'].append(data)
            current_time += timedelta(minutes=1)
        
        # 显示采集统计
        print(f"    土壤墒情: {len(self.sensor_data['soil_moisture'])} 个数据点")
        print(f"    微气象: {len(self.sensor_data['weather'])} 个数据点")
        print(f"    智能电表: {len(self.sensor_data['power'])} 个数据点")
            
        return self.sensor_data
    
    def collect_external_data(self, current_time: datetime) -> Dict:
        """采集外部数据"""
        # 获取天气预报
        weather_forecast = self.external_interface.get_weather_forecast(current_time)
        
        # 获取电价信息
        electricity_price = self.external_interface.get_electricity_price(current_time)
        
        self.external_data['weather_forecast'] = weather_forecast
        self.external_data['price'] = electricity_price
        
        return self.external_data
    
    def run_perception_process(self, start_time: datetime, duration_hours: int = 24) -> Tuple[pd.DataFrame, Dict]:
        """运行完整的感知流程"""
        print("开始水-电协同多元信息感知流程...")
        
        # 1. 采集传感器数据
        print("1. 采集传感器网络数据...")
        sensor_data = self.collect_sensor_data(start_time, duration_hours)
        
        # 2. 采集外部数据
        print("2. 获取外部数据接口信息...")
        external_data = self.collect_external_data(start_time)
        
        # 3. 生成目标时间序列（标准时间序列）
        target_timestamps = []
        current_time = start_time
        end_time = start_time + timedelta(hours=duration_hours)
        
        while current_time <= end_time:
            target_timestamps.append(current_time)
            current_time += timedelta(minutes=30)  # 30分钟间隔
            
        # 4. 生成融合数据集
        print("3. 执行数据融合处理...")
        fusion_dataset = self.fusion_engine.generate_fusion_dataset(
            sensor_data, external_data, target_timestamps
        )
        
        print(f"感知流程完成！生成融合数据集包含 {len(fusion_dataset)} 个时间点")
        print(f"数据列: {list(fusion_dataset.columns)}")
        
        return fusion_dataset, {
            'sensor_data': sensor_data,
            'external_data': external_data,
            'target_timestamps': target_timestamps
        }
    
    def visualize_fusion_data(self, fusion_dataset: pd.DataFrame):
        """可视化融合数据"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('水-电协同多元信息感知模块数据可视化', fontsize=16)
        
        # 土壤含水量
        axes[0, 0].plot(fusion_dataset['timestamp'], fusion_dataset['soil_moisture_theta'], 'b-', linewidth=2)
        axes[0, 0].set_title('土壤体积含水量 θ(t_k)')
        axes[0, 0].set_ylabel('含水量 (m³/m³)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 太阳辐照度
        axes[0, 1].plot(fusion_dataset['timestamp'], fusion_dataset['solar_irradiance_ghi'], 'orange', linewidth=2)
        axes[0, 1].set_title('太阳总辐照度 GHI(t_k)')
        axes[0, 1].set_ylabel('辐照度 (W/m²)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 水泵功率
        axes[1, 0].plot(fusion_dataset['timestamp'], fusion_dataset['pump_power_P'], 'green', linewidth=2)
        axes[1, 0].set_title('水泵功率 P_pump(t_k)')
        axes[1, 0].set_ylabel('功率 (kW)')
        axes[1, 0].set_xlabel('时间')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 电价
        axes[1, 1].plot(fusion_dataset['timestamp'], fusion_dataset['electricity_price_C'], 'red', linewidth=2)
        axes[1, 1].set_title('实时电价 C_grid(t_k)')
        axes[1, 1].set_ylabel('电价 (元/kWh)')
        axes[1, 1].set_xlabel('时间')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 格式化x轴时间显示
        for ax in axes.flat:
            if 'timestamp' in fusion_dataset.columns:
                ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
    def get_fusion_dataset_info(self, fusion_dataset: pd.DataFrame) -> Dict:
        """获取融合数据集信息"""
        info = {
            'dataset_size': len(fusion_dataset),
            'time_range': {
                'start': fusion_dataset['timestamp'].min(),
                'end': fusion_dataset['timestamp'].max()
            },
            'variables': list(fusion_dataset.columns),
            'data_quality': {}
        }
        
        # 数据质量统计
        for column in fusion_dataset.columns:
            if column != 'timestamp':
                info['data_quality'][column] = {
                    'missing_count': fusion_dataset[column].isnull().sum(),
                    'missing_rate': fusion_dataset[column].isnull().sum() / len(fusion_dataset),
                    'mean': fusion_dataset[column].mean(),
                    'std': fusion_dataset[column].std(),
                    'min': fusion_dataset[column].min(),
                    'max': fusion_dataset[column].max()
                }
                
        return info
    
    def save_raw_datasets(self, raw_data: Dict, output_dir: str = "."):
        """保存原始数据集到CSV文件"""
        import os
        
        # 1. 保存土壤墒情传感器数据
        if raw_data['sensor_data']['soil_moisture']:
            soil_df = pd.DataFrame(raw_data['sensor_data']['soil_moisture'])
            soil_file = os.path.join(output_dir, 'raw_soil_moisture_data_v2.csv')
            soil_df.to_csv(soil_file, index=False)
            print(f"原始土壤墒情数据已保存至: {soil_file}")
        
        # 2. 保存微气象传感器数据
        if raw_data['sensor_data']['weather']:
            weather_df = pd.DataFrame(raw_data['sensor_data']['weather'])
            weather_file = os.path.join(output_dir, 'raw_weather_data_v2.csv')
            weather_df.to_csv(weather_file, index=False)
            print(f"原始微气象数据已保存至: {weather_file}")
        
        # 3. 保存智能电表数据
        if raw_data['sensor_data']['power']:
            power_df = pd.DataFrame(raw_data['sensor_data']['power'])
            power_file = os.path.join(output_dir, 'raw_power_data_v2.csv')
            power_df.to_csv(power_file, index=False)
            print(f"原始电力数据已保存至: {power_file}")
        
        # 4. 保存天气预报数据
        if raw_data['external_data']['weather_forecast']:
            forecast_df = pd.DataFrame(raw_data['external_data']['weather_forecast'])
            forecast_file = os.path.join(output_dir, 'raw_weather_forecast_data_v2.csv')
            forecast_df.to_csv(forecast_file, index=False)
            print(f"原始天气预报数据已保存至: {forecast_file}")
        
        # 5. 保存电价数据
        if raw_data['external_data']['price']:
            price_df = pd.DataFrame(raw_data['external_data']['price'])
            price_file = os.path.join(output_dir, 'raw_electricity_price_data_v2.csv')
            price_df.to_csv(price_file, index=False)
            print(f"原始电价数据已保存至: {price_file}")
        
        # 6. 保存综合原始数据集（合并所有传感器数据）
        combined_raw_data = []
        
        # 合并传感器数据
        soil_data = raw_data['sensor_data']['soil_moisture']
        weather_data = raw_data['sensor_data']['weather']
        power_data = raw_data['sensor_data']['power']
        
        # 找到所有时间戳
        all_timestamps = set()
        for data_list in [soil_data, weather_data, power_data]:
            for item in data_list:
                all_timestamps.add(item['timestamp'])
        
        # 按时间戳合并数据
        for timestamp in sorted(all_timestamps):
            combined_record = {'timestamp': timestamp}
            
            # 查找对应时间戳的各类数据
            for soil_item in soil_data:
                if soil_item['timestamp'] == timestamp:
                    combined_record['raw_soil_moisture_theta'] = soil_item['soil_moisture_theta']
                    break
            else:
                combined_record['raw_soil_moisture_theta'] = None
            
            for weather_item in weather_data:
                if weather_item['timestamp'] == timestamp:
                    combined_record['raw_solar_irradiance_ghi'] = weather_item['solar_irradiance_ghi']
                    break
            else:
                combined_record['raw_solar_irradiance_ghi'] = None
            
            for power_item in power_data:
                if power_item['timestamp'] == timestamp:
                    combined_record['raw_pump_power_P'] = power_item['pump_power_P']
                    break
            else:
                combined_record['raw_pump_power_P'] = None
            
            combined_raw_data.append(combined_record)
        
        # 保存综合原始数据集
        if combined_raw_data:
            combined_df = pd.DataFrame(combined_raw_data)
            combined_file = os.path.join(output_dir, 'raw_combined_sensor_data_v2.csv')
            combined_df.to_csv(combined_file, index=False)
            print(f"综合原始传感器数据已保存至: {combined_file}")
        
        print(f"\n所有原始数据集已保存至目录: {output_dir}")
        return True

# 示例使用和验证
if __name__ == "__main__":
    # 创建感知模块实例
    perception_module = WaterElectricityPerceptionModule()
    
    # 设置起始时间
    start_time = datetime(2024, 1, 15, 0, 0, 0)
    
    # 运行感知流程，获取融合数据集和原始数据
    fusion_dataset, raw_data = perception_module.run_perception_process(start_time, duration_hours=48)
    
    print("\n" + "="*60)
    print("原始数据集输出")
    print("="*60)
    
    # 保存原始数据集
    perception_module.save_raw_datasets(raw_data)
    
    print("\n" + "="*60)
    print("融合数据集输出")
    print("="*60)
    
    # 显示融合数据集
    print("\n=== 融合数据集预览 ===")
    print(fusion_dataset.head(10))
    
    # 获取数据集信息
    dataset_info = perception_module.get_fusion_dataset_info(fusion_dataset)
    print("\n=== 数据集信息 ===")
    print(f"数据集大小: {dataset_info['dataset_size']} 个时间点")
    print(f"时间范围: {dataset_info['time_range']['start']} 到 {dataset_info['time_range']['end']}")
    print(f"变量列表: {dataset_info['variables']}")
    
    # 数据质量报告
    print("\n=== 数据质量报告 ===")
    for var, quality in dataset_info['data_quality'].items():
        print(f"{var}:")
        print(f"  缺失率: {quality['missing_rate']:.2%}")
        print(f"  均值: {quality['mean']:.3f}, 标准差: {quality['std']:.3f}")
        print(f"  范围: [{quality['min']:.3f}, {quality['max']:.3f}]")
    
    # 保存融合数据集
    fusion_dataset.to_csv('fusion_dataset.csv', index=False)
    print(f"\n融合数据集已保存至 'fusion_dataset.csv'")
    
    # 可视化数据
    perception_module.visualize_fusion_data(fusion_dataset)
    
    print("\n" + "="*60)
    print("模块验证完成")
    print("="*60)
    print("水-电协同多元信息感知模块已成功实现并验证！")
    print("该模块能够:")
    print("1. 采集土壤墒情、微气象、电力系统等多源数据")
    print("2. 获取天气预报和分时电价等外部信息")
    print("3. 执行时间同步对齐、异常值检测与清洗、数据标准化")
    print("4. 生成高质量的融合数据集D_fusion")
    print("5. 为后续的水泵负荷预测与水-电协同优化提供数据基础")
    print("\n输出文件说明:")
    print("- raw_*.csv: 原始数据集文件（处理前）")
    print("- fusion_dataset.csv: 融合数据集文件（处理后）")