import pandas as pd

def clean_weather_data(weather_df):
    """
    Cleans the raw weather dataset by handling missing values and temperature outliers.
    """
    df = weather_df.copy()
    
    # 1. Fill missing rainfall with 0.0
    df['rainfall_mm'] = df['rainfall_mm'].fillna(0.0)
    
    # 2. Forward-fill missing humidity
    df['humidity_pct'] = df['humidity_pct'].ffill()
    
    # 3. Handle temperature outlier (e.g., 45.8°C) using the median
    median_temp = df.loc[df['temperature_c'] < 40, 'temperature_c'].median()
    df.loc[df['temperature_c'] > 40, 'temperature_c'] = median_temp
    
    return df

def clean_soil_data(soil_df):
    """
    Cleans the raw soil sensor dataset by handling faulty readings, impossible tank levels,
    and missing moisture percentages.
    """
    df = soil_df.copy()
    
    # 1. Forward-fill missing soil moisture
    df['soil_moisture_pct'] = df['soil_moisture_pct'].ffill()
    
    # 2. Handle impossible tank level (> 5000L) using the median
    median_tank = df.loc[df['tank_level_liters'] < 5000, 'tank_level_liters'].median()
    df.loc[df['tank_level_liters'] > 5000, 'tank_level_liters'] = median_tank
    
    # 3. Handle 'CHECK' sensor status and 0.0 pump flow using Zone B's median flow
    median_flow_B = df[(df['zone_id'] == 'Zone B') & (df['pump_flow_lpm'] > 0)]['pump_flow_lpm'].median()
    faulty_mask = (df['sensor_status'] == 'CHECK') | (df['pump_flow_lpm'] == 0.0)
    
    df.loc[faulty_mask, 'pump_flow_lpm'] = median_flow_B
    df.loc[faulty_mask, 'sensor_status'] = 'OK_CLEANED'
    
    return df