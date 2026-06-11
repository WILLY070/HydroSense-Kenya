import matplotlib.pyplot as plt

def plot_temperature_humidity(weather_df):
    """Generates a dual-axis plot for ambient temperature and relative humidity."""
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:red'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Temperature (°C)', color=color)
    ax1.plot(weather_df['date'], weather_df['temperature_c'], color=color, marker='o')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Humidity (%)', color=color)  
    ax2.plot(weather_df['date'], weather_df['humidity_pct'], color=color, linestyle='--', marker='x')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.autofmt_xdate()
    plt.title('Plot 1: Daily Ambient Temperature vs. Relative Humidity')
    plt.grid(alpha=0.3)
    plt.show()

def plot_rainfall(weather_df):
    """Generates a bar chart showing the daily rainfall distribution."""
    plt.figure(figsize=(10, 4))
    plt.bar(weather_df['date'], weather_df['rainfall_mm'], color='skyblue', edgecolor='blue')
    plt.title('Plot 2: Daily Rainfall Distribution (March 2026)')
    plt.xlabel('Date')
    plt.ylabel('Rainfall (mm)')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def plot_soil_moisture(soil_df):
    """Generates a time-series line plot of soil moisture across all zones."""
    plt.figure(figsize=(12, 6))
    for zone in soil_df['zone_id'].unique():
        zone_data = soil_df[soil_df['zone_id'] == zone]
        plt.plot(zone_data['timestamp'], zone_data['soil_moisture_pct'], label=zone, marker='.')

    plt.axhline(22, color='red', linestyle='--', alpha=0.5, label='Critical Min Threshold')
    plt.axhline(33, color='green', linestyle='--', alpha=0.5, label='General Target')

    plt.title('Plot 3: Volumetric Soil Moisture Evolution per Zone')
    plt.xlabel('Date')
    plt.ylabel('Soil Moisture (%)')
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.xticks(rotation=45)
    plt.show()

def plot_tank_drawdown(soil_df):
    """Generates a line plot showing the depletion of the irrigation tank volume."""
    plt.figure(figsize=(10, 4))
    # Group by timestamp (tank level is shared across zones, so take the mean per day)
    daily_tank = soil_df.groupby('timestamp')['tank_level_liters'].mean()

    plt.plot(daily_tank.index, daily_tank.values, color='navy', linewidth=2, marker='s')
    plt.title('Plot 4: Irrigation Tank Volume Depletion Over Time')
    plt.xlabel('Date')
    plt.ylabel('Available Water (Liters)')
    plt.grid(True, alpha=0.5)
    plt.xticks(rotation=45)
    plt.fill_between(daily_tank.index, daily_tank.values, daily_tank.min(), color='blue', alpha=0.1)
    plt.show()

def plot_pump_efficiency(soil_df):
    """Generates a scatter plot mapping pump flow against electrical power draw."""
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(soil_df['pump_flow_lpm'], soil_df['pump_power_watts'], 
                          c=soil_df['pump_power_watts'], cmap='viridis', alpha=0.8, edgecolors='k')
    plt.colorbar(scatter, label='Power (Watts)')
    plt.title('Plot 5: Pump Hydraulic Flow vs. Electrical Power Draw')
    plt.xlabel('Pump Flow Rate (Liters per Minute)')
    plt.ylabel('Power Draw (Watts)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()