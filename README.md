# FPGA Trading Agent

A high-performance, FPGA-accelerated cryptocurrency trading agent that combines reinforcement learning with hardware acceleration for ultra-low latency trading decisions.

## 🚀 Project Overview

This project implements an intelligent trading agent that uses reinforcement learning (PPO algorithm) to make trading decisions on cryptocurrency data, with the capability to accelerate inference using FPGA hardware. The system is designed for high-frequency trading scenarios where latency is critical.

## 🏗️ Architecture

### Core Components

1. **Trading Environment** (`src/trading_env.py`)
   - Custom Gymnasium environment for cryptocurrency trading
   - Implements buy/hold/sell actions with portfolio management
   - Features: SMA-12, RSI-14, volume, and price change indicators
   - Portfolio tracking with balance, shares, and net worth

2. **Data Pipeline** (`src/load_data.py`)
   - Automated data loading from cryptocurrency datasets
   - Supports CSV format with OHLCV data
   - Built-in data validation and analysis

3. **FPGA Accelerator** (`src/hrc/accelerator.cpp`)
   - High-Level Synthesis (HLS) implementation for Xilinx FPGAs
   - Fixed-point arithmetic for hardware efficiency
   - Neural network inference acceleration
   - Optimized for low-latency trading decisions

4. **Exploratory Data Analysis** (`notebooks/01-EDA.ipynb`)
   - Comprehensive data exploration and visualization
   - Feature engineering for technical indicators
   - Market analysis and insights

## 🎯 Key Features

- **Reinforcement Learning**: PPO-based trading strategy optimization
- **Hardware Acceleration**: FPGA implementation for sub-microsecond inference
- **Real-time Trading**: Hourly cryptocurrency data processing
- **Technical Indicators**: SMA, RSI, volume, and price change features
- **Portfolio Management**: Automated position sizing and risk management
- **Multi-Crypto Support**: Compatible with various cryptocurrency pairs

## 🛠️ Technical Specifications

### Neural Network Architecture
- **Input Layer**: 4 features (SMA-12, RSI-14, Volume, Price Change)
- **Hidden Layer 1**: 64 neurons with Tanh activation
- **Hidden Layer 2**: 64 neurons with Tanh activation
- **Output Layer**: 3 actions (Hold, Buy, Sell)

### FPGA Implementation
- **Data Type**: 16-bit fixed-point (8 integer + 8 fractional bits)
- **HLS Optimizations**: Pipeline pragmas for maximum throughput
- **Memory Interface**: AXI4-Master for high-bandwidth data transfer
- **Latency**: Sub-microsecond inference for real-time trading

### Trading Environment
- **Initial Balance**: $10,000 USD
- **Action Space**: Discrete (0: Hold, 1: Buy, 2: Sell)
- **Reward Function**: Net worth change per time step
- **Episode Length**: Variable based on dataset size

## 📊 Data Sources

The project uses cryptocurrency data from [Kaggle Crypto Dataset](https://www.kaggle.com/datasets/franoisgeorgesjulien/crypto?resource=download), which includes:
- Hourly OHLCV data for multiple cryptocurrency pairs
- High-resolution price and volume information
- Trade count data for market activity analysis

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Xilinx Vitis HLS (for FPGA synthesis)
- Required Python packages (see requirements.txt)

### Installation
1. Clone the repository
2. Install Python dependencies
3. Set up Xilinx development environment
4. Place cryptocurrency data in the `data/` directory

### Usage
1. **Data Loading**: Run `python src/load_data.py` to load and analyze data
2. **Environment Testing**: Use the trading environment in your RL training scripts
3. **FPGA Synthesis**: Compile the HLS code using Xilinx Vitis
4. **Trading**: Deploy the trained model with FPGA acceleration

## 🔬 Research Applications

This project demonstrates:
- **Hardware-Software Co-design** for trading systems
- **Reinforcement Learning** in financial markets
- **FPGA Acceleration** for machine learning inference
- **Real-time Trading** with minimal latency

## 📈 Performance Benefits

- **Latency Reduction**: FPGA acceleration reduces inference time from milliseconds to microseconds
- **Throughput**: Parallel processing enables high-frequency trading strategies
- **Energy Efficiency**: Hardware-optimized inference reduces power consumption
- **Scalability**: FPGA implementation can handle multiple trading pairs simultaneously

## 🤝 Contributing

Contributions are welcome! Areas for improvement include:
- Additional technical indicators
- More sophisticated reward functions
- Enhanced portfolio management strategies
- Support for additional FPGA platforms
- Real-time data streaming integration

## ⚠️ Disclaimer

This software is for educational and research purposes only. Cryptocurrency trading involves substantial risk and may not be suitable for all investors. Past performance does not guarantee future results. Always conduct thorough research and consider consulting with financial professionals before making investment decisions.

## 🔗 Related Links

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Xilinx Vitis HLS](https://www.xilinx.com/products/design-tools/vitis/vitis-hls.html)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
- [Kaggle Crypto Dataset](https://www.kaggle.com/datasets/franoisgeorgesjulien/crypto?resource=download)
