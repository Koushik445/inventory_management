# 📦 Reinforcement Learning–Driven Adaptive Inventory Optimization

## 🚀 Intelligent Inventory Management using Reinforcement Learning, MLflow, FastAPI, Docker & Streamlit

---

# 📌 Project Overview

The Reinforcement Learning–Driven Adaptive Inventory Optimization System is an advanced supply chain management solution designed to optimize inventory decisions using Reinforcement Learning (RL) techniques.

Traditional inventory management approaches rely on static heuristics such as Economic Order Quantity (EOQ) or fixed-order policies. These approaches often fail to adapt dynamically to changing demand patterns, lead times, and seasonal variations.

This project introduces adaptive RL agents capable of learning optimal inventory ordering policies through interaction with a simulated inventory environment. The system minimizes holding costs, reduces stock shortages, improves service levels, and maximizes operational efficiency.

The project also integrates modern MLOps practices including:
- MLflow experiment tracking
- Docker containerization
- FastAPI deployment
- Streamlit visualization dashboard
- Monitoring and logging
- Hyperparameter tuning
- Reproducible experimentation

---

# 🎯 Objectives

- Develop an intelligent inventory optimization system using Reinforcement Learning
- Reduce stock shortages and inventory holding costs
- Improve service level performance
- Compare RL-based approaches with traditional inventory policies
- Deploy scalable REST APIs using FastAPI
- Track experiments using MLflow
- Visualize results using Streamlit dashboard
- Enable reproducible execution using Docker

---

# 🌍 Sustainable Development Goals (SDG) Alignment

| SDG | Contribution |
|------|------|
| SDG 9 – Industry, Innovation & Infrastructure | Intelligent automation for industrial inventory systems |
| SDG 12 – Responsible Consumption & Production | Reduction of wastage and improved inventory utilization |

---

# 🏗️ System Architecture

The project follows a modular MLOps architecture consisting of:

- Client Dashboard Layer
- FastAPI REST API Layer
- Reinforcement Learning Agent Layer
- Inventory Simulation Environment
- Monitoring & Logging Layer
- MLflow Experiment Tracking Layer

---

## 📸 Architecture Diagram

![Architecture Diagram](images/architecture.png)

---

# 🛠️ Technologies Used

| Technology | Purpose |
|------|------|
| Python | Core programming language |
| PyTorch | Deep Reinforcement Learning |
| FastAPI | REST API deployment |
| Streamlit | Dashboard visualization |
| MLflow | Experiment tracking |
| Docker | Containerization |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Gymnasium API | RL environment simulation |

---

# 🧠 Reinforcement Learning Methodology

## 🔹 Q-Learning Agent

Q-Learning is a tabular reinforcement learning algorithm where the agent learns an optimal policy using Q-value updates based on environment rewards.

### Features
- Off-policy learning
- Fast convergence
- Interpretable Q-table
- Suitable for smaller state spaces

---

## 🔹 Deep Q-Network (DQN)

The DQN agent uses deep neural networks to approximate Q-values for large and continuous state spaces.

### DQN Features
- Experience replay buffer
- Target network stabilization
- Neural network function approximation
- Continuous state handling
- Improved optimization performance

---

## 🧩 DQN Network Architecture

Input Layer → Dense(128) → ReLU → Dense(128) → ReLU → Output Q-values

---

# 📊 State Space Representation

The RL agent observes the following environment states:

| State Component | Description |
|------|------|
| Inventory Level | Current available stock |
| Pipeline Stock | Inventory currently in transit |
| Demand History | Historical demand information |
| Day of Week | Weekly seasonality encoding |
| Seasonal Encoding | Annual demand seasonality |

---

# 🎯 Action Space

The agent selects inventory order quantities from predefined discrete actions:

{0, 10, 20, 30, 40, 50}

---

# 💰 Reward Function

The reward function considers multiple business objectives:

- Revenue generated from sales
- Inventory holding costs
- Stock shortage penalties
- Fixed ordering costs
- Variable ordering costs

The RL agent learns to maximize long-term cumulative rewards while maintaining high service levels.

---

# 📈 Key Features

- Reinforcement Learning based inventory optimization
- Adaptive decision making
- Demand simulation environment
- Hyperparameter tuning
- MLflow experiment tracking
- REST API deployment using FastAPI
- Streamlit dashboard visualization
- Docker containerization
- Prediction logging
- Drift monitoring
- Evaluation pipeline
- Sensitivity analysis
- Modular project architecture

---

# 📁 Project Structure

```text
inventory_management/
│
├── .github/
├── agent/
├── config/
├── dashboard/
├── environment/
├── evaluation/
├── mlops/
├── tests/
├── utils/
├── images/
│
├── train.py
├── evaluate.py
├── run_evaluation.py
├── sensitivity_analysis.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 🔹 Clone Repository

```bash
git clone https://github.com/Koushik445/inventory_management.git
cd inventory_management
```

---

## 🔹 Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## 🔹 Train the Reinforcement Learning Model

```bash
python train.py
```

---

## 🔹 Run Evaluation Pipeline

```bash
python run_evaluation.py
```

---

## 🔹 Launch FastAPI Server

```bash
uvicorn api.main:app --reload
```

---

## 🔹 Launch Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

---

# 🌐 REST API Endpoints

| Method | Endpoint | Description |
|------|------|------|
| POST | /predict | Predict optimal inventory order quantity |
| POST | /step | Simulate environment step |
| GET | /health | API health status |
| GET | /metrics | Monitoring metrics |
| GET | /logs/predictions | Prediction logs |
| GET | /logs/drift | Drift detection logs |

---

# 🔄 CI/CD Pipeline

The project follows modern CI/CD practices for automation and deployment.

## CI/CD Features

- GitHub Actions integration
- Automated testing pipeline
- Pull request validation
- Continuous Integration workflow
- Docker-based deployment support

---

# ♻️ Reproducibility

The project ensures reproducible experimentation through:

- Global random seed control
- Config-driven experiments
- MLflow artifact tracking
- Dockerized runtime environment
- Version-controlled scripts

---

# 📊 Monitoring & Logging

The system supports advanced monitoring capabilities including:

- Prediction logging
- Drift detection
- API latency monitoring
- MLflow experiment tracking
- Performance visualization

---

# 📈 Experimental Results

| Policy | Service Level | Performance |
|------|------|------|
| DQN Agent | 97–98% | Best |
| EOQ Policy | 92–94% | Moderate |
| Fixed Order Policy | 85–89% | Average |
| Random Policy | 62–70% | Poor |

---

## 📌 Observations

- DQN achieved the highest service level
- RL agents outperformed traditional inventory heuristics
- Adaptive learning improved long-term performance
- Reduced stock shortages and improved operational efficiency

---

# 📸 Screenshots

## 🔹 FastAPI Swagger UI

![FastAPI Swagger](images/fastapi1.jpeg)

---

## 🔹 Docker Execution

![Docker Execution](images/docker_run.jpeg)

---

## 🔹 Prediction Output

![Prediction Output](images/prediction.jpeg)

---

## 🔹 DVC Integration

![DVC Integration](images/dvc.jpeg)

---

## 🔹 Pull Request Workflow

![Pull Request](images/pull_request.jpeg)

# 🎥 Project Demonstration Video

Watch the complete project demonstration here:

https://drive.google.com/file/d/1XYOy9-vxQlQVBAZnNNq__j-xeRSsHeFa/view?usp=sharing

---

# 🧪 Testing

```bash
pytest tests/ -v
```

The project includes testing for:
- Inventory environment
- RL agents
- API functionality
- Demand simulation
- Evaluation pipeline

---

# 🌿 Git Workflow & Collaboration

The project follows collaborative Git development practices:

- Feature branching strategy
- Pull request-based development
- Version control using Git
- Collaborative repository workflow
- Incremental feature integration

---

## 🤝 Collaboration Practices

- Pull requests for feature integration
- Code review before merge
- GitHub-based version management
- Repository documentation maintenance

---

# 🔬 Hyperparameter Tuning

The project supports hyperparameter tuning for:

- Learning rate
- Discount factor
- Exploration decay
- Replay buffer size
- Batch size
- Target network update frequency

This improves training stability and model performance.

---

# 📚 References

1. Sutton, R.S. & Barto, A.G. – Reinforcement Learning: An Introduction
2. Mnih et al. – Deep Q-Network Research Paper
3. MLflow Official Documentation
4. FastAPI Official Documentation
5. PyTorch Documentation

---

# 👨‍💻 Contributors

- Koushik
- Priyanka

---

# 🔗 Repository Features

- Reinforcement Learning based inventory optimization
- MLflow experiment tracking
- FastAPI deployment
- Streamlit dashboard
- Docker containerization
- Monitoring and logging
- Hyperparameter tuning
- Sensitivity analysis
- REST API support
- Modular architecture

---

# 📜 License

MIT License

This project is developed for educational and research purposes.