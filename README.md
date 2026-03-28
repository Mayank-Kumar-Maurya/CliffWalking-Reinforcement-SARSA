# 🌊🚶 CliffWalking Reinforcement Learning with SARSA

<div align="center">


**An implementation of the SARSA algorithm to solve the classic Cliff Walking problem in Reinforcement Learning.**

</div>

## 📖 Overview

This repository presents a practical implementation of the **State-Action-Reward-State-Action (SARSA)** algorithm, a foundational on-policy temporal-difference learning method in Reinforcement Learning (RL). The agent learns to navigate the challenging **Cliff Walking environment**, where the objective is to reach a designated goal state from a starting point while avoiding "cliffs" that lead to a large negative reward and reset the agent.

The Jupyter Notebook (`SARSA.ipynb`) provides a step-by-step walkthrough of:
*   Defining the Cliff Walking environment.
*   Implementing the SARSA algorithm from scratch.
*   Training an agent to learn an optimal policy.
*   Visualizing the agent's performance and the learned policy.

This project is ideal for students and practitioners interested in understanding the mechanics of on-policy control and exploring fundamental RL algorithms.

## ✨ Features

-   **SARSA Algorithm Implementation:** Clear and concise Python code demonstrating the SARSA algorithm.
-   **Cliff Walking Environment:** Simulation of the classic RL grid-world problem, often used to illustrate differences between on-policy and off-policy learning.
-   **On-policy Learning:** Highlights how SARSA learns a policy based on the agent's actual actions and estimates the value of the action *currently being taken*.
-   **Dynamic Epsilon-Greedy:** Incorporates an exploration-exploitation strategy where the exploration rate (`epsilon`) decays over time, balancing discovery and exploitation.
-   **Performance Visualization:** Generates plots of cumulative rewards per episode, effectively tracking the agent's learning progress and convergence.
-   **Policy Visualization:** Displays the learned optimal policy directly on the Cliff Walking grid, indicating the best action for each state.

## ⚙️ How SARSA Works

SARSA is an on-policy TD (Temporal Difference) control algorithm, meaning it learns the value function `Q(s, a)` for the policy that the agent is currently following. The update rule for a state-action pair `Q(s, a)` is based on the *next action that is actually taken* by the agent (`a'`), chosen according to the current policy from the next state (`s'`).

The update rule typically follows:
`Q(s, a) ← Q(s, a) + α * [R + γ * Q(s', a') - Q(s, a)]`

Where:
*   `α` (alpha) is the learning rate, controlling how much new information overwrites old information.
*   `R` is the immediate reward received after taking action `a` in state `s`.
*   `γ` (gamma) is the discount factor, determining the importance of future rewards.
*   `s` is the current state and `a` is the current action.
*   `s'` is the next state and `a'` is the next action (chosen by the *current policy* based on `s'`).

## 🛠️ Tech Stack

-   <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
-   <img alt="Jupyter Notebook" src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white">
-   <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white">
-   <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-227093?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB2aWV3Qm94PSIwIDAgMjQgMjQiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PHBhdGggZD0iTTEwLjkgNi44NzVMMTAuMTI1IDkuOTM3NUwxMC4xMjUgMTMuMDEyNUw0LjIyNSA3LjgyNUwzLjE3NSAxMC41MzUuMDgyNSAxMi4xNzUuMTI1IDEyLjQyNSAyLjUgMTMuNzUuMTI1IDE0LjMyNS4xMjUgMTQuNTUuNTUgMTUuMDcgMi43MjUgMTYuMTI1IDMuOTI1IDE1LjY1IDQuMjI1IDE1LjYzNzVMNS41IDcuOTc1TDYuODc1IDYuODc1TDEwLjggNi44NzVMMTEuOSA2Ljg3NVpNMTEuMDQxMyAxMC4yOTczTDE0LjExMzkgOC4wMjVMMTUuMjUzOSA1LjM4NzVMMTQuMDQxMyA1LjA1TDEzLjA4NjMgNS4xOTY3NUwxMS41NjY5IDYuNDcyMjVMOS45Mzc1IDkuOTM3NUwxMS4wNDE2IDEwLjI5NzVMMTEuMDQxMyAxMC4yOTczWk04LjU1MTMgMTEuNzgyNUwxMC4xMjUgMTMuMDEyNUwxMS44OTEzIDExLjc1ODdMOC45NzYzIDExLjE5MTJMODEuNTUxMyAxMS43ODI1Wk0xMi4xNzUgMTIuNTYyNUwxMC44IDExLjU3NUwxMC41MTI1IDExLjUzNzVMMTAuNzEzOCAxMS41NzUuODYzNzUgMTIuMTI1TDMuNjM3NSA5LjczNzVMMS4yODc1IDExLjAzNzVMMy45MDYyNSAxMy41NjI1TDMuNjM3NSAxNC4xMzc1TDMuMTI1IDE2LjI3NUw0LjQxMiAxNi44MzU2TDUuMjA4NzUgMTYuOTEyNUw3LjM2MjUgMTQuODc1TDcuNjM3NSAxNC42NzVMOC4xNTYyNSAxNC4yMTI1TDUuMjAzNzUgMTUuNzM3NUw0LjMxMjUgMTYuMDgzNzVMNC4zODc1IDE1LjczNzVMNC40MDUgMTUuMjk2MjVMNi4xMzQ2NSAxNS41Mzk0TDguMTc1IDEzLjg4NzVMOC40NzUgMTMuNjc1TDguNzUgMTMuNDYyNUwxMC4zNTk2IDEyLjI2MjVMOS41NTY1IDEyLjUyOTdMNy41MzcxMiAxNC40OTQ3TDYuNDc1IDE1LjYxMjVMNC45MjUgMTYuNjgyNUw0LjY3NSAxNi44NzVMMTQuNjQxMyAyMC41NzhsLTEuMjUyIDEuOTgybC0xLjYyNSAxLjkxNWwtNi41MDc1LTEuOTgybC0zLjU2MjUtMS4wOTVsLjkxNTItMS4yNzI4TDcuMjUgMTAuMzM3NWwxLjg1LjkxODc1bDMuMTczNS0xLjIyMDZsLjk1NDctMS43NjM1TDExLjcwMTEgOC4yNzVsLS4xMjQ3LS4zOTQ4bC0uMTA5Mi0uNzU4Ni0uMjIzNS0uOTYwNUw5Ljg3NSAyLjczNzVMNy41MzcyNSA2LjA3MjVDNy42OTEyNSA2LjQxMjU5IDcuODQ2NzUgNi44NTUxIDcuNzM3NSAxMC43MTI1TDYuNjgzNzUgMTAuNzQ2MiA1LjQwNTEgMTQuOTQ1MyAzLjQ4ODcgMTcuMDkzOEwzLjY4MDQ1IDE5LjA0NzNMNC4xOTcxNSAyMC41Mjg3TDMuODQzNjUgMjEuMDM4Nkw1LjQ3MjE1IDIxLjgwODdMNS45NjI5IDIxLjM1NzVMMTcuNzQ2MiAxNS44NjUyTDE5LjkzNDYgMTQuMjg5NEwyMC4wMjkgMTQuMDg0MkwyMi4zMjM2IDE1LjMyNDZMMjMuMDc1IDE0LjM0MzcuMDEyNCA1LjIyOTU3IDIwLjA3NDMgNC4xMjg1MkwyMi4wMzcxIDQuMTI4NTJIMjMuODAyNUwyMy43MTM3IDIuODk2MzVMMjAuMTI1LjI2MjVMNy43ODEyNSAzLjAzNzVMOS45ODc1IDUuNTA2MjVMMTIuMzIyMiA0LjUxNDM4TDE0LjA0MTMgNS4wNUwxMS4wNDE2IDEwLjI5NzVMMTQuMTEzOSA4LjAyNUwxMy41Mzk0IDcuNzg5NDVMMTguMDExNyA2LjExMjVMMTguNDc5MiA2LjAyNUwxOS4yMTk5IDUuNzM2NUwxOSuNjM2MyA1Ljc2NTlMMjAuNTA0MiA1Ljc2NTlMMjEuMzE4OCA2LjQ4MzQ1TDIzLjcyMzcgMTEuODI1Nkw5LjE3NSAO3Ljk3NUw2Ljg3NSAOzYuODc1TDUuNSAzLjQ2MjVMNC44MjUgMi4xNTg3NUwxLjU1NiAxLjIyNzI1TDAgMi43NTc1TDkuODc1IDQuOTU3NUwxMy41NjY5IDYuNDcyMjVMOS45Mzc1IDkuOTM3NUw1LjUgMTIuNTYyNUwyLjUgMTMuNzVMMS43ODczIDEzLjYxMjVMMy45MDYyNSAxMy41NjI1TDQuMjI1IDEzLjM4NzVMNS4yMzgyNSA5LjcxNzU3TDQuNzI1IDExLjAzNzVMMS4yODc1IDExLjAzNzVMMy45MDYyNSAxMy41NjI1TDYuMDczMSAxNS4wNzA2TDcuMjk2NDggMTUuNjY4MUwxMS4wNjkgMTQuNzUwNEwxNS42MjUgMTIuNTYyNUwxNy4xNzUgMTIuMTI1TDE5LjYzNzUgMTEuNTc1TDE2Ljc3NSA5LjYyNUwxNC4xMjUgOC4wMjVMNy45MjUyNSA1LjMyODkzTDcuODU1NzUgNS40NTk5TDcuNjM3NSAxMy4xMjVsMi45Mzc1IDEuNzEyNUwxMC4xMjUgMTMuMDEyNUw0LjIyNSA3LjgyNUwzLjE3NSAxMC41MzUuMDgyNSAxMi4xNzUuMTI1IDEyLjQyNSAyLjUgMTMuNzUuMTI1IDE0LjMyNS4xMjUgMTQuNTUuNTUgMTUuMDcgMi43MjUgMTYuMTI1IDMuOTI1IDE1LjY1IDQuMjI1IDE1LjYzNzVMNS41IDcuOTc1TDYuODc1IDYuODc1TDEwLjggNi44NzVMMTAuOSA2Ljg3NVoiLz48L3N2Zz4=&logoColor=white"> (or `gym`)

## 🚀 Quick Start

To run this project and interact with the SARSA implementation, you will need a Python environment with Jupyter Notebook/Lab installed, along with the necessary scientific libraries.

### Prerequisites

*   **Python 3.8+** (Recommended)
*   **Jupyter Notebook** or **JupyterLab**

### Installation

1.  **Clone the repository**
    Begin by cloning the project repository to your local machine:
    ```bash
    git clone https://github.com/Mayank-Kumar-Maurya/CliffWalking-Reinforcement-SARSA.git
    cd CliffWalking-Reinforcement-SARSA
    ```

2.  **Set up a virtual environment**
    It's highly recommended to use a virtual environment to manage dependencies:
    ```bash
    # Create a virtual environment
    python -m venv venv
    
    # Activate the virtual environment
    # On macOS/Linux:
    source venv/bin/activate
    # On Windows:
    venv\Scripts\activate
    ```

3.  **Install dependencies**
    Install the required Python libraries using pip:
    ```bash
    pip install numpy matplotlib gymnasium
    ```
    *Note: If you encounter issues with `gymnasium` (a newer fork of `gym`), you might try `pip install gym` instead.*

4.  **Launch Jupyter Notebook**
    After installing dependencies, launch Jupyter Notebook from the project directory:
    ```bash
    jupyter notebook
    ```

5.  **Open and run the notebook**
    Your web browser should open to the Jupyter interface. Navigate to and open `SARSA.ipynb`. You can then execute all cells sequentially (`Cell > Run All`) to run the SARSA simulation and view the results, including plots and the learned policy.

## 📁 Project Structure

```
CliffWalking-Reinforcement-SARSA/
├── SARSA.ipynb       # The core Jupyter Notebook containing the SARSA algorithm implementation,
│                     # environment definition, training loop, and visualization code.
└── README.md         # This README file.
```

## 📈 Results & Visualizations

Upon successfully running the `SARSA.ipynb` notebook, you will observe in-line visualizations crucial for understanding the agent's learning process:
*   **Learning Curve Plot:** Cumulative reward obtained by the agent over many episodes. This tells how quickly and effectively the agent learns to navigate the Cliff Walking environment and avoid penalties.
*   **Learned Policy Visualization:** A grid representation of the Cliff Walking environment, where each cell indicates the optimal action (Up, Down, Left, or Right) that the agent has learned to take from that state to reach the goal safely.

## 🤝 Contributing

While this project serves as a focused implementation of SARSA for the Cliff Walking problem, contributions are welcome. If you have suggestions for improvements, bug fixes, or wish to extend the project (e.g., by comparing SARSA with Q-Learning within the same notebook, or adding more detailed analysis), please feel free to contribute.

To contribute:
1.  Fork the repository.
2.  Create a new branch for your feature or fix (`git checkout -b feature/your-feature-name`).
3.  Make your changes and commit them with descriptive messages (`git commit -m 'Add new feature'`).
4.  Push your changes to your new branch (`git push origin feature/your-feature-name`).
5.  Open a Pull Request to merge your changes into the main repository.

## 🙏 Acknowledgments

*   This project is inspired by fundamental concepts and examples found in classic Reinforcement Learning literature, particularly "Reinforcement Learning: An Introduction" by Richard S. Sutton and Andrew G. Barto.
*   Leverages the `NumPy` library for efficient numerical computation.
*   The `Gymnasium` (or `Gym`) library provides a standardized API for developing and comparing reinforcement learning algorithms.

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ by [<i>Mayank-Kumar-Maurya</i>]

</div>

