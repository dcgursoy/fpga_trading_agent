import gymnasium as gym
import numpy as np
import pandas as pd

class TradingEnv(gym.Env):
    """A custom stock trading environment for Gymnasium"""
    def __init__(self, df):
        super(TradingEnv, self).__init__()

        self.df = df
        # These are the feature columns the agent will see
        self.features = ['feature_sma_12', 'feature_rsi_14', 'feature_volume', 'feature_price_change']
        self.current_step = 0
        
        # Action space: 0: Hold, 1: Buy, 2: Sell
        self.action_space = gym.spaces.Discrete(3)
        
        # Observation space: The values of our features. Use float32 for efficiency.
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self.features),), dtype=np.float32
        )

        # Portfolio state
        self.initial_balance = 10000
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance

    def _next_observation(self):
        # Get the feature values for the current time step as a NumPy array
        obs = self.df[self.features].iloc[self.current_step].values
        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        # Reset the environment to its initial state
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        self.current_step = 0
        
        observation = self._next_observation()
        info = {'net_worth': self.net_worth}
        return observation, info

    def step(self, action):
        current_price = self.df['Close'].iloc[self.current_step]
        
        # Execute the action
        if action == 1: # Buy with all available cash
            if self.balance > 0:
                self.shares_held += self.balance / current_price
                self.balance = 0
        elif action == 2: # Sell all held shares
            if self.shares_held > 0:
                self.balance += self.shares_held * current_price
                self.shares_held = 0

        # Calculate new net worth
        new_net_worth = self.balance + (self.shares_held * current_price)
        
        # The reward is the change in net worth from the previous step
        reward = new_net_worth - self.net_worth
        self.net_worth = new_net_worth

        # Advance the time step
        self.current_step += 1
        
        # Check if the episode is done (reached the end of the data)
        done = self.current_step >= len(self.df) - 1

        # Get the next observation
        observation = self._next_observation()
        info = {'net_worth': self.net_worth}
        
        # The second boolean return value is for 'truncated', which we are not using
        return observation, reward, done, False, info