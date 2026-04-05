import numpy as np          # numerical computing
import pandas as pd         # data handling
import matplotlib.pyplot as plt   # plotting
import seaborn as sns       # advanced visualization
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier

import os
import sys
import glob
import xgboost as xgb
import lightgbm as lgb