import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import streamlit as st


def add_sleep_habit_features(df_in):
  df_out = df_in.copy()
  if {"bedtime_phone_minutes", "screen_brightness_pct"}.issubset(df_out.columns):
    df_out["evening_screen_load"] = df_out["bedtime_phone_minutes"].fillna(
        0
    ) * (df_out["screen_brightness_pct"].fillna(0) / 100.0)
  if {"bedtime_phone_minutes", "physical_activity_min"}.issubset(
      df_out.columns
  ):
    df_out["phone_to_activity_ratio"] = df_out["bedtime_phone_minutes"].fillna(
        0
    ) / (df_out["physical_activity_min"].fillna(0).clip(lower=0) + 1.0)
  return df_out


@st.cache_resource
def load_model_from_csv(csv_path="bedtime_screentime_sleep_debt.csv"):
  df = (
      pd.read_csv(csv_path)
      .dropna(subset=["sleep_debt_category"])
      .drop_duplicates()
  )
  candidate_features = [
      "bedtime_phone_minutes",
      "caffeine_post_5pm_mg",
      "physical_activity_min",
      "screen_brightness_pct",
      "blue_light_filter_active",
      "occupation_type",
      "chronotype",
      "gender",
      "primary_bedtime_app",
  ]
  selected = [c for c in candidate_features if c in df.columns]
  X = add_sleep_habit_features(df[selected])
  y = df["sleep_debt_category"]

  X_train, _, y_train, _ = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )
  num_cols = X_train.select_dtypes(
      include=["int64", "int32", "float64", "float32"]
  ).columns.tolist()
  cat_cols = X_train.select_dtypes(
      include=["object", "category", "bool"]
  ).columns.tolist()

  preprocessor = ColumnTransformer([
      (
          "num",
          Pipeline([
              ("imputer", SimpleImputer(strategy="median")),
              ("scaler", StandardScaler()),
          ]),
          num_cols,
      ),
      (
          "cat",
          Pipeline([
              ("imputer", SimpleImputer(strategy="most_frequent")),
              ("encoder", OneHotEncoder(handle_unknown="ignore")),
          ]),
          cat_cols,
      ),
  ])

  pipe = Pipeline([
      ("preprocessor", preprocessor),
      (
          "classifier",
          RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
      ),
  ])
  pipe.fit(X_train, y_train)
  return pipe
