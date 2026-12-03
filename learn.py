from pathlib import Path

import pandas as pd

csv_path = Path(__file__).with_name("synthetic_well_logs.csv")
df = pd.read_csv(csv_path).rename(columns={"DEPTH_MD": "DEPT"})
print(df.head())
print(df.describe())

import matplotlib.pyplot as plt

well_name = df["WELL"].iloc[0]
well_df = df[df["WELL"] == well_name].copy()

fig, axes = plt.subplots(1, 2, figsize=(6, 8), sharey=True)
axes[0].plot(well_df["GR"], well_df["DEPT"], color="green")
axes[0].set_xlabel("GR (API)")
axes[1].plot(well_df["RHOB"], well_df["DEPT"], color="red")
axes[1].set_xlabel("RHOB (g/cc)")
axes[0].invert_yaxis()
axes[0].set_ylabel("Depth (m)")
plt.show()

import lasio

las = lasio.LASFile()
null_value = -999.25
las.well.NULL.value = null_value
las.append_curve("DEPT", well_df["DEPT"].to_numpy(), unit="m")
for curve, unit in {
	"GR": "API",
	"RHOB": "g/cc",
	"NPHI": "v/v",
	"DT": "us/ft",
	"RDEP": "ohm.m",
	"CALI": "in",
}.items():
	las.append_curve(curve, well_df[curve].fillna(null_value).to_numpy(), unit=unit)
las.well.WELL.value = str(well_name)
las.write("test_well.las", version=2.0)

back = lasio.read("test_well.las")
print(back.keys())
print(back.df().head())

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

train_df = df[df["WELL"].isin(["WELL_A", "WELL_B"])].dropna(subset=["LITH"])
test_df = df[df["WELL"] == "WELL_C"].dropna(subset=["LITH"])

features = ["GR", "RHOB"]
X_train, y_train = train_df[features], train_df["LITH"]
X_test, y_test = test_df[features], test_df["LITH"]
model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=0))
model.fit(X_train, y_train)
print("Training wells: WELL_A and WELL_B")
print("Test well: WELL_C")
print("WELL_C accuracy:", model.score(X_test, y_test))
