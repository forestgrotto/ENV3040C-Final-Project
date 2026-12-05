#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Name: Addyson Centurion
#Date: 12/4/26
#Assignment: Final Project


# In[2]:


#setting up data

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("data.csv")
output = "results/"
os.makedirs(output, exist_ok=True)


# In[3]:


#chamber geometry from author's 03 analysis.R in zenodo:

chamber_diameter = 0.55
planar_area = np.pi * (chamber_diameter/2) ** 2
chamber_vol_gbr = 0.08
chamber_vol_hawaii = planar_area * 0.15 + (0.2/3) * planar_area


# In[4]:


#creating dictionary for variables and axis labels:

variables = {
    "R": "Respiration (mg O$_2$ m$^{-2}$ min$^{-1}$)", 
    "GPP": "Gross primary production (mg O$_2$ m$^{-2}$ min$^{-1}$)", 
    "NCP": "Net community production (mg O$_2$ m$^{-2}$ min$^{-1}$)",
    "volume": "Patch volume (L)",
    "rugosity": "Rugosity (surface area / planar area)",
    "surface_area": "3D surface area (m$^2$)",
    "planar_area": "Planar area (m$^2$)",
    "light_day": "Light, photosynthesis run (sensor units)",
    "light_resp": "Light, respiration run (sensor units)",
    "tempO2_day": "O$_2$ probe temperature, photosynthesis run (°C)",
    "tempO2_resp": "O$_2$ probe temperature, respiration run (°C)",
    "temp_logger_day": "Logger temperature, photosynthesis run (°C)",
    "temp_logger_resp": "Logger temperature, respiration run (°C)",
}

columns = list(variables)
pairs = [("volume", "R"), ("rugosity", "R"), ("volume", "rugosity")]
colors = {"GBR": "tab:blue", "Hawaii": "tab:orange"}


# In[5]:


#dropping the pump and probe-swap runs, like the authors do

df = df[~df["siteRep"].str.contains("pump|swap")].copy()

#water volume = chamber volume minus the volume displaced 

chamber = np.where(df["region"] == "GBR", chamber_vol_gbr, chamber_vol_hawaii)
water = chamber - df["Volm3"]
water = np.where(df["dominant"] == "Sand", chamber_vol_gbr, water)


# In[6]:


df["R"] = (df["r.slp"] * water / planar_area).abs()
df["NCP"] = df["p.slp"] * water / planar_area
df["GPP"] = df["NCP"] + df["R"]
df["volume"] = df["Volm3"] * 1000

df = df.rename(columns = {
    "Rug": "rugosity", "SAm2": "surface_area", "PA": "planar_area",
    "parPS": "light_day", "parR": "light_resp", "tempO2_PS": "tempO2_day",
    "tempO2_R": "tempO2_resp", "tempHOBO_PS": "temp_logger_day",
    "tempHOBO_R": "temp_logger_resp", "dom": "dominant_taxon",
})
    


# In[7]:


#averaging the replicated probes

combine_rules = {column: "mean" for column in variables}
combine_rules["region"] = "first"
combine_rules["dominant_taxon"] = "first"
plots = df.dropna(subset=["R"]).groupby("site", as_index=False).agg(combine_rules)


# In[8]:


plots.to_csv(output + "plot_level_data.csv", index=False)
print(f"{len(plots)} reef plots")

#printing summary statistics for all of the plots and regions

groups =  [("", plots)]
for region, group in plots.groupby("region"):
    groups.append(("_" + region, group))
    
for suffix, data in groups:
    table = data[columns].agg(["count", "mean", "median", "std"]).T
    table["count"] = table["count"].astype(int)
    table.to_csv(output + f"summary_statistics{suffix}.csv")
    print("\nSummary statistics" + suffix)
    print(table.round(3).to_string())
                               
#creating histograms

fig, axes = plt.subplots(5, 3, figsize=(13, 17))
for ax, col in zip(axes.flat, columns):
    x = plots[col].dropna()
    ax.hist(x, bins=np.histogram_bin_edges(x, bins="auto"),
            color="steelblue", edgecolor="white")
    ax.axvline(x.mean(), color="black", label="mean")
    ax.axvline(x.median(), color="darkorange", linestyle="--", label="median")
    ax.set_xlabel(variables[col], fontsize=9)
    ax.set_ylabel("Number of plots")
    
for ax in axes.flat[len(columns):]:
    ax.axis("off")

axes.flat[0].legend()
fig.tight_layout()
fig.savefig(output + "histograms.png", dpi=200)


# In[9]:


#creating figure 1

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, col in zip(axes, ["R", "volume"]):
    ax.hist(plots[col], bins=20, color="steelblue", edgecolor="white")
    ax.set_xlabel(variables[col])
    ax.set_ylabel("Number of plots")
fig.tight_layout()
fig.savefig(output + "figure1_histograms.png", dpi=300)


# In[10]:


#correlation
rows = []
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, (x, y) in zip(axes, pairs):
    pearson = stats.pearsonr(plots[x], plots[y])
    spearman = stats.spearmanr(plots[x], plots[y])
    fit = stats.linregress(plots[x], plots[y])
    rows.append({
        "x": x, "y": y, "n": len(plots),
        "pearson_r": pearson.statistic, "pearson_p": pearson.pvalue,
        "spearman_rho": spearman.statistic, "spearman_p": spearman.pvalue,
        "slope": fit.slope, "slope_se": fit.stderr,
        "intercept": fit.intercept, "R2": fit.rvalue ** 2, "p": fit.pvalue,
    })
    
    for region, group in plots.groupby("region"):
        ax.scatter(group[x], group[y], color=colors[region], label=region, alpha=0.75)
    line = np.array([plots[x].min(), plots[x].max()])
    ax.plot(line, fit.intercept + fit.slope * line, color="black")
    ax.set_title(f"y = {fit.slope:.3g}x + {fit.intercept:.3g}, R^2 = {fit.rvalue**2:.2f}")
    ax.set_xlabel(variables[x])
    ax.set_ylabel(variables[y])
    
axes[0].legend()
fig.tight_layout()
fig.savefig(output + "scatter_regressions.png", dpi=200)

table = pd.DataFrame(rows)
table.to_csv(output + "correlation_regression.csv", index=False)
print(table.T.to_string(header=False))


# In[11]:


#creating figure 2

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
for ax, x in zip(axes, ["volume", "rugosity"]):
    fit = stats.linregress(plots[x], plots["R"])
    r = stats.pearsonr(plots[x], plots["R"]).statistic
    rho = stats.spearmanr(plots[x], plots["R"]).statistic
    for region, group in plots.groupby("region"):
        ax.scatter(group[x], group["R"], color=colors[region], label=region, alpha=0.75)
    line = np.array([plots[x].min(), plots[x].max()])
    ax.plot(line, fit.intercept + fit.slope * line, color="black")
    ax.set_title(f"Pearson r = {r:.2f}, Spearman ρ = {rho:.2f}, R^2 = {fit.rvalue**2:.2f}", fontsize=9)
    ax.set_xlabel(variables[x])
    
axes[0].set_ylabel(variables["R"])
axes[0].legend()
fig.tight_layout()
fig.savefig(output + "figure2_scatter.png", dpi=300)


# In[12]:


#bootstrap to test hypothesis

rng = np.random.default_rng(42)
differences = []

for i in range(10000):
    sample = plots.sample(n=len(plots), replace=True, random_state=rng)
    r2_volume = sample["R"].corr(sample["volume"]) **2
    r2_rugosity = sample["R"].corr(sample["rugosity"]) **2
    differences.append(r2_volume - r2_rugosity)
    
low, high = np.percentile(differences, [2.5, 97.5])
print(f"95% CI: {low:.2f} to {high:.2f}")
                          


# In[13]:


#dimensionality reduction and clustering

pca_data = plots[columns + ["dominant_taxon"]].dropna()
raw_values = pca_data[columns].to_numpy(dtype=float)
standardized = (raw_values - raw_values.mean(axis=0)) / raw_values.std(axis=0)
plot_coords, singular_values, components = np.linalg.svd(standardized, full_matrices=False)
scores = plot_coords * singular_values
evr = singular_values **2 / np.sum(singular_values **2)
loadings = pd.DataFrame(components.T, index=columns,
                         columns=[f"PC{i+1}" for i in range(len(singular_values))])
print(f"{len(pca_data)} plots used in PCA")
print("Variance explained:", evr.round(3))
loadings.to_csv(output + "pc_loadings.csv")

ax = loadings[["PC1", "PC2"]].plot.bar(figsize=(10, 5), color=["steelblue", "darkorange"])
ax.set_ylabel("Weight")
ax.set_title(f"PC1 ({evr[0]*100:.1f}%) and PC2 ({evr[1]*100:.1f}%) weights")
plt.tight_layout()
plt.savefig(output + "pc_weights.png", dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(8, 5.5))
for taxon in sorted(pca_data["dominant_taxon"].unique()):
    is_taxon = (pca_data["dominant_taxon"] == taxon).to_numpy()
    ax.scatter(scores[is_taxon, 0], scores[is_taxon, 1], label=taxon, alpha=0.8, s=45)

ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
ax.legend(title="Dominant taxon", fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig(output + "pca_plot.png", dpi=200)


# In[ ]:




