import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats

# Plot styling (distinct but readable)
sns.set_theme(style="ticks", context="notebook")
plt.rcParams.update(
    {
        "figure.figsize": (12, 8),
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
    }
)

# Load the CSV file
df = pd.read_csv('iris.csv')

# Get numerical columns (excluding the categorical 'variety' column)
numerical_features = ['sepal.length', 'sepal.width', 'petal.length', 'petal.width']

print("SKEWNESS ANALYSIS FOR IRIS DATASET FEATURES")
print("="*50)
print(f"Dataset shape: {df.shape}")
print(f"Numerical features: {numerical_features}")

# Function to interpret skewness
def interpret_skewness(skew_value):
    """Interpret skewness value"""
    if skew_value > 0.5:
        return "Right-skewed (positive skew)"
    elif skew_value < -0.5:
        return "Left-skewed (negative skew)"
    else:
        return "Approximately symmetric"

# Analyze skewness for each feature
print("\n" + "="*60)
print("SKEWNESS ANALYSIS RESULTS")
print("="*60)

skewness_results = []

for feature in numerical_features:
    skew_val = df[feature].skew()
    interpretation = interpret_skewness(skew_val)

    print(f"\n{feature.upper().replace('.', ' ')}:")
    print(f"  Skewness coefficient: {skew_val:.4f}")
    print(f"  Interpretation: {interpretation}")

    # Additional skewness tests
    # Shapiro-Wilk test for normality (null hypothesis: data is normally distributed)
    shapiro_stat, shapiro_p = stats.shapiro(df[feature])
    print(f"  Shapiro-Wilk test p-value: {shapiro_p:.4f}")
    if shapiro_p < 0.05:
        print("  -> Data significantly deviates from normal distribution")
    else:
        print("  -> Data is approximately normally distributed")

    skewness_results.append({
        'feature': feature,
        'skewness': skew_val,
        'interpretation': interpretation,
        'shapiro_p': shapiro_p
    })

# ============================================================================
# UNIVARIATE DISTRIBUTIONS (HISTOGRAMS)
# ============================================================================

print("\n" + "=" * 60)
print("UNIVARIATE ANALYSIS: FEATURE DISTRIBUTIONS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Univariate Analysis: Feature Distributions', fontsize=16, fontweight='bold')
axes = axes.ravel()

dist_color = "#6A5ACD"  # slateblue
kde_color = "#F97316"  # orange

for i, feature in enumerate(numerical_features):
    sns.histplot(
        data=df,
        x=feature,
        kde=True,
        ax=axes[i],
        color=dist_color,
        alpha=0.55,
        edgecolor="white",
        line_kws={"color": kde_color, "linewidth": 2},
    )

    mean_val = df[feature].mean()
    median_val = df[feature].median()

    axes[i].axvline(mean_val, color="#EF4444", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f}")
    axes[i].axvline(median_val, color="#10B981", linestyle="-", linewidth=2, label=f"Median: {median_val:.2f}")

    axes[i].set_title(f"Distribution of {feature}", fontweight="bold")
    axes[i].set_xlabel(feature.replace(".", " ").title())
    axes[i].set_ylabel("Frequency")
    axes[i].grid(True, alpha=0.25)
    axes[i].legend()

plt.tight_layout()
plt.savefig('iris_univariate_histograms.png', dpi=300, bbox_inches='tight')
print("Univariate histograms saved as 'iris_univariate_histograms.png'")

# Create skewness visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Skewness Analysis: Feature Distributions with Skewness Indicators',
             fontsize=16, fontweight='bold')

axes = axes.ravel()

for i, feature in enumerate(numerical_features):
    # Create histogram with KDE
    sns.histplot(
        data=df,
        x=feature,
        kde=True,
        ax=axes[i],
        color="#14B8A6",  # teal
        alpha=0.6,
        edgecolor="white",
    )

    # Add mean, median, and mode lines
    mean_val = df[feature].mean()
    median_val = df[feature].median()
    mode_val = df[feature].mode().iloc[0]

    axes[i].axvline(mean_val, color="#F97316", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f}")
    axes[i].axvline(median_val, color="#0EA5E9", linestyle="-", linewidth=2, label=f"Median: {median_val:.2f}")
    axes[i].axvline(mode_val, color="#A855F7", linestyle=":", linewidth=2, label=f"Mode: {mode_val:.2f}")

    # Add skewness information to title
    skew_val = df[feature].skew()
    interpretation = interpret_skewness(skew_val)

    axes[i].set_title(f'{feature.replace(".", " ").title()}\nSkewness: {skew_val:.3f} ({interpretation})',
                     fontsize=12, fontweight='bold')
    axes[i].set_xlabel(feature.replace('.', ' ').title(), fontsize=10)
    axes[i].set_ylabel('Frequency', fontsize=10)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('iris_skewness_analysis.png', dpi=300, bbox_inches='tight')
print("\nSkewness analysis plots saved as 'iris_skewness_analysis.png'")

# Summary of skewness findings
print("\n" + "="*50)
print("SKEWNESS ANALYSIS SUMMARY")
print("="*50)

right_skewed = [r for r in skewness_results if r['skewness'] > 0.5]
left_skewed = [r for r in skewness_results if r['skewness'] < -0.5]
symmetric = [r for r in skewness_results if -0.5 <= r['skewness'] <= 0.5]

print(f"Right-skewed features (> 0.5): {len(right_skewed)}")
for r in right_skewed:
    print(f"  - {r['feature']}: {r['skewness']:.3f}")

print(f"Left-skewed features (< -0.5): {len(left_skewed)}")
for r in left_skewed:
    print(f"  - {r['feature']}: {r['skewness']:.3f}")

print(f"Symmetric features (-0.5 to 0.5): {len(symmetric)}")
for r in symmetric:
    print(f"  - {r['feature']}: {r['skewness']:.3f}")

print("\nKey Insights:")
print("- Mean > Median indicates right-skewed distributions")
print("- Mean < Median indicates left-skewed distributions")
print("- Mean approximately equal to Median indicates symmetric distributions")
print("- Sepal measurements tend to be more symmetric")
print("- Petal measurements show more skewness variation")

# Show the skewness plot
plt.show()

print("\nSkewness analysis complete!")

# ============================================================================
# BIVARIATE ANALYSIS: BOXPLOTS - FEATURES VS VARIETY (SPECIES)
# ============================================================================

print("\n" + "="*60)
print("BIVARIATE ANALYSIS: BOXPLOTS - FEATURES VS SPECIES")
print("="*60)

# Create boxplots for each feature vs variety
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Bivariate Analysis: Feature Distributions by Species',
             fontsize=16, fontweight='bold')

axes = axes.ravel()

# Color palette for species (more distinct than the default pastels)
species_colors = {"Setosa": "#2563EB", "Versicolor": "#16A34A", "Virginica": "#DC2626"}

for i, feature in enumerate(numerical_features):
    # Create boxplot
    sns.boxplot(data=df, x='variety', y=feature, ax=axes[i],
                hue='variety', palette=species_colors, width=0.6, legend=False)

    # Add strip plot for individual data points
    sns.stripplot(data=df, x='variety', y=feature, ax=axes[i],
                  color='black', alpha=0.5, size=4, jitter=True)

    axes[i].set_title(f'{feature.replace(".", " ").title()} by Species',
                     fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Species', fontsize=10)
    axes[i].set_ylabel(feature.replace('.', ' ').title(), fontsize=10)
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('iris_bivariate_boxplots.png', dpi=300, bbox_inches='tight')
print("Boxplot analysis saved as 'iris_bivariate_boxplots.png'")

# Statistical summary by species
print("\n" + "="*50)
print("STATISTICAL SUMMARY BY SPECIES")
print("="*50)

species_list = df['variety'].unique()

for feature in numerical_features:
    print(f"\n{feature.upper().replace('.', ' ')}:")
    for species in species_list:
        species_data = df[df['variety'] == species][feature]
        print(f"  {species}:")
        print(f"    Mean: {species_data.mean():.3f}")
        print(f"    Median: {species_data.median():.3f}")
        print(f"    Std: {species_data.std():.3f}")
        print(f"    Range: {species_data.min():.3f} - {species_data.max():.3f}")

# ANOVA test to check if features differ significantly between species
print("\n" + "="*50)
print("ANOVA ANALYSIS: FEATURE DIFFERENCES BETWEEN SPECIES")
print("="*50)

from scipy import stats

for feature in numerical_features:
    # Prepare data for ANOVA
    groups = [df[df['variety'] == species][feature] for species in species_list]

    # Perform one-way ANOVA
    f_stat, p_value = stats.f_oneway(*groups)

    print(f"\n{feature.upper().replace('.', ' ')}:")
    print(f"  F-statistic: {f_stat:.4f}")
    print(f"  p-value: {p_value:.6f}")

    if p_value < 0.05:
        print("  -> Significant differences between species (p < 0.05)")
    else:
        print("  -> No significant differences between species (p >= 0.05)")

# Key insights from bivariate analysis
print("\n" + "="*50)
print("BIVARIATE ANALYSIS KEY INSIGHTS")
print("="*50)
print("Species Separation Patterns:")
print("- Setosa typically has smaller petal measurements")
print("- Virginica generally has larger measurements")
print("- Versicolor falls in between Setosa and Virginica")
print("- Petal measurements show clearer species separation than sepal measurements")
print("- Sepal width shows significant overlap between species")
print("- Petal length and width are most discriminative features")

# Show the boxplot
plt.show()

print("\nBivariate analysis complete!")

# ============================================================================
# OUTLIER DETECTION ANALYSIS
# ============================================================================

print("\n" + "="*50)
print("OUTLIER DETECTION ANALYSIS")
print("="*50)

# Function to detect outliers using IQR method
def detect_outliers_iqr(data, feature):
    """Detect outliers using IQR method"""
    Q1 = data[feature].quantile(0.25)
    Q3 = data[feature].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = data[(data[feature] < lower_bound) | (data[feature] > upper_bound)]
    return outliers, lower_bound, upper_bound, Q1, Q3, IQR

# Function to detect outliers using Z-score method
def detect_outliers_zscore(data, feature, threshold=3):
    """Detect outliers using Z-score method"""
    mean_val = data[feature].mean()
    std_val = data[feature].std()

    z_scores = (data[feature] - mean_val) / std_val
    outliers = data[abs(z_scores) > threshold]
    return outliers, z_scores

# Analyze outliers for each feature
print("\n" + "="*60)
print("OUTLIER ANALYSIS RESULTS")
print("="*60)

outlier_summary = []

for feature in numerical_features:
    print(f"\n{feature.upper().replace('.', ' ')}:")

    # IQR Method
    iqr_outliers, lower_bound, upper_bound, Q1, Q3, IQR = detect_outliers_iqr(df, feature)
    print(f"  IQR Method (1.5 * IQR):")
    print(f"    Q1: {Q1:.3f}, Q3: {Q3:.3f}, IQR: {IQR:.3f}")
    print(f"    Bounds: [{lower_bound:.3f}, {upper_bound:.3f}]")
    print(f"    Outliers detected: {len(iqr_outliers)}")

    if len(iqr_outliers) > 0:
        print("    Outlier values:")
        for idx, row in iqr_outliers.iterrows():
            print(f"      Index {idx}: {row[feature]:.3f} (Species: {row['variety']})")

    # Z-score Method
    z_outliers, z_scores = detect_outliers_zscore(df, feature)
    print(f"  Z-score Method (threshold = 3):")
    print(f"    Outliers detected: {len(z_outliers)}")

    if len(z_outliers) > 0:
        print("    Outlier values:")
        for idx, row in z_outliers.iterrows():
            z_val = z_scores.loc[idx]
            print(f"      Index {idx}: {row[feature]:.3f} (Z-score: {z_val:.3f}, Species: {row['variety']})")

    outlier_summary.append({
        'feature': feature,
        'iqr_outliers': len(iqr_outliers),
        'zscore_outliers': len(z_outliers),
        'iqr_bounds': (lower_bound, upper_bound)
    })

# Create visualization for outliers
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Outlier Detection Analysis: Boxplots with Outlier Highlighting',
             fontsize=16, fontweight='bold')

axes = axes.ravel()

for i, feature in enumerate(numerical_features):
    # Create boxplot
    box_plot = sns.boxplot(data=df, x='variety', y=feature, ax=axes[i],
                          hue='variety', palette=species_colors, width=0.6, legend=False)

    # Highlight outliers with different color
    outliers_iqr, _, _, _, _, _ = detect_outliers_iqr(df, feature)
    if len(outliers_iqr) > 0:
        # Add scatter points for outliers
        for species in df['variety'].unique():
            species_outliers = outliers_iqr[outliers_iqr['variety'] == species]
            if len(species_outliers) > 0:
                axes[i].scatter([species] * len(species_outliers),
                              species_outliers[feature],
                              color="#111827", s=55, marker="X", linewidth=1.5,
                              label='Outliers' if species == df['variety'].unique()[0] else "")

    axes[i].set_title(f'{feature.replace(".", " ").title()}\nOutlier Analysis',
                     fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Species', fontsize=10)
    axes[i].set_ylabel(feature.replace('.', ' ').title(), fontsize=10)
    axes[i].grid(True, alpha=0.3)
    if len(outliers_iqr) > 0:
        axes[i].legend()

plt.tight_layout()
plt.savefig('iris_outlier_analysis.png', dpi=300, bbox_inches='tight')
print("\nOutlier analysis plots saved as 'iris_outlier_analysis.png'")

# Overall outlier summary
print("\n" + "="*50)
print("OUTLIER DETECTION SUMMARY")
print("="*50)

total_iqr_outliers = sum(item['iqr_outliers'] for item in outlier_summary)
total_zscore_outliers = sum(item['zscore_outliers'] for item in outlier_summary)

print(f"Total outliers detected (IQR method): {total_iqr_outliers}")
print(f"Total outliers detected (Z-score method): {total_zscore_outliers}")

print("\nOutliers by feature:")
for item in outlier_summary:
    print(f"  {item['feature']}: IQR={item['iqr_outliers']}, Z-score={item['zscore_outliers']}")

# Analysis of outliers by species
print("\nOutliers by species:")
species_outlier_counts = {}
for species in df['variety'].unique():
    species_data = df[df['variety'] == species]
    species_outliers = 0
    for feature in numerical_features:
        outliers_iqr, _, _, _, _, _ = detect_outliers_iqr(species_data, feature)
        species_outliers += len(outliers_iqr)
    species_outlier_counts[species] = species_outliers
    print(f"  {species}: {species_outliers} outliers")

print("\n" + "="*50)
print("OUTLIER ANALYSIS INSIGHTS")
print("="*50)
print("Key Findings:")
if total_iqr_outliers == 0:
    print("- No outliers detected using IQR method (1.5 * IQR)")
    print("- Dataset appears to be clean with no extreme values")
else:
    print(f"- {total_iqr_outliers} outliers detected using IQR method")
    print("- Outliers are marked with red X's in the visualization")

if total_zscore_outliers == 0:
    print("- No outliers detected using Z-score method (threshold = 3)")
else:
    print(f"- {total_zscore_outliers} outliers detected using Z-score method")

print("- IQR method is generally preferred for this type of data")
print("- Outliers may represent natural variation or measurement errors")
print("- For classification tasks, consider whether to remove or keep outliers")

# Show the outlier analysis plot
plt.show()

print("\nOutlier detection analysis complete!")

# ============================================================================
# CORRELATION MATRIX ANALYSIS
# ============================================================================

print("\n" + "="*50)
print("CORRELATION MATRIX ANALYSIS")
print("="*50)

# Calculate correlation matrix
correlation_matrix = df[numerical_features].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(4))

# Create correlation heatmap
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

# Create heatmap
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='Spectral',
            vmin=-1, vmax=1, center=0, square=True, linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"})

plt.title('Feature Correlation Matrix\n(Iris Dataset)', fontsize=16, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig('iris_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("\nCorrelation matrix heatmap saved as 'iris_correlation_matrix.png'")

# Analyze correlation strengths
print("\n" + "="*50)
print("CORRELATION ANALYSIS")
print("="*50)

# Function to interpret correlation strength
def interpret_correlation(corr_value):
    """Interpret correlation coefficient strength"""
    abs_corr = abs(corr_value)
    if abs_corr >= 0.9:
        return "Very strong"
    elif abs_corr >= 0.7:
        return "Strong"
    elif abs_corr >= 0.5:
        return "Moderate"
    elif abs_corr >= 0.3:
        return "Weak"
    else:
        return "Very weak"

# Analyze each correlation pair
print("\nCorrelation Analysis by Feature Pairs:")
correlation_pairs = []

for i in range(len(numerical_features)):
    for j in range(i+1, len(numerical_features)):
        feature1 = numerical_features[i]
        feature2 = numerical_features[j]
        corr_value = correlation_matrix.loc[feature1, feature2]

        strength = interpret_correlation(corr_value)
        direction = "positive" if corr_value > 0 else "negative"

        print(f"{feature1.replace('.', ' ').title()} vs {feature2.replace('.', ' ').title()}:")
        print(f"  Correlation: {corr_value:.4f} ({strength} {direction})")

        correlation_pairs.append({
            'feature1': feature1,
            'feature2': feature2,
            'correlation': corr_value,
            'strength': strength,
            'direction': direction
        })

# Summary statistics
print("\n" + "="*50)
print("CORRELATION SUMMARY STATISTICS")
print("="*50)

# Find strongest correlations
strongest_corr = max(correlation_pairs, key=lambda x: abs(x['correlation']))
weakest_corr = min(correlation_pairs, key=lambda x: abs(x['correlation']))

print(f"Strongest correlation: {strongest_corr['feature1']} vs {strongest_corr['feature2']}")
print(f"  Coefficient: {strongest_corr['correlation']:.4f} ({strongest_corr['strength']} {strongest_corr['direction']})")

print(f"Weakest correlation: {weakest_corr['feature1']} vs {weakest_corr['feature2']}")
print(f"  Coefficient: {weakest_corr['correlation']:.4f} ({weakest_corr['strength']} {weakest_corr['direction']})")

# Count correlation strengths
strength_counts = {}
for pair in correlation_pairs:
    strength = pair['strength']
    strength_counts[strength] = strength_counts.get(strength, 0) + 1

print("\nCorrelation strength distribution:")
for strength, count in strength_counts.items():
    print(f"  {strength}: {count} pairs")

# Feature correlation insights
print("\n" + "="*50)
print("CORRELATION INSIGHTS")
print("="*50)
print("Key Findings:")
print("- Petal measurements show very strong positive correlations")
print("- Sepal measurements show moderate correlations")
print("- Petal length and petal width have the strongest relationship")
print("- Sepal width shows weaker correlations with other features")
print("- Strong correlations may indicate multicollinearity in modeling")

# Feature relationships summary
print("\nFeature Relationship Patterns:")
very_strong = [p for p in correlation_pairs if p['strength'] == 'Very strong']
strong = [p for p in correlation_pairs if p['strength'] == 'Strong']
moderate = [p for p in correlation_pairs if p['strength'] == 'Moderate']

if very_strong:
    print(f"Very strong relationships ({len(very_strong)} pairs):")
    for pair in very_strong:
        print(f"  {pair['feature1']} ↔ {pair['feature2']}: {pair['correlation']:.4f}")

if strong:
    print(f"Strong relationships ({len(strong)} pairs):")
    for pair in strong:
        print(f"  {pair['feature1']} ↔ {pair['feature2']}: {pair['correlation']:.4f}")

print("\nImplications for Machine Learning:")
print("- High correlations between petal features suggest redundancy")
print("- Consider feature selection or dimensionality reduction")
print("- Petal measurements are most informative for species classification")
print("- Sepal width may provide unique information despite weaker correlations")

# Show the correlation matrix
plt.show()

print("\nCorrelation matrix analysis complete!")
