import os
import csv
import warnings
from io import StringIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# STUDENT BUS ROUTE REDESIGN
# Complete data cleaning, analysis, clustering and reporting
# ============================================================

DATA_FILE = "data/bus_data_raw.csv"
CLEAN_FILE = "data/bus_data_cleaned.csv"
OUTPUT_DIR = "outputs"
PLOT_DIR = os.path.join(OUTPUT_DIR, "visualizations")

os.makedirs("data", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def load_dataset(path):
    """
    Load the CSV. If the file was accidentally saved with each
    complete row inside one quoted field, unwrap each row and
    parse the original delimiter again.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Make sure bus_data_raw.csv is inside the data folder."
        )

    # First try normal CSV loading.
    data = pd.read_csv(path, encoding="utf-8-sig")

    if data.shape[1] > 1:
        return data

    # A one-column result may mean the entire row was wrapped
    # inside quotes, or the file uses tabs/semicolons.
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        lines = file.read().splitlines()

    if not lines:
        raise ValueError("The dataset file is empty.")

    cleaned_lines = []
    for line in lines:
        line = line.strip()
        # Remove one pair of outer quotes around a complete row.
        if len(line) >= 2 and line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        cleaned_lines.append(line)

    header = cleaned_lines[0]
    delimiters = [",", "\t", ";"]
    delimiter = max(delimiters, key=header.count)

    if header.count(delimiter) == 0:
        raise ValueError(
            "Could not identify the CSV delimiter. "
            "Expected comma, tab, or semicolon-separated data."
        )

    repaired = pd.read_csv(
        StringIO("\n".join(cleaned_lines)),
        sep=delimiter,
        engine="python"
    )

    if repaired.shape[1] <= 1:
        raise ValueError(
            "Dataset still contains only one column. "
            "Open data/bus_data_raw.csv and check its delimiter/format."
        )

    return repaired


def save_text(path, content):
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOT_DIR, filename),
        dpi=160,
        bbox_inches="tight"
    )
    plt.close()


def main():
    print("\n========================================")
    print("STUDENT BUS ROUTE REDESIGN")
    print("========================================")

    # 1. LOAD DATASET
    print("\n[1/8] Loading bus dataset...")
    df = load_dataset(DATA_FILE)
    df.columns = [str(column).strip() for column in df.columns]

    print("Dataset shape:", df.shape)
    print("Number of columns:", len(df.columns))

    if "Route_ID" not in df.columns:
        raise ValueError(
            "Route_ID column was not found. "
            "Check that the dataset has been parsed correctly."
        )

    original_rows = len(df)
    original_columns = len(df.columns)
    original_missing = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    missing_by_column = df.isna().sum()

    # 2. REMOVE DUPLICATES
    print("\n[2/8] Removing duplicate records...")
    df = df.drop_duplicates().copy()
    duplicates_removed = original_rows - len(df)

    # 3. CONVERT DATA TYPES
    print("\n[3/8] Converting data types...")
    if "Trip_Date" in df.columns:
        df["Trip_Date"] = pd.to_datetime(
            df["Trip_Date"], errors="coerce"
        )

    # Convert known numeric fields to numeric values.
    numeric_candidates = [
        "Distance_km",
        "Scheduled_Duration_Minutes",
        "Actual_Duration_Minutes",
        "Number_of_Students",
        "Seating_Capacity",
        "Fuel_Consumption_Litres",
        "Number_of_Stops",
        "Delay_Minutes",
        "Average_Speed_kmph",
        "Occupancy_Percentage",
        "Fuel_Per_Km"
    ]

    for column in numeric_candidates:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # 4. MISSING VALUE IMPUTATION
    print("\n[4/8] Handling missing values...")
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    imputed_numeric = 0
    imputed_categorical = 0

    for column in numeric_columns:
        missing_count = int(df[column].isna().sum())
        if missing_count > 0:
            median_value = df[column].median()
            if pd.notna(median_value):
                df[column] = df[column].fillna(median_value)
                imputed_numeric += missing_count

    for column in categorical_columns:
        missing_count = int(df[column].isna().sum())
        if missing_count > 0:
            mode_values = df[column].mode(dropna=True)
            if not mode_values.empty:
                df[column] = df[column].fillna(mode_values.iloc[0])
                imputed_categorical += missing_count

    # 5. FEATURE ENGINEERING
    print("\n[5/8] Performing feature engineering...")

    if {
        "Actual_Duration_Minutes",
        "Scheduled_Duration_Minutes"
    }.issubset(df.columns):
        df["Delay_Minutes"] = (
            df["Actual_Duration_Minutes"]
            - df["Scheduled_Duration_Minutes"]
        ).clip(lower=0)

    if {"Number_of_Students", "Seating_Capacity"}.issubset(df.columns):
        capacity = df["Seating_Capacity"].replace(0, np.nan)
        df["Occupancy_Percentage"] = (
            df["Number_of_Students"] / capacity
        ) * 100

    if {"Fuel_Consumption_Litres", "Distance_km"}.issubset(df.columns):
        distance = df["Distance_km"].replace(0, np.nan)
        df["Fuel_Per_Km"] = df["Fuel_Consumption_Litres"] / distance

    # Derived numeric values can introduce NaN or infinity.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    for column in df.select_dtypes(include=np.number).columns:
        median_value = df[column].median()
        if pd.notna(median_value):
            df[column] = df[column].fillna(median_value)

    # Fill remaining categorical missing values, if any.
    for column in df.select_dtypes(include=["object", "category"]).columns:
        if df[column].isna().any():
            mode_values = df[column].mode(dropna=True)
            if not mode_values.empty:
                df[column] = df[column].fillna(mode_values.iloc[0])

    # Feature category columns (only when they are not already supplied).
    if "Delay_Minutes" in df.columns and "Delay_Category" not in df.columns:
        df["Delay_Category"] = pd.cut(
            df["Delay_Minutes"],
            bins=[-np.inf, 5, 15, np.inf],
            labels=["Low", "Medium", "High"]
        )

    if "Distance_km" in df.columns and "Route_Distance_Category" not in df.columns:
        df["Route_Distance_Category"] = pd.cut(
            df["Distance_km"],
            bins=[-np.inf, 10, 25, np.inf],
            labels=["Short", "Medium", "Long"]
        )

    if "Occupancy_Percentage" in df.columns:
        if "Overcrowding_Status" not in df.columns:
            df["Overcrowding_Status"] = np.where(
                df["Occupancy_Percentage"] > 100,
                "Overcrowded",
                "Within Capacity"
            )
        if "Passenger_Load_Category" not in df.columns:
            df["Passenger_Load_Category"] = pd.cut(
                df["Occupancy_Percentage"],
                bins=[-np.inf, 50, 80, 100, np.inf],
                labels=["Low", "Moderate", "High", "Over Capacity"]
            )

    if "Fuel_Per_Km" in df.columns and "Fuel_Efficiency_Category" not in df.columns:
        median_fuel_rate = df["Fuel_Per_Km"].median()
        df["Fuel_Efficiency_Category"] = np.where(
            df["Fuel_Per_Km"] <= median_fuel_rate,
            "More Efficient",
            "Less Efficient"
        )

    # Save cleaned dataset.
    df.to_csv(CLEAN_FILE, index=False)

    # 6. DATA QUALITY REPORT
    print("\n[6/8] Generating data quality report...")
    missing_after = int(df.isna().sum().sum())
    cleaned_rows = len(df)
    cleaned_columns = len(df.columns)
    routes_count = int(df["Route_ID"].nunique())

    quality_lines = [
        "DATA QUALITY AND PREPROCESSING REPORT",
        "=====================================",
        f"Original records: {original_rows}",
        f"Original attributes: {original_columns}",
        f"Duplicate records identified: {duplicate_count}",
        f"Duplicate records removed: {duplicates_removed}",
        f"Records after duplicate removal: {cleaned_rows}",
        f"Missing values before preprocessing: {original_missing}",
        f"Numerical missing values imputed: {imputed_numeric}",
        f"Categorical missing values imputed: {imputed_categorical}",
        f"Missing values after preprocessing: {missing_after}",
        f"Numerical columns processed: {len(numeric_columns)}",
        f"Categorical columns processed: {len(categorical_columns)}",
        f"Cleaned records: {cleaned_rows}",
        f"Cleaned attributes: {cleaned_columns}",
        f"Routes identified: {routes_count}",
        "",
        "MISSING VALUES BEFORE PREPROCESSING BY COLUMN:",
        missing_by_column.to_string(),
        "",
        "MISSING VALUES AFTER PREPROCESSING BY COLUMN:",
        df.isna().sum().to_string()
    ]
    save_text(
        os.path.join(OUTPUT_DIR, "data_quality_report.txt"),
        "\n".join(quality_lines)
    )

    # 7. STATISTICAL ANALYSIS
    print("\n[7/8] Performing statistical analysis...")
    numeric = df.select_dtypes(include=np.number)
    stats_lines = [
        "STATISTICAL ANALYSIS",
        "====================",
        f"Records analysed: {len(df)}",
        f"Numerical columns: {len(numeric.columns)}",
        ""
    ]

    if not numeric.empty:
        stats_lines.extend([
            "DESCRIPTIVE STATISTICS",
            numeric.describe().to_string(),
            "",
            "CORRELATION MATRIX"
        ])
        if numeric.shape[1] >= 2:
            stats_lines.append(numeric.corr().to_string())
        else:
            stats_lines.append("At least two numerical columns are required.")

        if "Delay_Minutes" in df.columns:
            test_data = df["Delay_Minutes"].dropna()
            if len(test_data) >= 2:
                test_result = stats.ttest_1samp(test_data, popmean=15)
                stats_lines.extend([
                    "",
                    "ONE-SAMPLE T-TEST (REFERENCE VALUE: 15 MINUTES)",
                    str(test_result)
                ])
    else:
        stats_lines.append("No numerical columns were found.")

    save_text(
        os.path.join(OUTPUT_DIR, "statistical_results.txt"),
        "\n".join(stats_lines)
    )

    # ROUTE SUMMARY AND PRIORITY RANKING
    if "Route_ID" not in df.columns:
        raise ValueError("Route_ID column not found.")

    summary_aggregations = {
        "Distance_km": "mean",
        "Number_of_Students": "mean",
        "Delay_Minutes": "mean",
        "Fuel_Consumption_Litres": "mean",
        "Occupancy_Percentage": "mean",
        "Fuel_Per_Km": "mean"
    }

    available_aggregations = {
        column: operation
        for column, operation in summary_aggregations.items()
        if column in df.columns
    }

    summary = df.groupby("Route_ID").agg(
        available_aggregations
    ).reset_index()

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "route_summary.csv"),
        index=False
    )

    # Priority score based on delay, occupancy and fuel consumption.
    summary["Priority_Score"] = 0.0

    if "Delay_Minutes" in summary.columns:
        summary["Priority_Score"] += (
            summary["Delay_Minutes"].fillna(0) * 0.4
        )

    if "Occupancy_Percentage" in summary.columns:
        summary["Priority_Score"] += (
            summary["Occupancy_Percentage"].fillna(0) * 0.3
        )

    if "Fuel_Consumption_Litres" in summary.columns:
        summary["Priority_Score"] += (
            summary["Fuel_Consumption_Litres"].fillna(0) * 2
        )

    summary = summary.sort_values(
        "Priority_Score", ascending=False
    ).reset_index(drop=True)

    summary["Priority_Rank"] = np.arange(1, len(summary) + 1)

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "route_priority_ranking.csv"),
        index=False
    )

    # K-MEANS CLUSTERING
    print("Running K-Means clustering...")
    cluster_candidates = [
        "Distance_km",
        "Number_of_Students",
        "Delay_Minutes",
        "Fuel_Consumption_Litres"
    ]
    cluster_columns = [
        column for column in cluster_candidates
        if column in df.columns
    ]

    if len(cluster_columns) >= 2 and len(df) >= 3:
        cluster_data = df[cluster_columns].copy()
        cluster_data = cluster_data.replace(
            [np.inf, -np.inf], np.nan
        )
        cluster_data = cluster_data.fillna(
            cluster_data.median()
        )

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(cluster_data)

        kmeans = KMeans(
            n_clusters=3,
            random_state=42,
            n_init=10
        )
        df["Route_Cluster"] = kmeans.fit_predict(scaled_data)
    else:
        df["Route_Cluster"] = 0

    df.to_csv(CLEAN_FILE, index=False)

    # 8. GENERATE EIGHT VISUALIZATIONS
    print("\n[8/8] Generating visualizations...")
    sns.set_theme(style="whitegrid")

    # Chart 1: Average delay by route
    plt.figure(figsize=(10, 5))
    if "Delay_Minutes" in df.columns:
        delay = df.groupby("Route_ID")["Delay_Minutes"].mean()
        delay = delay.sort_values(ascending=False)
        sns.barplot(x=delay.index, y=delay.values)
        plt.ylabel("Average delay (minutes)")
    else:
        plt.text(0.5, 0.5, "Delay data unavailable", ha="center")
    plt.title("Average Delay by Route")
    plt.xticks(rotation=45)
    save_plot("01_average_delay.png")

    # Chart 2: Distance vs fuel consumption
    plt.figure(figsize=(8, 5))
    if {"Distance_km", "Fuel_Consumption_Litres"}.issubset(df.columns):
        sns.scatterplot(
            data=df,
            x="Distance_km",
            y="Fuel_Consumption_Litres"
        )
    else:
        plt.text(0.5, 0.5, "Distance/fuel data unavailable", ha="center")
    plt.title("Distance vs Fuel Consumption")
    save_plot("02_distance_fuel.png")

    # Chart 3: Correlation heatmap
    plt.figure(figsize=(10, 7))
    if numeric.shape[1] >= 2:
        sns.heatmap(
            numeric.corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )
    else:
        plt.text(0.5, 0.5, "Not enough numerical columns", ha="center")
    plt.title("Correlation Heatmap")
    save_plot("03_correlation_heatmap.png")

    # Chart 4: Passenger occupancy
    plt.figure(figsize=(8, 5))
    if "Occupancy_Percentage" in df.columns:
        sns.histplot(
            df["Occupancy_Percentage"],
            bins=20,
            kde=True
        )
        plt.xlabel("Occupancy percentage")
    else:
        plt.text(0.5, 0.5, "Occupancy data unavailable", ha="center")
    plt.title("Passenger Occupancy Analysis")
    save_plot("04_passenger_occupancy.png")

    # Chart 5: Traffic condition vs delay
    plt.figure(figsize=(8, 5))
    if {"Traffic_Condition", "Delay_Minutes"}.issubset(df.columns):
        sns.barplot(
            data=df,
            x="Traffic_Condition",
            y="Delay_Minutes",
            errorbar=None
        )
        plt.xticks(rotation=30)
    else:
        plt.text(0.5, 0.5, "Traffic/delay data unavailable", ha="center")
    plt.title("Traffic Condition vs Delay")
    save_plot("05_traffic_delay.png")

    # Chart 6: Fuel efficiency by route
    plt.figure(figsize=(10, 5))
    if {"Fuel_Per_Km", "Route_ID"}.issubset(df.columns):
        fuel = df.groupby("Route_ID")["Fuel_Per_Km"].mean()
        sns.barplot(x=fuel.index, y=fuel.values)
        plt.ylabel("Fuel consumed per kilometre")
        plt.xticks(rotation=45)
    else:
        plt.text(0.5, 0.5, "Fuel efficiency data unavailable", ha="center")
    plt.title("Fuel Efficiency by Route")
    save_plot("06_fuel_efficiency.png")

    # Chart 7: Passenger load vs fuel
    plt.figure(figsize=(8, 5))
    if {"Number_of_Students", "Fuel_Consumption_Litres"}.issubset(df.columns):
        sns.scatterplot(
            data=df,
            x="Number_of_Students",
            y="Fuel_Consumption_Litres",
            hue="Route_Cluster"
        )
    else:
        plt.text(0.5, 0.5, "Passenger/fuel data unavailable", ha="center")
    plt.title("Passenger Load vs Fuel Consumption")
    save_plot("07_passenger_fuel.png")

    # Chart 8: K-Means clusters
    plt.figure(figsize=(8, 5))
    if {"Distance_km", "Delay_Minutes"}.issubset(df.columns):
        sns.scatterplot(
            data=df,
            x="Distance_km",
            y="Delay_Minutes",
            hue="Route_Cluster",
            palette="viridis"
        )
        plt.xlabel("Distance (km)")
        plt.ylabel("Delay (minutes)")
    else:
        plt.text(0.5, 0.5, "Cluster features unavailable", ha="center")
    plt.title("K-Means Route Clusters")
    save_plot("08_route_clusters.png")

    # FINDINGS AND RECOMMENDATIONS
    findings = [
        "PROJECT FINDINGS AND RECOMMENDATIONS",
        "====================================",
        f"Records analysed: {len(df)}",
        f"Routes analysed: {routes_count}"
    ]

    if "Delay_Minutes" in df.columns:
        findings.append(
            f"Average delay: {df['Delay_Minutes'].mean():.2f} minutes"
        )
    if "Occupancy_Percentage" in df.columns:
        findings.append(
            f"Average occupancy: {df['Occupancy_Percentage'].mean():.2f}%"
        )

    findings.extend([
        "",
        "TOP PRIORITY ROUTES:",
        summary.head(10).to_string(index=False),
        "",
        "RECOMMENDATIONS:",
        "1. Review routes with high delays.",
        "2. Monitor routes with high passenger occupancy.",
        "3. Improve fuel efficiency.",
        "4. Use route clusters to support planning.",
        "5. Optimize bus schedules and stops."
    ])

    save_text(
        os.path.join(OUTPUT_DIR, "findings_and_recommendations.txt"),
        "\n".join(findings)
    )

    # Generate a separate automatic report so a manually written
    # report.md is not overwritten.
    auto_report = [
        "# Student Bus Route Redesign",
        "",
        "## Dataset",
        f"- Records analysed: {len(df)}",
        f"- Routes: {routes_count}",
        f"- Attributes: {len(df.columns)}",
        "",
        "## Preprocessing",
        "- Duplicate removal",
        "- Median imputation",
        "- Mode imputation",
        "- Date conversion",
        "- Feature engineering",
        "",
        "## Analysis",
        "- Statistical analysis",
        "- Route priority ranking",
        "- K-Means clustering",
        "- Eight visualizations",
        "",
        "## Conclusion",
        "The analysis identifies routes requiring improvements "
        "in scheduling, capacity and fuel efficiency."
    ]
    save_text(
        os.path.join(OUTPUT_DIR, "auto_report.md"),
        "\n".join(auto_report)
    )

    # FINAL SUMMARY
    print("\n========================================")
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("========================================")
    print(f"Original records: {original_rows}")
    print(f"Cleaned records: {len(df)}")
    print(f"Dataset columns: {len(df.columns)}")
    print(f"Routes analysed: {routes_count}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"Missing values before: {original_missing}")
    print(f"Missing values after: {missing_after}")
    print("Cleaned dataset:", CLEAN_FILE)
    print("Data quality report: outputs/data_quality_report.txt")
    print("Statistical results: outputs/statistical_results.txt")
    print("Route summary: outputs/route_summary.csv")
    print("Priority ranking: outputs/route_priority_ranking.csv")
    print("Recommendations: outputs/findings_and_recommendations.txt")
    print("Visualizations: outputs/visualizations/")
    print("========================================")


if __name__ == "__main__":
    main()
