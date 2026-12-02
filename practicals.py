"""
Fundamentals of Data Science: 20 practicals

Run all practicals:
    python practicals.py

Run one practical or a range:
    python practicals.py 1
    python practicals.py 1-5

Install the required libraries:
    pip install numpy pandas matplotlib seaborn scipy scikit-learn
"""

import sys


# PRACTICAL 01 | Load data and perform feature engineering
def practical_01():
    import pandas as pd

    data = pd.DataFrame({
        "Name": ["Asha", "Ravi", "Mina", "Omar"],
        "Height": [160, 175, 155, 180],
        "Weight": [55, 70, 48, 80],
        "Study_Hours": [3, 2, 5, 4],
        "Marks": [78, 72, 91, 85],
    })

    data["BMI"] = data["Weight"] / (data["Height"] / 100) ** 2
    data["Marks_Per_Hour"] = data["Marks"] / data["Study_Hours"]
    print(data.round(2))


# PRACTICAL 02 | Mean, median, range, and multidimensional arrays
def practical_02():
    import numpy as np

    numbers = np.array([10, 20, 30, 40, 50])
    print("Mean:", np.mean(numbers))
    print("Median:", np.median(numbers))
    print("Range:", np.ptp(numbers))

    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    cube = np.arange(24).reshape(2, 3, 4)
    print("2D array:\n", matrix)
    print("3D array:\n", cube)
    print("3D array shape:", cube.shape)


# PRACTICAL 03 | Remove duplicates, handle missing values, and transform data
def practical_03():
    import numpy as np
    import pandas as pd

    data = pd.DataFrame({
        "Name": ["Asha", "Ravi", "Asha", "Mina"],
        "Age": [19, 20, 19, np.nan],
        "Marks": [78, 72, 78, 91],
    })

    print("Original data:\n", data)
    data = data.drop_duplicates()
    data["Age"] = data["Age"].fillna(data["Age"].median())
    data["Marks_Percentage"] = data["Marks"] / 100
    print("\nCleaned data:\n", data)


# PRACTICAL 04 | Correct inaccurate data and detect outliers
def practical_04():
    import numpy as np
    import pandas as pd

    data = pd.DataFrame({
        "Name": ["A", "B", "C", "D", "E", "F"],
        "Age": [20, 22, 25, 28, 30, 200],
        "Income": [20000, 22000, 25000, 28000, 30000, 90000],
        "Remarks": ["OK"] * 6,
    })

    data.loc[data["Age"] > 100, "Age"] = np.nan
    data = data.drop(columns=["Remarks"])

    values = data["Income"]
    z_score = (values - values.mean()) / values.std()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    z_outliers = data[z_score.abs() > 2]
    iqr_outliers = data[
        (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    ]

    print("Corrected data:\n", data)
    print("\nZ-score outliers:\n", z_outliers)
    print("\nIQR outliers:\n", iqr_outliers)


# PRACTICAL 05 | Fill missing values using different methods
def practical_05():
    import numpy as np
    import pandas as pd

    data = pd.Series([12, np.nan, 18, np.nan, 24, 18], name="Value")
    filled = pd.DataFrame({
        "Original": data,
        "Specific_Value": data.fillna(0),
        "Mean": data.fillna(data.mean()),
        "Median": data.fillna(data.median()),
        "Mode": data.fillna(data.mode().iloc[0]),
        "Forward_Fill": data.ffill(),
        "Backward_Fill": data.bfill(),
    })
    print(filled)


# PRACTICAL 06 | Merge, group, and concatenate data
def practical_06():
    import pandas as pd

    customers = pd.DataFrame({
        "Customer_ID": [1, 2, 3],
        "Customer": ["Asha", "Ravi", "Mina"],
    })
    orders = pd.DataFrame({
        "Customer_ID": [1, 1, 2, 3],
        "Product": ["Book", "Pen", "Book", "Bag"],
        "Amount": [20, 5, 20, 35],
    })

    merged = pd.merge(orders, customers, on="Customer_ID")
    print("Merged data:\n", merged)
    print("\nRevenue by customer:\n",
          merged.groupby("Customer")["Amount"].sum())

    north = pd.DataFrame({"Region": ["North"], "Sales": [120]})
    south = pd.DataFrame({"Region": ["South"], "Sales": [95]})
    combined = pd.concat([north, south], ignore_index=True)
    print("\nConcatenated data:\n", combined)


# PRACTICAL 07 | Descriptive statistics and a confidence interval
def practical_07():
    import numpy as np
    import pandas as pd
    from scipy import stats

    population = np.array([
        48, 52, 50, 47, 55, 53, 49, 51, 54, 46,
        52, 50, 48, 56, 49, 53, 51, 47, 54, 50,
    ])
    sample = np.random.default_rng(7).choice(population, size=10, replace=False)
    estimate = sample.mean()
    confidence_interval = stats.t.interval(
        confidence=0.95,
        df=len(sample) - 1,
        loc=estimate,
        scale=stats.sem(sample),
    )

    print("Sample statistics:\n", pd.Series(sample).describe())
    print("Estimate of the population mean:", round(estimate, 2))
    print("95% confidence interval:",
          tuple(round(value, 2) for value in confidence_interval))


# PRACTICAL 08 | Central tendency, variance, and distributions
def practical_08():
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats

    values = np.array([4, 5, 5, 6, 6, 6, 7, 8, 8, 9])
    print("Mean:", values.mean())
    print("Median:", np.median(values))
    print("Mode:", stats.mode(values, keepdims=False).mode)
    print("Sample variance:", values.var(ddof=1))
    print("Standard deviation:", values.std(ddof=1))

    x = np.linspace(-4, 4, 300)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(x, stats.norm.pdf(x))
    axes[0].set(title="Normal distribution", xlabel="Value", ylabel="Density")
    outcomes = np.arange(11)
    probabilities = stats.binom.pmf(outcomes, n=10, p=0.5)
    axes[1].bar(outcomes, probabilities)
    axes[1].set(title="Binomial distribution", xlabel="Successes", ylabel="Probability")
    fig.tight_layout()
    plt.show()


# PRACTICAL 09 | Correlation and linear regression
def practical_09():
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats
    from sklearn.linear_model import LinearRegression

    hours = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    marks = np.array([48, 52, 61, 65, 70, 76, 80, 88])
    model = LinearRegression()
    model.fit(hours.reshape(-1, 1), marks)
    predicted_marks = model.predict(hours.reshape(-1, 1))
    correlation, p_value = stats.pearsonr(hours, marks)

    print("Correlation:", round(correlation, 3))
    print("Correlation p-value:", round(p_value, 5))
    print(f"Regression line: marks = {model.coef_[0]:.2f} * hours "
          f"+ {model.intercept_:.2f}")

    plt.scatter(hours, marks, label="Observed marks")
    plt.plot(hours, predicted_marks, color="red", label="Regression line")
    plt.xlabel("Study hours")
    plt.ylabel("Marks")
    plt.legend()
    plt.tight_layout()
    plt.show()


# PRACTICAL 10 | Chart styling and box plots
def practical_10():
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    rng = np.random.default_rng(10)
    group_a = rng.normal(60, 8, 50)
    group_b = rng.normal(68, 10, 50)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(
        np.arange(1, 13),
        rng.integers(30, 90, 12),
        marker="o",
        color="royalblue",
    )
    axes[0].set(title="Monthly values", xlabel="Month", ylabel="Value")
    sns.boxplot(data=[group_a, group_b], ax=axes[1])
    axes[1].set_title("Box plot")
    axes[1].set_xticks([0, 1], ["Group A", "Group B"])

    plt.tight_layout()
    plt.show()


# PRACTICAL 11 | Heat map and scatter plot
def practical_11():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    rng = np.random.default_rng(11)
    data = pd.DataFrame({
        "Study_Hours": np.arange(1, 21),
        "Sleep_Hours": rng.normal(7, 0.8, 20),
    })
    data["Marks"] = (
        45 + data["Study_Hours"] * 5 + data["Sleep_Hours"] * 1.5
        + rng.normal(0, 5, 20)
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", center=0, ax=axes[0])
    sns.scatterplot(
        data=data,
        x="Study_Hours",
        y="Marks",
        hue="Sleep_Hours",
        palette="viridis",
        ax=axes[1],
    )
    plt.tight_layout()
    plt.show()


# PRACTICAL 12 | Bubble chart, 3D chart, and time series
def practical_12():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(12)
    months = np.arange(1, 13)
    sales = rng.integers(20, 100, 12)
    profit = rng.integers(10, 80, 12)
    sizes = rng.integers(40, 500, 12)
    dates = pd.date_range("2025-01-01", periods=12, freq="MS")

    fig = plt.figure(figsize=(12, 4))
    bubble = fig.add_subplot(131)
    bubble.scatter(months, sales, s=sizes, alpha=0.6)
    bubble.set(title="Bubble chart", xlabel="Month", ylabel="Sales")

    chart_3d = fig.add_subplot(132, projection="3d")
    chart_3d.scatter(months, sales, profit)
    chart_3d.set(title="3D chart", xlabel="Month", ylabel="Sales", zlabel="Profit")

    time_series = fig.add_subplot(133)
    time_series.plot(dates, sales, marker="o")
    time_series.set(title="Monthly sales", xlabel="Date", ylabel="Sales")
    time_series.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.show()


# PRACTICAL 13 | Analyze student marks and their distribution
def practical_13():
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from scipy import stats

    marks = pd.Series([
        42, 48, 51, 55, 58, 60, 60, 64, 65,
        66, 68, 70, 72, 74, 76, 79, 83, 91,
    ])

    print("Mean:", round(marks.mean(), 2))
    print("Median:", round(marks.median(), 2))
    print("Mode:", marks.mode().tolist())
    print("Variance:", round(marks.var(), 2))
    print("Standard deviation:", round(marks.std(), 2))

    skewness = stats.skew(marks, bias=False)
    _, p_value = stats.shapiro(marks)
    print("Skewness:", round(skewness, 2))
    print("Shapiro-Wilk p-value:", round(p_value, 3))
    print("A p-value above 0.05 does not prove that the marks are normally distributed.")

    sns.histplot(marks, bins=7, kde=True)
    plt.xlabel("Marks")
    plt.tight_layout()
    plt.show()


# PRACTICAL 14 | Linear regression for height and weight
def practical_14():
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.linear_model import LinearRegression

    height = np.array([150, 155, 160, 165, 170, 175, 180, 185]).reshape(-1, 1)
    weight = np.array([48, 52, 54, 60, 63, 69, 73, 78])
    model = LinearRegression()
    model.fit(height, weight)
    predicted_weight = model.predict(height)

    print(f"Weight = {model.coef_[0]:.2f} * Height + {model.intercept_:.2f}")
    print("R-squared:", round(model.score(height, weight), 3))
    plt.scatter(height, weight, label="Observed data")
    plt.plot(height, predicted_weight, color="red", label="Regression line")
    plt.xlabel("Height (cm)")
    plt.ylabel("Weight (kg)")
    plt.legend()
    plt.tight_layout()
    plt.show()


# PRACTICAL 15 | Visualize monthly sales, categories, and regions
def practical_15():
    import matplotlib.pyplot as plt
    import pandas as pd

    months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    monthly_sales = [120, 135, 128, 150, 170, 165, 180, 190, 175, 205, 220, 240]
    categories = pd.Series({"Books": 460, "Stationery": 340, "Electronics": 620})
    regions = pd.Series({"North": 420, "South": 350, "East": 290, "West": 360})

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(months, monthly_sales, marker="o")
    axes[0].set(title="Monthly sales", xlabel="Month", ylabel="Sales")
    axes[1].bar(categories.index, categories.values)
    axes[1].set(title="Sales by category", ylabel="Sales")
    axes[2].pie(regions.values, labels=regions.index, autopct="%1.1f%%")
    axes[2].set_title("Sales by region")

    plt.tight_layout()
    plt.show()


# PRACTICAL 16 | Encode categories and scale numerical features
def practical_16():
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

    data = pd.DataFrame({
        "City": ["Delhi", "Pune", "Delhi", "Jaipur"],
        "Level": ["Basic", "Pro", "Pro", "Basic"],
        "Age": [20, 25, 22, 30],
        "Spend": [120, 300, 180, 240],
    })

    label_encoder = LabelEncoder()
    data["Level_Label"] = label_encoder.fit_transform(data["Level"])

    one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    city_values = one_hot_encoder.fit_transform(data[["City"]])
    city_names = one_hot_encoder.get_feature_names_out(["City"])
    city_data = pd.DataFrame(city_values, columns=city_names)

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(data[["Age", "Spend"]])
    scaled_data = pd.DataFrame(scaled_values, columns=["Age_Scaled", "Spend_Scaled"])

    result = pd.concat([
        city_data,
        scaled_data,
        data[["Level_Label"]].reset_index(drop=True),
    ], axis=1)
    print(result.round(2))


# PRACTICAL 17 | Convert dates and visualize temperature trends
def practical_17():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(17)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")
    day = np.arange(len(dates))
    temperature = (
        18 + 10 * np.sin(2 * np.pi * (day - 80) / 365)
        + rng.normal(0, 2, len(dates))
    )
    data = pd.DataFrame({"Date": dates, "Temperature": temperature})
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.set_index("Date")

    monthly_average = data["Temperature"].resample("MS").mean()
    print("Average temperature by month:\n", monthly_average.round(1))

    data["Temperature"].plot(alpha=0.35, label="Daily")
    monthly_average.plot(color="red", label="Monthly average")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.tight_layout()
    plt.show()


# PRACTICAL 18 | Compare Min-Max scaling and standardization
def practical_18():
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    data = pd.DataFrame({
        "Height": [150, 160, 170, 180, 190],
        "Weight": [48, 58, 68, 78, 88],
        "Monthly_Spend": [100, 350, 600, 850, 1100],
    })

    min_max_values = MinMaxScaler().fit_transform(data)
    standard_values = StandardScaler().fit_transform(data)
    min_max = pd.DataFrame(min_max_values, columns=data.columns)
    standardized = pd.DataFrame(standard_values, columns=data.columns)

    print("Original data:\n", data)
    print("\nMin-Max scaled data:\n", min_max.round(2))
    print("\nStandardized data:\n", standardized.round(2))


# PRACTICAL 19 | Find expense outliers with IQR and a box plot
def practical_19():
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    expenses = pd.Series([
        180, 195, 205, 210, 215, 220,
        225, 230, 240, 250, 265, 700,
    ])
    q1 = expenses.quantile(0.25)
    q3 = expenses.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = expenses[
        (expenses < lower_bound) | (expenses > upper_bound)
    ]

    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Outliers:", outliers.tolist())

    sns.boxplot(x=expenses)
    plt.xlabel("Monthly expenses")
    plt.tight_layout()
    plt.show()


# PRACTICAL 20 | Summarize customer revenue and best-selling products
def practical_20():
    import pandas as pd

    orders = pd.DataFrame({
        "Customer": ["Asha", "Ravi", "Asha", "Mina", "Ravi", "Asha", "Mina"],
        "Product": ["Book", "Pen", "Pen", "Bag", "Book", "Bag", "Pen"],
        "Quantity": [2, 5, 3, 1, 1, 2, 4],
        "Price": [20, 3, 3, 35, 20, 35, 3],
    })
    orders["Revenue"] = orders["Quantity"] * orders["Price"]

    revenue_by_customer = orders.groupby("Customer")["Revenue"].sum()
    quantity_by_product = orders.groupby("Product")["Quantity"].sum()
    best_sellers = quantity_by_product.sort_values(ascending=False).head(3)

    print("Revenue by customer:\n", revenue_by_customer)
    print("\nQuantity sold by product:\n", quantity_by_product)
    print("\nTop three best-selling products:\n", best_sellers)


PRACTICALS = {
    1: practical_01,
    2: practical_02,
    3: practical_03,
    4: practical_04,
    5: practical_05,
    6: practical_06,
    7: practical_07,
    8: practical_08,
    9: practical_09,
    10: practical_10,
    11: practical_11,
    12: practical_12,
    13: practical_13,
    14: practical_14,
    15: practical_15,
    16: practical_16,
    17: practical_17,
    18: practical_18,
    19: practical_19,
    20: practical_20,
}


def main():
    if len(sys.argv) == 1:
        selected = range(1, 21)
    else:
        argument = sys.argv[1]
        try:
            if "-" in argument:
                first, last = map(int, argument.split("-", maxsplit=1))
                if first > last:
                    raise ValueError
                selected = range(first, last + 1)
            else:
                selected = [int(argument)]
        except ValueError:
            print("Choose a practical number from 1 to 20 or a range such as 1-5.")
            raise SystemExit(2)

        if any(number not in PRACTICALS for number in selected):
            print("Practical numbers must be between 1 and 20.")
            raise SystemExit(2)

    for number in selected:
        print(f"\nPractical {number}")
        PRACTICALS[number]()


if __name__ == "__main__":
    main()
