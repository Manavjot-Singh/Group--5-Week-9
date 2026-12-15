# /// script
# dependencies = [
#     "altair==6.4.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "scikit-learn==1.10.0",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from types import SimpleNamespace

    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    from statsmodels.genmod import families
    from statsmodels.genmod.families import Gamma, links
    from statsmodels.genmod.generalized_linear_model import GLM
    from statsmodels.tools.tools import add_constant
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from sklearn.metrics import mean_absolute_error

    sm = SimpleNamespace(
        GLM=GLM,
        add_constant=add_constant,
        families=families,
    )
    return (
        Gamma,
        add_constant,
        alt,
        mean_absolute_error,
        mo,
        np,
        pd,
        sm,
        variance_inflation_factor,
    )


@app.cell
def _(pd):
    housing_url = "https://raw.githubusercontent.com/manavjot-singh/Group--5-Week-9/main/docs/public/housing.csv"
    names_url = "https://raw.githubusercontent.com/manavjot-singh/Group--5-Week-9/main/docs/public/column_names.csv"

    house_raw = pd.read_csv(housing_url)

    # readable column names: original -> new
    column_names = pd.read_csv(names_url)
    house_raw = house_raw.rename(columns=dict(zip(column_names["original"], column_names["new"])))
    return (house_raw,)


@app.cell
def _(house_raw):
    # check columns with missing values
    missing = house_raw.isnull().sum()

    missing = missing[missing > 0].sort_values(ascending=False)

    # missing
    return


@app.cell
def _(house_raw):
    # check percentage of missing values
    missing_percentage = (house_raw.isnull().sum() / len(house_raw)) * 100

    missing_percentage = missing_percentage[missing_percentage > 0].sort_values(ascending=False)

    # missing_percentage
    return


@app.cell
def _(house_raw):
    # identify categorical columns
    categorical_columns = house_raw.select_dtypes(include="str").columns

    # number of unique categories in each column
    # house_raw[categorical_columns].nunique().sort_values(ascending=False)
    return


@app.cell
def _(house_raw):
    # columns where NaN means the house does not have that feature
    none_columns = ["pool_quality",
        "misc_feature",
        "alley",
        "fence",
        "masonry_type",
        "fireplace_quality",
        "garage_type",
        "garage_finish",
        "garage_quality",
        "garage_condition",
        "basement_quality",
        "basement_condition",
        "basement_exposure",
        "basement_finish_type_1",
        "basement_finish_type_2"]

    # replace NaN with "None"
    house_raw[none_columns] = house_raw[none_columns].fillna("None")

    # impute genuinely missing numerical values
    house_raw["lot_frontage"] = house_raw["lot_frontage"].fillna(
        house_raw["lot_frontage"].median())

    house_raw["masonry_area"] = house_raw["masonry_area"].fillna(
        house_raw["masonry_area"].median())

    # impute the one missing electrical category with the mode
    house_raw["electrical"] = house_raw["electrical"].fillna(
        house_raw["electrical"].mode()[0])
    return


@app.cell
def _():
    # house_raw.isnull().sum()[house_raw.isnull().sum() > 0]
    return


@app.cell
def _():
    # inspect category proportions for selected columns

    check_columns = [
        "neighborhood",
        "zoning",
        "street",
        "alley",
        "lot_shape",
        "land_contour",
        "lot_config",
        "land_slope",
        "building_type",
        "house_style",
        "exterior_quality",
        "heating_quality",
        "kitchen_quality",
        "garage_type",
        "garage_finish",
        "paved_drive",
        "sale_type",
        "sale_condition",
        "pool_quality",
        "fence",
        "misc_feature"
    ]

    # for col in check_columns:
    #     print(f"\n--- {col} ---")
    #     print(house_raw[col].value_counts(normalize=True).round(3))
    return


@app.cell
def _():
    # compare median sale price across categories

    candidate_columns = ["neighborhood",
        "zoning",
        "building_type",
        "house_style",
        "exterior_quality",
        "heating_quality",
        "kitchen_quality",
        "garage_type",
        "sale_condition",
        "sale_type"]

    # for col1 in candidate_columns:
    #     print(f"\n--- {col1} ---")
    #     print(house_raw.groupby(col1, observed=True)["sale_price"]
    #         .agg(["count", "median"])
    #         .sort_values("median", ascending=False)
    #         .round(0))
    return


@app.cell
def _(house_raw):
    # ordinal encoding
    # ordered quality categories
    quality_mapping = {"None": 0,
        "Po": 1,
        "Fa": 2,
        "TA": 3,
        "Gd": 4,
        "Ex": 5}

    ordinal_columns = ["exterior_quality",
        "heating_quality",
        "kitchen_quality",
        "basement_quality",
        "basement_condition",
        "garage_quality",
        "garage_condition",
        "fireplace_quality"]

    df_model = house_raw.copy()

    for col2 in ordinal_columns:
        df_model[col2] = df_model[col2].map(quality_mapping)

    # lot shape has its own meaningful order
    lot_shape_mapping = {"IR3": 1,
        "IR2": 2,
        "IR1": 3,
        "Reg": 4}

    df_model["lot_shape"] = df_model["lot_shape"].map(lot_shape_mapping)
    return (df_model,)


@app.cell
def _(df_model, pd):
    # dummy encoding

    dummy_columns = ["neighborhood",
        "zoning",
        "building_type",
        "house_style",
        "garage_type",
        "sale_condition",
        "sale_type"]

    df_model1 = pd.get_dummies(
        df_model,
        columns=dummy_columns,
        drop_first=True,
        dtype=int)
    return (df_model1,)


@app.cell
def _():
    # for col3 in ordinal_columns:
    #     print(col3, df_model1[col3].isna().sum())
    return


@app.cell
def _(df_model1, pd):
    df_model2 = pd.get_dummies(
        df_model1,
        columns=["dwelling_class"],
        drop_first=True,
        dtype=int
    )
    return (df_model2,)


@app.cell
def _(df_model2, pd):
    # encode three additional categorical variables

    df_model3 = pd.get_dummies(
        df_model2,
        columns=["land_contour", "lot_config", "functional"],
        drop_first=True,
        dtype=int)
    return (df_model3,)


@app.cell
def _():
    # numerical predictor list

    numeric_predictors = [
        "lot_frontage",
        "lot_area",
        "lot_shape",
        "overall_quality",
        "overall_condition",
        "year_built",
        "year_remodeled",
        "masonry_area",
        "exterior_quality",
        "basement_quality",
        "basement_condition",
        "basement_area",
        "heating_quality",
        "living_area",
        "basement_full_baths",
        "basement_half_baths",
        "full_baths",
        "half_baths",
        "bedrooms",
        "kitchens",
        "kitchen_quality",
        "rooms",
        "fireplaces",
        "fireplace_quality",
        "garage_cars",
        "garage_area",
        "garage_quality",
        "garage_condition",
        "wood_deck_area",
        "open_porch_area",
        "enclosed_porch_area",
        "three_season_porch_area",
        "screen_porch_area",
        "month_sold",
        "year_sold"]
    return (numeric_predictors,)


@app.cell
def _(df_model3):
    dummy_predictors = [
        col for col in df_model3.columns
        if col.startswith((
            "neighborhood_",
            "zoning_",
            "building_type_",
            "house_style_",
            "garage_type_",
            "sale_condition_",
            "sale_type_",
            "dwelling_class_",
            "land_contour_",
            "lot_config_",
            "functional_"
        ))
    ]
    return (dummy_predictors,)


@app.cell
def _(df_model3, dummy_predictors, numeric_predictors):
    predictors = numeric_predictors + dummy_predictors

    X = df_model3[predictors]
    y = df_model3["sale_price"]

    # print("Number of predictors:", len(predictors))
    # print("X shape:", X.shape)
    # print("y shape:", y.shape)
    return (X,)


@app.cell
def _():
    # print("Missing values in X:", X.isna().sum().sum())
    # print("Infinite values in X:", np.isinf(X).sum().sum())
    # print("Positive target values:", (y > 0).all())
    return


@app.cell
def _(X, np, numeric_predictors):
    # correlation matrix

    correlation_matrix = X[numeric_predictors].corr()

    # get pairs with absolute correlation above 0.8
    high_corr = (
        correlation_matrix
        .where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
        .stack()
        .reset_index()
    )

    high_corr.columns = ["Variable 1", "Variable 2", "Correlation"]

    high_corr = high_corr[
        high_corr["Correlation"].abs() > 0.8
    ]

    high_corr = high_corr.sort_values(
        "Correlation",
        key=abs,
        ascending=False
    )

    # print(high_corr)
    return


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Correlation Analysis**

    # To identify potential multicollinearity among the numerical predictors, we calculated the Pearson correlation matrix. We focused on pairs of variables with an absolute correlation greater than 0.8, as these may contain overlapping information.

    # The analysis identified four highly correlated pairs.

    # **Interpretation and Variable Selection**

    # - Garage quality and garage condition: These variables are strongly correlated. We retained `garage_quality` because it provides a more direct indication of the garage's quality.
    # - Garage cars and garage area: The number of cars a garage accommodates is closely related to its size. We retained `garage_area` as a continuous measure of garage size.
    # - Fireplaces and fireplace quality: These variables show a strong positive relationship. We retained `fireplace_quality` to capture the quality of the fireplace feature.
    # - Living area and rooms: Larger living areas generally correspond to a greater number of rooms. We retained `living_area` as a direct measure of house size.

    # Based on these observations, we provisionally excluded `garage_condition`, `garage_cars`, `fireplaces`, and `rooms` from the initial predictor set to reduce redundancy.

    # Note: Correlation alone does not establish that a variable is unnecessary. These decisions will be further evaluated using Variance Inflation Factor (VIF) and the subsequent Gamma GLM results.
    # """)
    return


@app.cell
def _():
    return


@app.cell
def _(df_model3, dummy_predictors, numeric_predictors):
    numeric_predictors1 = numeric_predictors.copy()

    excluded_variables = [
        "garage_condition",
        "garage_cars",
        "fireplaces",
        "rooms"
    ]

    numeric_predictors1 = [
        col for col in numeric_predictors1
        if col not in excluded_variables
    ]

    predictors1 = numeric_predictors1 + dummy_predictors

    X1 = df_model3[predictors1]
    y1 = df_model3["sale_price"]

    # print("Number of predictors:", len(predictors1))
    return X1, numeric_predictors1


@app.cell
def _(X1, add_constant, pd, variance_inflation_factor):
    # calculate VIF
    ###
    X_vif = add_constant(X1.astype(float))

    vif_data = pd.DataFrame({
        "Variable": X_vif.columns,
        "VIF": [
            variance_inflation_factor(X_vif.values, i)
            for i in range(X_vif.shape[1])
        ]
    })

    vif_data = vif_data[vif_data["Variable"] != "const"]

    vif_data = vif_data.sort_values(
        "VIF",
        ascending=False
    )

    # print(vif_data.to_string(index=False))
    return


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Variance Inflation Factor (VIF) Analysis**

    # # After examining pairwise correlations, we calculated the Variance Inflation Factor (VIF) to identify multicollinearity among the predictors. Unlike pairwise correlation, VIF considers how strongly each predictor can be explained by all the other predictors in the model.

    # We used the following general guidelines:

    # | VIF | Interpretation |
    # |---|---|
    # | Around 1 | Little to no multicollinearity |
    # | 1–5 | Generally acceptable |
    # | 5–10 | Potential multicollinearity concern |
    # | Above 10 | High multicollinearity concern |

    # **Initial Findings**

    # The initial VIF analysis revealed extremely high values for some predictors:

    # - `dwelling_class_90` and `building_type_Duplex` had VIF values of approximately \(10^{15}\), indicating near-perfect linear dependence.
    # - Several `garage_type` dummy variables had high VIF values, suggesting overlap with other housing characteristics.
    # - `sale_type_New` and `sale_condition_Partial` also showed high VIF values, reflecting a strong relationship between new construction and partial sales.
    # - Some `zoning` and `house_style` dummy variables showed substantial multicollinearity.
    # - `year_built` also had a VIF above 10, suggesting overlap with other house characteristics.

    # **Variable Selection Decision**

    # The variables `dwelling_class` and `building_type` both describe aspects of the dwelling type. Including both representations introduced severe multicollinearity.

    # Therefore, we decided to exclude the `dwelling_class` dummy variables while retaining `building_type`, which provides more directly interpretable building categories.

    # We retained the other predictors provisionally, rather than automatically removing every variable with a high VIF. Their contribution and potential redundancy will be evaluated further during model fitting and reduction.

    # **Next step:** Recalculate VIF after removing `dwelling_class` to assess whether the multicollinearity has been reduced.
    # """)
    return


@app.cell
def _(df_model3, dummy_predictors, numeric_predictors1):
    dummy_predictors2 = [
        col for col in dummy_predictors
        if not col.startswith("dwelling_class_")
    ]

    predictors2 = numeric_predictors1 + dummy_predictors2

    X2 = df_model3[predictors2]
    y2 = df_model3["sale_price"]
    return X2, y2


@app.cell
def _(X2, add_constant, pd, variance_inflation_factor):
    # recalculate VIF

    X_vif2 = add_constant(X2.astype(float))

    vif_data2 = pd.DataFrame({
        "Variable": X_vif2.columns,
        "VIF": [
            variance_inflation_factor(X_vif2.values, i)
            for i in range(X_vif2.shape[1])
        ]
    })

    vif_data2 = vif_data2[
        vif_data2["Variable"] != "const"
    ]

    vif_data2 = vif_data2.sort_values(
        "VIF",
        ascending=False
    )

    # print(vif_data2.head(25).to_string(index=False))
    return


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Updated VIF Findings**

    # After excluding the `dwelling_class` dummy variables, we recalculated the VIF values. The extremely high values observed in the initial analysis disappeared, indicating that the overlap between `dwelling_class` and `building_type` was responsible for the most severe multicollinearity.

    # However, some predictors still showed VIF values above 10. These mainly belonged to the garage type, sale information, zoning and neighborhood categories.

    # We decided not to remove all these predictors immediately. Although they show relationships with other variables, they represent different housing and location characteristics that may be relevant to sale price.

    # Therefore, we retained them provisionally and will evaluate their contribution during model fitting and backward elimination.
    # """)
    return


@app.cell
def _(Gamma, X2, mean_absolute_error, sm, y2):
    # fit initial gamma GLM ##

    gamma_family2 = Gamma(
        link=sm.families.links.Log()
    )

    initial_model2 = sm.GLM(
        y2,
        sm.add_constant(X2.astype(float)),
        family=gamma_family2
    ).fit()

    predictions2 = initial_model2.predict(
        sm.add_constant(X2.astype(float))
    )

    mae2 = mean_absolute_error(y2, predictions2)

    # print("Initial AIC:", initial_model2.aic)
    # print("Initial MAE:", mae2)
    # print(initial_model2.summary())
    return (gamma_family2,)


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Initial Gamma GLM and Backward Elimination**

    # After completing the initial predictor selection and multicollinearity checks, we fitted a Generalized Linear Model (GLM) using a Gamma distribution with a log link to predict `sale_price`.

    # The initial model included 102 predictors and was evaluated using:

    # - **AIC:** 33,207.90
    # - **Mean Absolute Error (MAE):** 14,884.18

    # We then applied **backward elimination** to simplify the model. In each iteration, the predictor with the highest p-value was removed, and the model was fitted again.

    # After each removal, we recorded the AIC and MAE to monitor changes in model performance. We used a p-value of 0.05 as the initial significance threshold.

    # The aim was to obtain a more parsimonious model while maintaining good predictive performance. The final stopping point would be determined by considering both statistical significance and changes in AIC and MAE.
    # """)
    return


@app.cell
def _(X2, gamma_family2, mean_absolute_error, pd, sm, y2):
    ###

    # Start with the current predictors
    X_step = X2.copy()

    # Store model performance at each step
    reduction_results = []

    # Fit the initial model
    model_step = sm.GLM(
        y2,
        sm.add_constant(X_step),
        family=gamma_family2
    ).fit()

    predictions_step = model_step.predict(sm.add_constant(X_step))

    reduction_results.append({
        "Removed variable": "None (initial model)",
        "Number of predictors": X_step.shape[1],
        "AIC": model_step.aic,
        "MAE": mean_absolute_error(y2, predictions_step)
    })

    # Backward elimination
    while True:

        p_values_step = model_step.pvalues.drop("const")

        highest_p = p_values_step.max()

        # Stop when all remaining predictors are significant
        if highest_p <= 0.05:
            break

        variable_to_remove = p_values_step.idxmax()

        # Remove the predictor with the highest p-value
        X_step = X_step.drop(columns=[variable_to_remove])

        # Refit the model
        model_step = sm.GLM(
            y2,
            sm.add_constant(X_step),
            family=gamma_family2
        ).fit()

        predictions_step = model_step.predict(
            sm.add_constant(X_step)
        )

        reduction_results.append({
            "Removed variable": variable_to_remove,
            "Number of predictors": X_step.shape[1],
            "AIC": model_step.aic,
            "MAE": mean_absolute_error(y2, predictions_step)
        })

    # Display the reduction table
    reduction_table = pd.DataFrame(reduction_results)

    # reduction_table
    return (reduction_table,)


@app.cell
def _(reduction_table):
    # Model with the lowest AIC
    best_aic_row = reduction_table.loc[
        reduction_table["AIC"].idxmin()
    ]

    # Model with the lowest MAE
    best_mae_row = reduction_table.loc[
        reduction_table["MAE"].idxmin()
    ]

    # print("Best model according to AIC:")
    # print(best_aic_row)

    # print("\nBest model according to MAE:")
    # print(best_mae_row)
    return


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Comparison of Candidate Models**

    # After backward elimination, we compared the models with the lowest AIC and lowest MAE to identify a suitable balance between model complexity and predictive performance.

    # **Observations**

    # - The 85-predictor model achieved the lowest MAE, indicating slightly better prediction accuracy on the training dataset.
    # - The 53-predictor model achieved the lowest AIC, suggesting a better balance between model fit and model complexity.
    # - Although the 53-predictor model has a slightly higher MAE, it uses 32 fewer predictors.

    # **Preliminary Model Selection**

    # The 53-predictor model was identified as a promising candidate because it achieved the lowest AIC while substantially reducing the number of predictors.

    # However, the final model selection will also consider residual diagnostics and the model's ability to explain variations in sale prices across different house characteristics.
    # """)
    return


@app.cell
def _(X2, gamma_family2, reduction_table, sm, y2):
    ###
    # Variables removed before reaching the 53-predictor model
    removed_53 = reduction_table.iloc[1:50]["Removed variable"].tolist()

    # Reconstruct the 53-predictor model
    X_53 = X2.drop(columns=removed_53)

    model_53 = sm.GLM(
        y2,
        sm.add_constant(X_53),
        family=gamma_family2
    ).fit()

    # Variables removed before reaching the 85-predictor model
    removed_85 = reduction_table.iloc[1:18]["Removed variable"].tolist()

    # Reconstruct the 85-predictor model
    X_85 = X2.drop(columns=removed_85)

    model_85 = sm.GLM(
        y2,
        sm.add_constant(X_85),
        family=gamma_family2
    ).fit()

    # print("53-predictor model:", X_53.shape)
    # print("85-predictor model:", X_85.shape)
    return X_53, model_53, model_85


@app.cell
def _():
    # print("53-predictor model")
    # print(model_53.summary())

    # print("85-predictor model")
    # print(model_85.summary())
    return


@app.cell
def _(model_53, np, pd):
    percentage_effects = pd.DataFrame({
        "Coefficient": model_53.params,
        "Percentage effect (%)": (
            np.exp(model_53.params) - 1
        ) * 100,
        "P-value": model_53.pvalues
    })

    percentage_effects = percentage_effects.drop(
        index="const"
    )

    percentage_effects = percentage_effects.sort_values(
        "P-value"
    )

    # percentage_effects
    return


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Interpretation of Model Coefficients**

    # Since the selected model uses a Gamma distribution with a log link, the coefficients were transformed into percentage effects using:

    # \[
    # \text{Percentage effect} = (e^\beta - 1) \times 100
    # \]

    # This allows us to interpret how changes in individual predictors are associated with changes in expected sale price, while holding the other predictors constant.

    # **Key Observations**

    # - Overall quality and overall condition have positive associations with expected sale price.
    # - Living area and year built also show positive associations, indicating that larger and newer houses tend to have higher expected sale prices.
    # - Basement features, garage characteristics and kitchen quality contribute additional information to the model.
    # - Some neighborhood and building-type categories show positive or negative associations relative to their respective reference categories.

    # These results describe statistical associations and should not be interpreted as causal effects.
    # """)
    return


@app.cell
def _(X_53, model_53, pd, sm, y2):
    # Calculate predicted sale prices
    predicted_53 = model_53.predict(sm.add_constant(X_53))

    # Calculate deviance residuals
    deviance_residuals = model_53.resid_deviance

    # Create a dataframe for analysis
    residual_analysis = pd.DataFrame({
        "Actual sale price": y2,
        "Predicted sale price": predicted_53,
        "Deviance residual": deviance_residuals
    })

    # Absolute residuals
    residual_analysis["Absolute residual"] = (
        residual_analysis["Deviance residual"].abs()
    )

    # residual_analysis.describe()
    return (residual_analysis,)


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Deviance Residual Analysis**

    # We calculated the deviance residuals for the selected 53-predictor Gamma GLM to assess how well the model fits individual observations.

    # **Initial Findings**

    # - The mean deviance residual was approximately -0.0046, indicating that the residuals are centred close to zero.
    # - The average actual sale price was approximately 180,921, while the average predicted sale price was approximately 181,360.
    # - The minimum deviance residual was -1.557, while the maximum was 0.434, suggesting that some observations have substantially larger prediction errors than others.
    # - The asymmetry between the minimum and maximum residuals indicates that certain houses may be particularly difficult for the model to predict.

    # Further analysis is required to investigate the distribution of residuals and identify observations with unusually large residuals.
    # """)
    return


@app.cell
def _(alt, pd, residual_analysis):
    # residual histogram

    residual_histogram = alt.Chart(
        residual_analysis
    ).mark_bar(
        color="#69AFC1",
        stroke="white"
    ).encode(
        x=alt.X(
            "Deviance residual:Q",
            bin=alt.Bin(maxbins=40),
            title="Deviance residual"
        ),
        y=alt.Y(
            "count():Q",
            title="Frequency"
        ),
        tooltip=[
            alt.Tooltip("count():Q", title="Frequency")
        ]
    ).properties(
        width=600,
        height=350,
        title="Distribution of Deviance Residuals"
    )

    zero_line = alt.Chart(
        pd.DataFrame({"zero": [0]})
    ).mark_rule(
        color="red",
        strokeDash=[5, 5]
    ).encode(
        x="zero:Q"
    )

    # residual_histogram + zero_line
    return


@app.cell(hide_code=True)
def _():
    # mo.md(r"""
    # **Model Selection**

    # Two candidate models were compared:

    # - The 85-predictor model achieved the lowest MAE (14,874.54).
    # - The 53-predictor model achieved the lowest AIC (33,154.89).

    # Although the 85-predictor model had a slightly lower MAE, the difference was relatively small (approximately 236.51). The 53-predictor model uses 32 fewer predictors and provides a better balance between model complexity and fit according to AIC.

    # Therefore, the 53-predictor model was selected as the preferred candidate for further evaluation.
    # """)
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ## Largest errors in predicted sale prices

    # We look at the 10 houses with the biggest price errors to see whether
    # the 53-predictor model estimated their prices too high or too low.
    # """)
    return


@app.cell
def _(residual_analysis):
    # Copying the residual table for the price error analysis
    price_errors = residual_analysis.copy()

    # Subtracting the predicted price from the actual price
    price_errors["Price error"] = (
        price_errors["Actual sale price"] - price_errors["Predicted sale price"]
    )

    # Measuring the size of the error in either direction
    price_errors["Absolute price error"] = price_errors["Price error"].abs()

    # Showing the 10 houses with the largest price errors
    largest_price_errors = price_errors.sort_values(
        "Absolute price error", ascending=False
    ).head(10)

    # largest_price_errors
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ### Findings

    # The largest price error was for the house in row 1298. It sold for
    # $160,000, but the model predicted about $1,291,437, an overestimate
    # of about $1,131,437.

    # Of the ten houses with the largest absolute price errors, six were
    # underestimated and four were overestimated. The two largest errors
    # were both overestimates.

    # These counts describe the ten largest errors.
    # """)
    return


@app.cell
def _(alt, pd, residual_analysis):
    # Plotting one point for each house
    residual_scatter = alt.Chart(residual_analysis).mark_circle(
        color="#69AFC1",
        opacity=0.5
    ).encode(
        x=alt.X("Predicted sale price:Q", title="Predicted sale price ($)"),
        y=alt.Y("Deviance residual:Q", title="Deviance residual"),
        tooltip=["Actual sale price:Q", "Predicted sale price:Q", "Deviance residual:Q"]
    ).properties(
        width=600,
        height=350,
        title="Deviance residuals by predicted sale price"
    )

    # Adding a horizontal line at zero
    residual_zero_line = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
        color="red",
        strokeDash=[5, 5]
    ).encode(y="zero:Q")

    # residual_scatter + residual_zero_line
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ### Findings

    # Most residuals are clustered around zero, especially for predicted
    # prices below $400,000. In this range, the model makes both
    # overestimates and underestimates.

    # Two cases stand out far below zero. The model predicted about
    # $701,000 and $1.29 million for houses that sold for $184,750 and
    # $160,000, respectively. These were the two largest overestimates
    # in our price-error table.

    # There are only a few houses with predicted prices above $500,000,
    # so it is difficult to identify a general pattern in that range.
    # """)
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ## How house features relate to sale price

    # We look at three features in the 53-predictor model. For each one,
    # we estimate the percentage difference in expected sale price for
    # a one-unit increase, holding the other predictors fixed.
    # """)
    return


@app.cell
def _(model_53, np):
    # Choosing three features to explain
    features_to_explain = [
        "overall_quality",
        "overall_condition",
        "year_built",
    ]

    # Getting their coefficients from the fitted model
    selected_coefficients = model_53.params.loc[features_to_explain]

    # Converting the coefficients to percentage differences
    selected_effects = (np.exp(selected_coefficients) - 1) * 100

    # Showing the results rounded to two decimal places
    # selected_effects.round(2).to_frame("Percentage difference (%)")
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ### Findings

    # Holding the other predictors fixed, the model estimates that:

    # - A one-point higher overall quality score is associated with a
    #   5.35% higher expected sale price.
    # - A one-point higher overall condition score is associated with a
    #   3.77% higher expected sale price.
    # - A house built one year later has a 0.20% higher expected sale price.

    # These are associations estimated from the Ames housing data.
    # """)
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ## Accuracy trade-off between the two models

    # We compare the 53- and 85-predictor models to see how much the
    # average price error changes when we use 32 fewer predictors.
    # """)
    return


@app.cell
def _(mean_absolute_error, model_53, model_85, pd, y2):
    # Calculating the average price error for each fitted model
    mae_53 = mean_absolute_error(y2, model_53.fittedvalues)
    mae_85 = mean_absolute_error(y2, model_85.fittedvalues)

    # Comparing the two models
    model_comparison = pd.DataFrame({
        "Predictors": [53, 85],
        "Training MAE ($)": [mae_53, mae_85],
        "AIC": [model_53.aic, model_85.aic],
    })

    # model_comparison.round(2)
    return


@app.cell(hide_code=True)
def _():
    # mo.md("""
    # ### Findings

    # The 85-predictor model had a lower training MAE ($14,874.54). The difference was
    # $236.51.

    # The 53-predictor model had a lower AIC (33,154.89 compared with
    # 33,178.97). We chose it because it used 32 fewer predictors
    # and gave up little accuracy on the training data.

    # Our residual analysis showed that the simpler model can still
    # make large errors for individual houses. To compare accuracy on
    # new houses, we would need to evaluate both models on data they
    # did not use for fitting.
    # """)
    return


@app.cell
def _(X_53, house_raw, mo, numeric_predictors):
    quality_fields = ["basement_quality", "heating_quality", "kitchen_quality",
                      "fireplace_quality", "garage_quality"]
    category_fields = ["neighborhood", "zoning", "building_type", "house_style",
                       "garage_type", "land_contour", "lot_config", "functional"]
    number_fields = [c for c in X_53.columns
                     if c in numeric_predictors and c not in quality_fields]

    _levels = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    _inputs = {}
    for _c in number_fields:
        _inputs[_c] = mo.ui.number(start=float(X_53[_c].min()), stop=float(X_53[_c].max()),
                                   step=1, value=float(X_53[_c].median()),
                                   label=_c.replace("_", " "))
    for _c in quality_fields:
        _inputs[_c] = mo.ui.dropdown(options=_levels, value="TA",
                                     label=_c.replace("_", " "))
    for _c in category_fields:
        _inputs[_c] = mo.ui.dropdown(options=sorted(house_raw[_c].unique()),
                                     value=house_raw[_c].mode()[0],
                                     label=_c.replace("_", " "))

    valuation_inputs = mo.ui.dictionary(_inputs)
    # mo.hstack(list(valuation_inputs.elements.values()), wrap=True)
    return category_fields, number_fields, quality_fields, valuation_inputs


@app.cell
def _(
    X_53,
    category_fields,
    mo,
    model_53,
    number_fields,
    pd,
    quality_fields,
    sm,
    valuation_inputs,
):
    _v = valuation_inputs.value
    _house = pd.DataFrame(0.0, index=[0], columns=X_53.columns)

    for _c in number_fields + quality_fields:
        _house[_c] = float(_v[_c])
    for _c in category_fields:
        _col = f"{_c}_{_v[_c]}"
        if _col in _house.columns:  
            _house[_col] = 1.0
    _house["sale_condition_Normal"] = 1.0

    _price = model_53.predict(sm.add_constant(_house, has_constant="add"))[0]
    price_stat = mo.stat(value=f"${_price:,.0f}", label="Estimated price")
    return (price_stat,)


@app.cell
def _(mo):
    group_number = "5"
    members = "Gauri Chitnis, Rosemary Marion Ndyemanya, Manavjot Singh"
    header = mo.md(f"""
    # Group {group_number} · Ames house prices: how few characteristics do we need?

    *{members}*

    **Verdict:** 29 characteristics value a typical house to within about 6%, but don't use it for houses over 4,000 sq ft or unfinished sales.
    """)
    return (header,)


@app.cell
def _(category_fields, mo, price_stat, valuation_inputs):
    ##
    _e = valuation_inputs.elements

    def _box(title, keys):
        return mo.vstack([mo.md(f"**{title}**")] + [_e[k] for k in keys])

    page_valuation = mo.vstack([
        mo.md("Enter the house's characteristics. All inputs start at a typical house, and the estimate assumes a normal sale."),
        price_stat,
        mo.hstack([
            _box("Size", ["living_area", "basement_area", "garage_area", "lot_area"]),
            _box("Quality and age", ["overall_quality", "overall_condition", "year_built",
                                     "year_remodeled", "kitchen_quality", "basement_quality",
                                     "heating_quality", "garage_quality", "fireplace_quality"]),
            _box("Rooms and extras", ["full_baths", "half_baths", "basement_full_baths",
                                      "basement_half_baths", "kitchens", "wood_deck_area",
                                      "enclosed_porch_area", "screen_porch_area"]),
            _box("Location and type", category_fields),
        ], align="start", gap=2, wrap=True),
    ])
    return (page_valuation,)


@app.cell
def _(alt, mo, pd, reduction_table):
    ##
    _first = reduction_table.iloc[0]
    _final = reduction_table[reduction_table["Number of predictors"] == 53].iloc[0]
    _rise = (_final["MAE"] / _first["MAE"] - 1) * 100

    _line = alt.Chart(reduction_table).mark_line(point=True, color="#69AFC1").encode(
        x=alt.X("Number of predictors:Q", scale=alt.Scale(reverse=True)),
        y=alt.Y("MAE:Q", title="Average error ($)", scale=alt.Scale(zero=False)),
        tooltip=["Number of predictors:Q", "Removed variable:N", "MAE:Q", "AIC:Q"],
    )
    _rule = alt.Chart(pd.DataFrame({"x": [53]})).mark_rule(
        color="red", strokeDash=[5, 5]).encode(x="x:Q")

    page_how_many = mo.vstack([
        mo.hstack([
            mo.stat(value=f"{int(_first['Number of predictors'])}", label="predictors at the start"),
            mo.stat(value="53", label="predictors we keep"),
            mo.stat(value=f"${_first['MAE']:,.0f} → ${_final['MAE']:,.0f}", label="average error"),
        ]),
        _line + _rule,
        mo.md(f"""
    Every characteristic has to be checked by an inspector, so we removed the ones that add least.
    Going from {int(_first['Number of predictors'])} to 53 predictors raises the average error by only
    {_rise:.1f}%. We stop at 53 because that is where AIC is lowest. The error is measured on the
    same houses the model learned from, so it is a little optimistic.
    """),
    ])
    return (page_how_many,)


@app.cell
def _(alt, house_raw, mo, model_53, np, pd):
    ##
    def _pct(name, per=1):
        return (np.exp(model_53.params[name] * per) - 1) * 100

    _ref = sorted(house_raw["neighborhood"].unique())[0]
    _nb_params = model_53.params[model_53.params.index.str.startswith("neighborhood_")]
    _nb = pd.DataFrame({
        "Neighborhood": _nb_params.index.str.replace("neighborhood_", "", regex=False),
        "Effect (%)": ((np.exp(_nb_params.values) - 1) * 100).round(1),
    })
    _nb_chart = alt.Chart(_nb).mark_bar(color="#69AFC1").encode(
        y=alt.Y("Neighborhood:N", sort="-x", title=None),
        x=alt.X("Effect (%):Q", title=f"Price compared with {_ref} (%)"),
        tooltip=["Neighborhood:N", "Effect (%):Q"],
    ).properties(height=260)

    page_drivers = mo.vstack([
        mo.hstack([
            mo.stat(value=f"{_pct('overall_quality'):+.1f}%", label="per extra quality point"),
            mo.stat(value=f"{_pct('overall_condition'):+.1f}%", label="per extra condition point"),
            mo.stat(value=f"{_pct('living_area', 100):+.1f}%", label="per extra 100 sq ft living area"),
            mo.stat(value=f"{_pct('year_built'):+.2f}%", label="per year newer"),
        ]),
        mo.md("Expected price change when only that characteristic changes. These are associations, not causes."),
        _nb_chart,
        mo.md(f"Neighborhoods are compared with **{_ref}**. Neighborhoods without a bar were merged with it."),
    ])
    return (page_drivers,)


@app.cell
def _(alt, house_raw, mo, pd, residual_analysis):
    ##
    _d = residual_analysis.copy()
    for _c in ["neighborhood", "sale_condition", "living_area"]:
        _d[_c] = house_raw.loc[_d.index, _c]
    _d["Error (%)"] = (_d["Predicted sale price"] / _d["Actual sale price"] - 1).abs() * 100
    _labels = ["cheapest 25%", "lower middle", "upper middle", "top 25%"]
    _d["Price range"] = pd.qcut(_d["Actual sale price"], 4, labels=_labels).astype(str)

    _by_price = _d.groupby("Price range")["Error (%)"].median().reset_index()
    _by_nb = (_d.groupby("neighborhood")["Error (%)"].agg(["median", "size"]).reset_index()
                .rename(columns={"median": "Error (%)", "size": "Houses"}))
    _by_nb = _by_nb[_by_nb["Houses"] >= 10].sort_values("Error (%)", ascending=False).head(8)

    _c1 = alt.Chart(_by_price).mark_bar(color="#69AFC1").encode(
        y=alt.Y("Price range:N", sort=_labels, title=None),
        x=alt.X("Error (%):Q", title="Typical error (%)")).properties(width=300, height=250)
    _c2 = alt.Chart(_by_nb).mark_bar(color="#69AFC1").encode(
        y=alt.Y("neighborhood:N", sort="-x", title=None),
        x=alt.X("Error (%):Q", title="Typical error (%)"),
        tooltip=["neighborhood:N", "Houses:Q", "Error (%):Q"]).properties(width=300, height=250)

    _worst = (_d.sort_values("Error (%)", ascending=False).head(5)
                [["neighborhood", "sale_condition", "living_area", "Actual sale price", "Predicted sale price"]]
                .round(0))

    page_failures = mo.vstack([
        mo.md(f"Typical error across all houses: **{_d['Error (%)'].median():.1f}%**"),
        mo.hstack([_c1, _c2]),
            mo.md("**The 5 houses the model gets most wrong**"),
        _worst,
        mo.callout(mo.md("""
    **Verdict.** For a typical house the estimate is off by about 6%, and it is similarly accurate
    across price ranges. It is a little weaker in IDOTRR, Crawford and SWISU (about 9%).

    **Do not use it for** houses far larger than the rest, or for houses sold before they were finished
    ("partial" sales). Our five biggest errors are all overestimates, up to $1.1M too high, and
    three of them were partial sales. The two largest houses in the data are among them.
    """), kind="warn"),
    ])
    return (page_failures,)


@app.cell
def _(header, mo, page_drivers, page_failures, page_how_many, page_valuation):
    mo.vstack([
        header,
        mo.ui.tabs({
            "Value a house": page_valuation,
            "1 · How many characteristics?": page_how_many,
            "2 · What drives the price?": page_drivers,
            "3 · Where can't we trust it?": page_failures,
        }),
    ])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
